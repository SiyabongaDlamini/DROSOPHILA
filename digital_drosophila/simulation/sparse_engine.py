"""High-performance event-sparse LIF biological simulation engine with three-factor MB plasticity.

Implements the exact adult Drosophila LIF dynamics published in Shiu et al. (Nature 2024):
    dv/dt = (v_rest - v + g) / tau_m     (unless refractory)
    dg/dt = -g / tau_syn                 (unless refractory)
    threshold: v >= v_thresh -> emit spike, v = v_reset, g = 0, enter refractory (tau_ref)
    synaptic transmission: after tau_delay, g_post += w_eff[pre -> post]

Extended with biologically grounded three-factor dopamine-gated plasticity strictly on
real FlyWire v783 KC -> MBON anatomical synapses (Hige et al. 2015; Handler et al. 2019).

Performance note:
Uses an outgoing CSR adjacency representation ``W_out`` (row = presynaptic neuron) so each
0.1 ms step touches ONLY the outgoing synapses of neurons that actually spiked in that step,
achieving O(n_spikes * avg_out_degree) complexity instead of O(n_edges).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.biological_models.state import BiologicalBrainState
from digital_drosophila.connectome.loader import ConnectomeGraph


@dataclass
class SimulationResult:
    """Recorded neural activity and plasticity diagnostics from a simulation window."""

    duration_ms: float
    dt_ms: float
    spike_times_ms: np.ndarray        # shape (n_total_spikes,), float64
    spike_neuron_idx: np.ndarray      # shape (n_total_spikes,), int32
    spike_counts: np.ndarray          # shape (n_neurons,), int32
    firing_rates_hz: np.ndarray       # shape (n_neurons,), float64
    mean_kc_active_fraction: float    # fraction of KCs that fired >= 1 spike
    apl_spike_count: int
    pam_spike_count: int
    ppl1_spike_count: int
    mean_efficacy_delta: float        # mean absolute change in plastic KC->MBON efficacy


class SparseLIFEngine:
    """Vectorized event-sparse LIF simulator operating strictly on an immutable ConnectomeGraph."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        lif_params: Optional[LIFNeuronParameters] = None,
        plasticity_params: Optional[DopaminePlasticityParameters] = None,
        state: Optional[BiologicalBrainState] = None,
        seed: int = 42,
        central_tonic_indices: Optional[np.ndarray] = None,
    ) -> None:
        self.graph = graph
        self.lif = lif_params or LIFNeuronParameters()
        self.plasticity = plasticity_params or DopaminePlasticityParameters()
        self.rng = np.random.default_rng(seed)
        self._central_tonic_indices = (
            np.asarray(central_tonic_indices, dtype=np.int32)
            if central_tonic_indices is not None and len(central_tonic_indices) > 0
            else None
        )

        if state is None:
            self.state = BiologicalBrainState.initialize(
                connectome_fingerprint=graph.fingerprint,
                n_neurons=graph.n_neurons,
                n_edges=graph.n_edges,
                n_plastic_edges=graph.n_plastic_edges,
                lif_params=self.lif,
            )
        else:
            if state.connectome_fingerprint != graph.fingerprint:
                raise ValueError("State connectome fingerprint does not match graph fingerprint.")
            self.state = state

        # Precompute exact exponential-Euler integration coefficients for the 2x2 linear ODE:
        #   dg/dt = -g / tau_s
        #   dv/dt = (v_rest - v + g) / tau_m
        # Exact solution over dt matches Brian2's 'exact' method to machine precision!
        dt = self.lif.dt_ms
        tau_m = self.lif.tau_m_ms
        tau_s = self.lif.tau_syn_ms
        self._decay_v = float(np.exp(-dt / tau_m))
        self._decay_g = float(np.exp(-dt / tau_s))
        if abs(tau_m - tau_s) > 1e-9:
            self._g_to_v = float((tau_s / (tau_m - tau_s)) * (self._decay_v - self._decay_g))
        else:
            self._g_to_v = float((dt / tau_m) * self._decay_v)

        self._ref_steps = int(round(self.lif.tau_ref_ms / dt))
        self._delay_steps = self.state.delay_buffer.shape[0]
        self._decay_elig = float(np.exp(-dt / self.plasticity.tau_eligibility_ms))
        self._decay_da = float(np.exp(-dt / self.plasticity.tau_dopamine_ms))

        # Build outgoing CSR structure (row = pre, col = post) aligned with graph edges
        # Base anatomical weight = sign * w_syn * synapse_count (immutable)
        self._base_weights_mv = (
            graph.edge_signs.astype(np.float64)
            * self.lif.w_syn_mv
            * graph.synapse_counts.astype(np.float64)
        )

        # Sort edges by (pre_idx, post_idx) for CSR layout and record inverse permutation
        order = np.lexsort((graph.post_idx, graph.pre_idx))
        self._edge_order = order
        self._inv_edge_order = np.empty_like(order)
        self._inv_edge_order[order] = np.arange(len(order), dtype=np.int32)

        pre_sorted = graph.pre_idx[order]
        post_sorted = graph.post_idx[order]
        self._base_weights_sorted = self._base_weights_mv[order]

        indptr = np.zeros(graph.n_neurons + 1, dtype=np.int32)
        np.add.at(indptr, pre_sorted + 1, 1)
        np.cumsum(indptr, out=indptr)

        self._out_indptr = indptr
        self._out_indices = post_sorted.astype(np.int32)
        self._out_weights = self._base_weights_sorted * self.state.synaptic_efficacy[order]

        # Build outgoing CSR matrix (shape N x N, row = pre, col = post) so spike propagation
        # uses SciPy's compiled C++ sparse-vector multiply (spike_vec @ W_out)
        self._W_out = sparse.csr_matrix(
            (self._out_weights, self._out_indices, self._out_indptr),
            shape=(graph.n_neurons, graph.n_neurons),
        )
        # Keep direct reference to underlying data buffer for O(1) in-place plasticity updates
        self._out_weights = self._W_out.data

        # Precompute plastic KC->MBON edge index arrays for O(n_plastic) updates
        self._plastic_edge_idx = np.where(graph.plastic_edge_mask)[0].astype(np.int32)
        self._plastic_csr_pos = self._inv_edge_order[self._plastic_edge_idx]
        self._plastic_pre = graph.pre_idx[self._plastic_edge_idx]
        self._plastic_post = graph.post_idx[self._plastic_edge_idx]

        # Precompute population boolean masks
        self._is_kc = np.zeros(graph.n_neurons, dtype=bool)
        self._is_kc[graph.populations.all_kcs] = True
        self._is_dan = np.zeros(graph.n_neurons, dtype=bool)
        self._is_dan[graph.populations.all_dans] = True

        # Precompute DAN -> MBON sparse matrix in outgoing (row = DAN) CSR format
        dm_csc = graph.dan_to_mbon_weights.tocsc()
        self._dan_out = dm_csc.T.tocsr()  # row = pre DAN, col = post MBON

        # Precompute per-MBON incoming Visual-KC plastic edge groups for dendritic-branch
        # synaptic homeostasis (Turrigiano 2008; Apostolopoulou & Lin 2020)
        is_vis_kc = np.zeros(graph.n_neurons, dtype=bool)
        if len(graph.populations.visual_kcs):
            is_vis_kc[graph.populations.visual_kcs] = True
        vis_pl_mask = is_vis_kc[self._plastic_pre]
        self._mbon_vis_pl_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if vis_pl_mask.any():
            vis_rel = np.flatnonzero(vis_pl_mask)
            v_posts = self._plastic_post[vis_rel]
            for mbon_idx in np.unique(v_posts):
                sub = vis_rel[v_posts == mbon_idx]
                e_idx = self._plastic_edge_idx[sub]
                c_pos = self._plastic_csr_pos[sub]
                w_syn = graph.synapse_counts[e_idx].astype(np.float64)
                self._mbon_vis_pl_groups.append((e_idx, c_pos, w_syn / max(1.0, float(np.sum(w_syn)))))

    def apply_mbon_synaptic_homeostasis(
        self,
        rate: float = 0.25,
        target_mean: float = 1.0,
        norm: str = "l1",
    ) -> None:
        """Cell-autonomous multiplicative synaptic scaling on each MBON's visual-KC branch.

        Preserves relative synaptic selectivity learned via Dop1R1/Dop1R2 while preventing
        any single compartment from globally collapsing or dominating under high KC overlap
        (Turrigiano 2008; Apostolopoulou & Lin 2020).
        """
        if rate <= 0.0 or not self._mbon_vis_pl_groups:
            return
        eff = self.state.synaptic_efficacy
        eff_min = self.plasticity.efficacy_min
        eff_max = self.plasticity.efficacy_max
        out_w = self._out_weights
        base_w = self._base_weights_sorted
        for e_idx, c_pos, w_norm in self._mbon_vis_pl_groups:
            m_cur = eff[e_idx]
            if norm == "l2":
                # Conserve L2 norm of weighted synaptic vector: sqrt(sum((w * m)^2)) / sqrt(sum(w^2)) -> target_mean
                w2 = w_norm * w_norm
                w2_sum = float(np.sum(w2))
                cur_level = float(np.sqrt(np.dot(w2, m_cur * m_cur) / max(1e-12, w2_sum)))
            else:
                cur_level = float(np.dot(w_norm, m_cur))
            if cur_level < 1e-6 or abs(cur_level - target_mean) < 1e-4:
                continue
            scale = 1.0 + rate * ((target_mean / cur_level) - 1.0)
            m_new = np.clip(m_cur * scale, eff_min, eff_max)
            eff[e_idx] = m_new
            out_w[c_pos] = base_w[c_pos] * m_new

    def sync_weights_from_state(self) -> None:
        """Recompute effective outgoing synaptic weights from immutable anatomy * mutable efficacy."""
        self._out_weights[:] = self._base_weights_sorted * self.state.synaptic_efficacy[self._edge_order]

    def reset_fast_dynamics(self, clear_traces: bool = True) -> None:
        """Reset membrane voltages/currents between trials while keeping learned synaptic efficacy."""
        self.state.reset_fast_dynamics(self.lif, clear_traces=clear_traces)

    def run(
        self,
        duration_ms: float,
        poisson_rates_hz: Optional[dict[int, float] | np.ndarray] = None,
        external_spike_schedule: Optional[dict[int, list[int]]] = None,
        enable_plasticity: Optional[bool] = None,
        record_spikes: bool = True,
        disable_refractory_on_poisson_targets: bool = True,
        learning_rate_scale: float = 1.0,
    ) -> SimulationResult:
        """Advance the biological network for ``duration_ms`` milliseconds.

        Parameters
        ----------
        duration_ms : float
            Biological duration to simulate (ms).
        poisson_rates_hz : dict[int, float] or np.ndarray, optional
            External Poisson stimulation rates (Hz) applied to sensory/DAN target neurons,
            matching Shiu et al. (2024) input weight ``poisson_weight_factor * w_syn``.
        external_spike_schedule : dict[step_idx, list[neuron_idx]], optional
            Deterministic external input spike pulses (each delivers ``poisson_weight_factor * w_syn``
            to ``v``), used for exact cross-validation against Brian2.
        enable_plasticity : bool, optional
            Override ``self.plasticity.enabled`` for this run (e.g. False during pure test probes).
        record_spikes : bool
            Whether to store exact ``(time_ms, neuron_idx)`` spike lists.
        disable_refractory_on_poisson_targets : bool
            Matches Shiu et al. (2024) ``neu[i].rfc = 0 * ms`` on Poisson-driven input neurons.
        """
        dt = self.lif.dt_ms
        n_steps = int(round(duration_ms / dt))
        n = self.graph.n_neurons
        plasticity_on = self.plasticity.enabled if enable_plasticity is None else enable_plasticity

        # Prepare Poisson input arrays
        poi_indices = np.empty(0, dtype=np.int32)
        poi_probs = np.empty(0, dtype=np.float64)
        if poisson_rates_hz is not None:
            if isinstance(poisson_rates_hz, dict):
                items = [(int(idx), float(rate)) for idx, rate in poisson_rates_hz.items() if rate > 0.0]
                if items:
                    poi_indices = np.array([k for k, _ in items], dtype=np.int32)
                    poi_probs = np.array([r * dt * 1e-3 for _, r in items], dtype=np.float64)
            else:
                arr = np.asarray(poisson_rates_hz, dtype=np.float64)
                nz = np.where(arr > 0.0)[0]
                if len(nz):
                    poi_indices = nz.astype(np.int32)
                    poi_probs = arr[nz] * (dt * 1e-3)

        poi_weight_mv = self.lif.w_syn_mv * self.lif.poisson_weight_factor
        no_ref_mask = np.zeros(n, dtype=bool)
        if disable_refractory_on_poisson_targets and len(poi_indices):
            no_ref_mask[poi_indices] = True

        # Local aliases for tight loop speed
        st = self.state
        v = st.v_mv
        g = st.g_mv
        ref = st.refractory_steps
        elig = st.eligibility
        da = st.dopamine
        dbuf = st.delay_buffer
        dcur = st.delay_cursor
        dlen = self._delay_steps

        v_rest = self.lif.v_rest_mv
        v_reset = self.lif.v_reset_mv
        v_th = self.lif.v_thresh_mv
        decay_v = self._decay_v
        decay_g = self._decay_g
        g_to_v = self._g_to_v
        ref_steps = self._ref_steps

        W_out = self._W_out
        out_weights = self._out_weights
        dan_out = self._dan_out

        is_kc = self._is_kc
        is_dan = self._is_dan
        pl_edge_idx = self._plastic_edge_idx
        pl_csr_pos = self._plastic_csr_pos
        pl_pre = self._plastic_pre
        pl_post = self._plastic_post

        # Update slow neuromodulatory plasticity traces every 1.0 ms (10 steps of 0.1 ms),
        # which is 200x faster than tau_dopamine (200 ms) and 1500x faster than tau_eligibility (1500 ms).
        pl_stride = max(1, int(round(1.0 / dt)))
        pl_dt = dt * pl_stride
        decay_elig_stride = float(np.exp(-pl_dt / self.plasticity.tau_eligibility_ms))
        decay_da_stride = float(np.exp(-pl_dt / self.plasticity.tau_dopamine_ms))
        elig_inc = self.plasticity.eligibility_spike_inc
        elig_cap = self.plasticity.eligibility_cap
        da_inc = self.plasticity.dopamine_spike_inc
        da_cap = self.plasticity.dopamine_cap
        lr_scale = max(0.0, float(learning_rate_scale))
        ltd_step = self.plasticity.eta_ltd * lr_scale * (pl_dt / self.plasticity.tau_dopamine_ms)
        ltp_back = self.plasticity.eta_ltp_backward * lr_scale
        hom_rate = self.plasticity.homeostasis_rate
        bidirectional_mode = self.plasticity.eta_ltp_backward > 0.0
        rec_step = self.plasticity.eta_unpaired_recovery * (pl_dt / self.plasticity.tau_dopamine_ms)
        eff_min = self.plasticity.efficacy_min
        eff_max = self.plasticity.efficacy_max
        eff_base = self.plasticity.efficacy_baseline
        eff_before = st.synaptic_efficacy[pl_edge_idx].copy() if len(pl_edge_idx) else np.empty(0)
        # Exact Handler et al. (Cell 2019) temporal decomposition for bidirectional mode:
        # - ``da_primed`` holds dopamine ALREADY present at the start of this run (from a prior
        #   pre-CS DAN burst) and decays with tau_dopamine_ms -> drives pure Backward Dop1R2 LTP
        #   when new KC spikes arrive.
        # - ``da_new = max(0, da - da_primed)`` tracks NEW phasic dopamine released during this
        #   run -> drives pure Forward Dop1R1 LTD onto eligible KCs without 2-DAN clusters (PPL103)
        #   ever triggering spurious LTP between spikes.
        da_primed = da.copy() if bidirectional_mode else None

        spike_counts = np.zeros(n, dtype=np.int32)
        spike_times_list: list[np.ndarray] = []
        spike_idx_list: list[np.ndarray] = []

        t0 = st.sim_time_ms
        rng = self.rng
        has_poi = len(poi_indices) > 0
        has_sched = external_spike_schedule is not None and len(external_spike_schedule) > 0
        has_plastic = plasticity_on and len(pl_edge_idx) > 0

        # Per-neuron tonic depolarizing baseline (0.0 except optional biological MBON / Central-Brain bias)
        tonic_bias = np.zeros(n, dtype=np.float64)
        if self.lif.mbon_tonic_drive_mv != 0.0 and len(self.graph.populations.mbons) > 0:
            tonic_bias[self.graph.populations.mbons] = self.lif.mbon_tonic_drive_mv
        if self.lif.central_tonic_drive_mv != 0.0 and self._central_tonic_indices is not None:
            tonic_bias[self._central_tonic_indices] = self.lif.central_tonic_drive_mv
        v_eq = v_rest + tonic_bias
        da_thresh = self.plasticity.dopamine_threshold

        # Precompute plastic edge lookup by presynaptic KC only when bidirectional Dop1R2 LTP is active
        kc_to_pl_pos: dict[int, np.ndarray] | None = None
        if has_plastic and bidirectional_mode:
            kc_order = np.argsort(pl_pre, kind="mergesort")
            sorted_pre = pl_pre[kc_order]
            uniq_kc, starts, counts = np.unique(sorted_pre, return_index=True, return_counts=True)
            kc_to_pl_pos = {
                int(k): kc_order[s : s + c] for k, s, c in zip(uniq_kc, starts, counts)
            }

        for step in range(n_steps):
            # 1. Deliver delayed synaptic currents arriving at this timestep
            incoming_g = dbuf[dcur]
            if incoming_g.any():
                g += incoming_g
                incoming_g.fill(0.0)

            # 2. Integrate non-refractory neurons (exact exponential Euler for LIF + exponential synapse)
            active = ref == 0
            if not active.all():
                ref[~active] -= 1

            v_act = v[active]
            g_act = g[active]
            v[active] = v_eq[active] + (v_act - v_eq[active]) * decay_v + g_act * g_to_v
            g[active] = g_act * decay_g

            # 3. Apply external Poisson sensory/DAN input directly to membrane potential v (Shiu et al. 2024)
            if has_poi:
                hits = rng.random(len(poi_indices)) < poi_probs
                if hits.any():
                    v[poi_indices[hits]] += poi_weight_mv

            if has_sched:
                targets = external_spike_schedule.get(step)
                if targets:
                    v[targets] += poi_weight_mv

            # 4. Threshold detection & spike emission
            spiked = np.flatnonzero(v >= v_th)
            if len(spiked):
                spike_counts[spiked] += 1
                if record_spikes:
                    spike_times_list.append(np.full(len(spiked), t0 + (step + 1) * dt, dtype=np.float64))
                    spike_idx_list.append(spiked.astype(np.int32))

                # Reset spiked neurons (matches Shiu et al.: v = v_rst; g = 0)
                v[spiked] = v_reset
                g[spiked] = 0.0
                if ref_steps > 0:
                    if disable_refractory_on_poisson_targets and has_poi:
                        ref_targets = spiked[~no_ref_mask[spiked]]
                        ref[ref_targets] = ref_steps
                    else:
                        ref[spiked] = ref_steps

                # Enqueue outgoing synaptic currents via event-sparse CSR row slicing (touches ONLY spiked rows!)
                dest_slot = (dcur + dlen - 1) % dlen
                sub_w = W_out[spiked]
                if sub_w.nnz:
                    np.add.at(dbuf[dest_slot], sub_w.indices, sub_w.data)

                # Accumulate presynaptic KC eligibility traces & compartmental DAN dopamine traces
                if has_plastic:
                    spiked_kcs = spiked[is_kc[spiked]]
                    if len(spiked_kcs):
                        elig[spiked_kcs] = np.minimum(elig_cap, elig[spiked_kcs] + elig_inc)
                        # Handler et al. (Cell 2019) Backward Timing (US -> CS) Dop1R2 Potentiation:
                        # Strictly driven by pre-existing compartment dopamine (da_primed > da_thresh)
                        # that arrived BEFORE the visual stimulus CS.
                        if bidirectional_mode and kc_to_pl_pos is not None and da_primed is not None and (da_primed > da_thresh).any():
                            for kc_id in spiked_kcs:
                                rel_idx = kc_to_pl_pos.get(int(kc_id))
                                if rel_idx is None:
                                    continue
                                posts = pl_post[rel_idx]
                                d_back = da_primed[posts] - da_thresh
                                back_mask = d_back > 0.0
                                if back_mask.any():
                                    sel = rel_idx[back_mask]
                                    e_idx_b = pl_edge_idx[sel]
                                    m_cur_b = st.synaptic_efficacy[e_idx_b]
                                    dm_b = ltp_back * d_back[back_mask] * (eff_max - m_cur_b)
                                    m_new_b = np.clip(m_cur_b + dm_b, eff_min, eff_max)
                                    st.synaptic_efficacy[e_idx_b] = m_new_b
                                    cpos_b = pl_csr_pos[sel]
                                    out_weights[cpos_b] = self._base_weights_sorted[cpos_b] * m_new_b

                    spiked_dans = spiked[is_dan[spiked]]
                    if len(spiked_dans):
                        sub_d = dan_out[spiked_dans]
                        if sub_d.nnz:
                            np.add.at(da, sub_d.indices, da_inc * sub_d.data)
                        np.minimum(da, da_cap, out=da)

            # 5. Strided three-factor dopamine-gated synaptic plasticity on real KC -> MBON synapses
            if has_plastic and ((step + 1) % pl_stride == 0):
                elig *= decay_elig_stride
                da *= decay_da_stride
                if bidirectional_mode and da_primed is not None:
                    da_primed *= decay_da_stride
                    da_drive = np.maximum(0.0, da - da_primed)
                else:
                    da_drive = da
                if (da_drive > da_thresh).any():
                    d_post = da_drive[pl_post] - da_thresh
                    active_da_edges = d_post > 0.0
                    if active_da_edges.any():
                        e_pre = elig[pl_pre[active_da_edges]]
                        d_val = d_post[active_da_edges]
                        e_idx = pl_edge_idx[active_da_edges]
                        m_cur = st.synaptic_efficacy[e_idx]

                        dm = -ltd_step * e_pre * d_val * (m_cur - eff_min)
                        unpaired = e_pre < 0.05
                        if unpaired.any():
                            dm[unpaired] += rec_step * d_val[unpaired] * (eff_base - m_cur[unpaired])

                        m_new = np.clip(m_cur + dm, eff_min, eff_max)
                        st.synaptic_efficacy[e_idx] = m_new
                        csr_pos = pl_csr_pos[active_da_edges]
                        out_weights[csr_pos] = self._base_weights_sorted[csr_pos] * m_new

            # Advance delay ring cursor
            dcur = (dcur + 1) % dlen

        # Optional cell-autonomous MBON synaptic homeostasis (Turrigiano 2008; Apostolopoulou & Lin 2020):
        # Gently rescales each MBON's incoming plastic KC->MBON weights toward mean efficacy 1.0,
        # preventing any single compartment from globally collapsing to 0 Hz under high KC overlap.
        if has_plastic and hom_rate > 0.0:
            self.apply_mbon_synaptic_homeostasis(rate=hom_rate)

        st.delay_cursor = dcur
        st.sim_time_ms = t0 + n_steps * dt
        st.step_count += n_steps

        if record_spikes and spike_times_list:
            spike_times = np.concatenate(spike_times_list)
            spike_indices = np.concatenate(spike_idx_list)
        else:
            spike_times = np.empty(0, dtype=np.float64)
            spike_indices = np.empty(0, dtype=np.int32)

        dur_s = max(1e-9, (n_steps * dt) * 1e-3)
        rates_hz = spike_counts.astype(np.float64) / dur_s

        p = self.graph.populations
        kc_active_frac = float(np.mean(spike_counts[p.all_kcs] > 0)) if len(p.all_kcs) else 0.0
        apl_spikes = int(np.sum(spike_counts[p.apl])) if len(p.apl) else 0
        pam_spikes = int(np.sum(spike_counts[p.pam_dans])) if len(p.pam_dans) else 0
        ppl1_spikes = int(np.sum(spike_counts[p.ppl1_dans])) if len(p.ppl1_dans) else 0
        eff_delta = (
            float(np.mean(np.abs(st.synaptic_efficacy[pl_edge_idx] - eff_before)))
            if len(pl_edge_idx)
            else 0.0
        )

        return SimulationResult(
            duration_ms=n_steps * dt,
            dt_ms=dt,
            spike_times_ms=spike_times,
            spike_neuron_idx=spike_indices,
            spike_counts=spike_counts,
            firing_rates_hz=rates_hz,
            mean_kc_active_fraction=kc_active_frac,
            apl_spike_count=apl_spikes,
            pam_spike_count=pam_spikes,
            ppl1_spike_count=ppl1_spikes,
            mean_efficacy_delta=eff_delta,
        )

"""Reference Brian2 backend reproducing Shiu et al. (Nature 2024) on any ConnectomeGraph.

Used for scientific reproducibility and numerical cross-validation of ``SparseLIFEngine``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from brian2 import (
    Hz,
    Network,
    NeuronGroup,
    PoissonInput,
    SpikeGeneratorGroup,
    SpikeMonitor,
    Synapses,
    defaultclock,
    ms,
    mV,
    prefs,
)

from digital_drosophila.biological_models.parameters import LIFNeuronParameters
from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.simulation.sparse_engine import SimulationResult

# Use numpy target for portable zero-compile startup across environments
prefs.codegen.target = "numpy"


def run_brian2_reference(
    graph: ConnectomeGraph,
    duration_ms: float,
    lif_params: Optional[LIFNeuronParameters] = None,
    synaptic_efficacy: Optional[np.ndarray] = None,
    poisson_rates_hz: Optional[dict[int, float]] = None,
    external_spike_schedule: Optional[dict[int, list[int]]] = None,
) -> SimulationResult:
    """Run an exact Brian2 Shiu et al. (2024) LIF simulation on ``graph``.

    Supports either stochastic Poisson inputs or deterministic ``external_spike_schedule``
    (allowing exact neuron-by-neuron cross-validation against ``SparseLIFEngine``).
    """
    lif = lif_params or LIFNeuronParameters()
    defaultclock.dt = lif.dt_ms * ms

    v_0 = lif.v_rest_mv * mV
    v_rst = lif.v_reset_mv * mV
    v_th = lif.v_thresh_mv * mV
    t_mbr = lif.tau_m_ms * ms
    tau = lif.tau_syn_ms * ms
    t_rfc = lif.tau_ref_ms * ms
    t_dly = lif.tau_delay_ms * ms
    w_syn = lif.w_syn_mv * mV
    f_poi = lif.poisson_weight_factor

    eqs = """
        dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
        dg/dt = -g / tau              : volt (unless refractory)
        rfc                           : second
    """

    neu = NeuronGroup(
        N=graph.n_neurons,
        model=eqs,
        method="exact",
        threshold="v >= v_th",
        reset="v = v_rst; g = 0 * mV",
        refractory="rfc",
        namespace={"v_0": v_0, "v_rst": v_rst, "v_th": v_th, "t_mbr": t_mbr, "tau": tau},
    )
    neu.v = v_0
    neu.g = 0 * mV
    neu.rfc = t_rfc

    eff = np.ones(graph.n_edges, dtype=np.float64) if synaptic_efficacy is None else synaptic_efficacy
    signed_weights = (
        graph.edge_signs.astype(np.float64)
        * graph.synapse_counts.astype(np.float64)
        * eff
    )

    # Filter non-zero fast ionotropic edges
    nz_mask = signed_weights != 0.0
    syn = Synapses(
        neu,
        neu,
        model="w : volt",
        on_pre="g_post += w",
        delay=t_dly,
    )
    if np.any(nz_mask):
        syn.connect(i=graph.pre_idx[nz_mask], j=graph.post_idx[nz_mask])
        syn.w = signed_weights[nz_mask] * w_syn

    spk_mon = SpikeMonitor(neu)
    net = Network(neu, syn, spk_mon)

    if poisson_rates_hz:
        for idx, rate in poisson_rates_hz.items():
            if rate > 0.0:
                p_in = PoissonInput(
                    target=neu[int(idx)],
                    target_var="v",
                    N=1,
                    rate=float(rate) * Hz,
                    weight=w_syn * f_poi,
                )
                neu[int(idx)].rfc = 0 * ms
                net.add(p_in)

    if external_spike_schedule:
        gen_idx = []
        gen_times = []
        for step, targets in sorted(external_spike_schedule.items()):
            for t_idx in targets:
                gen_idx.append(int(t_idx))
                gen_times.append(step * lif.dt_ms)
        if gen_idx:
            sgg = SpikeGeneratorGroup(graph.n_neurons, gen_idx, np.array(gen_times) * ms)
            ext_syn = Synapses(sgg, neu, on_pre="v_post += ext_w", namespace={"ext_w": w_syn * f_poi})
            ext_syn.connect(j="i")
            net.add(sgg, ext_syn)

    net.run(duration_ms * ms)

    spike_times_ms = np.asarray(spk_mon.t / ms, dtype=np.float64)
    spike_neuron_idx = np.asarray(spk_mon.i, dtype=np.int32)
    spike_counts = np.bincount(spike_neuron_idx, minlength=graph.n_neurons).astype(np.int32)
    dur_s = max(1e-9, duration_ms * 1e-3)
    rates_hz = spike_counts.astype(np.float64) / dur_s

    p = graph.populations
    return SimulationResult(
        duration_ms=float(duration_ms),
        dt_ms=lif.dt_ms,
        spike_times_ms=spike_times_ms,
        spike_neuron_idx=spike_neuron_idx,
        spike_counts=spike_counts,
        firing_rates_hz=rates_hz,
        mean_kc_active_fraction=float(np.mean(spike_counts[p.all_kcs] > 0)) if len(p.all_kcs) else 0.0,
        apl_spike_count=int(np.sum(spike_counts[p.apl])) if len(p.apl) else 0,
        pam_spike_count=int(np.sum(spike_counts[p.pam_dans])) if len(p.pam_dans) else 0,
        ppl1_spike_count=int(np.sum(spike_counts[p.ppl1_dans])) if len(p.ppl1_dans) else 0,
        mean_efficacy_delta=0.0,
    )

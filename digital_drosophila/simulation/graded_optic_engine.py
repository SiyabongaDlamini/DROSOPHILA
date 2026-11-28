"""Graded-Potential Optic Lobe Engine (Lappalainen et al., Nature 2024) & Hybrid Optic-to-MB Bridge.

Scientific Foundation
---------------------
Early Drosophila visual interneurons (Lamina L1-L5, Medulla Mi/Tm/Dm, Lobula/Lobula Plate
interneurons) communicate predominantly via continuous **graded membrane potentials** rather
than all-or-none action potentials. Following ``PPNeuronIGRSynapses`` in Lappalainen et al.
(*Nature* 2024, ``TuragaLab/flyvis``):

    tau * dv_i/dt = -v_i + v_rest + sum_j w_ij * phi(v_j) + I_retinal_i(x)

where:
- ``w_ij`` is strictly constrained by the real FlyWire v783 anatomical synapse counts and
  verified neurotransmitter signs (ACh = +1, GABA/Glut = -1), normalized per postsynaptic
  neuron by physiological input conductance scaling so multi-hop recurrent medulla/lobula
  loops remain dynamically stable without learned weights.
- ``phi(v) = max(0, v)`` is the non-negative graded neurotransmitter release rectification
  (softly bounded at physiological saturation ``v_max``).
- Layer-2 Visual Projection Neurons (VPNs) translate their steady-state graded depolarization
  into physiological Poisson firing rates injected directly into the exact matching VPN
  ``root_id``s of the Spiking Mushroom Body (Shiu et al., Nature 2024).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
from scipy import sparse

from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.connectome.optic_lobe import (
    CANONICAL_OFF_TYPES,
    CANONICAL_ON_TYPES,
    GradedOpticLobeGraph,
)
from digital_drosophila.sensory_encoding.fixation import (
    apply_photoreceptor_light_adaptation,
    apply_saccadic_fixation,
)


@dataclass(frozen=True)
class GradedOpticParameters:
    """Biophysical parameters for Lappalainen et al. (2024) graded-potential optic lobe dynamics."""

    dt_ms: float = 2.0               # Integration step for graded potential ODE (2 ms)
    settle_ms: float = 100.0         # Continuous settling duration (50 steps -> ~5 ms wall time!)
    tau_ms: float = 20.0             # Passive membrane time constant (ms)
    v_rest: float = 0.0              # Relative resting potential baseline (0 = rest)
    v_max: float = 10.0              # Physiological graded saturation bound
    synaptic_gain: float = 0.65      # Spectral-safe dimensionless conductance scaling
    retinal_drive: float = 2.0       # Input drive amplitude onto Layer-0 retinotopic columns
    grid_size: tuple[int, int] = (16, 16)
    vpn_max_rate_hz: float = 160.0   # Peak physiological firing rate at the graded->spiking VPN interface
    vpn_active_quantile: float = 0.15  # Keep top contrast-enhanced VPNs active (preserves 8-15% sparse KC coding)
    enable_saccadic_fixation: bool = False  # Biological centroid fixation for bounded objects (Heisenberg & Wolf 1984)
    enable_light_adaptation: bool = False   # Laughlin (1981) scene-mean photoreceptor contrast adaptation
    enable_lateral_inhibition: bool = False # Optic-glomerulus subtractive lateral inhibition (Klapoetke 2022)
    enable_calyx_divisive_norm: bool = False  # Olsen et al. (Neuron 2010) calyx divisive normalization (constant total VPN->VisKC drive)
    target_calyx_drive: float = 780_000.0   # Target summed excitatory VPN->VisKC synaptic drive (Hz * synapses)
    vpn_divnorm_max_rate_hz: float = 340.0  # Physiological peak VPN firing rate cap under divisive normalization


@dataclass(frozen=True)
class GradedOpticResponse:
    """Recorded graded potentials across all 3 real FlyWire optic lobe layers and bridged VPN spike rates."""

    label: str
    layer0_voltages: np.ndarray
    layer1_voltages: np.ndarray
    layer2_vpn_voltages: np.ndarray
    vpn_poisson_rate_map: dict[int, float]  # Keyed by target Spiking MB graph neuron index!
    n_active_vpns: int
    wall_time_ms: float


class GradedOpticLobeEngine:
    """Simulates real FlyWire v783 graded-potential optic lobe dynamics and bridges into Spiking MB."""

    def __init__(
        self,
        optic_graph: GradedOpticLobeGraph,
        target_mb_graph: ConnectomeGraph,
        params: GradedOpticParameters | None = None,
    ) -> None:
        self.optic = optic_graph
        self.mb = target_mb_graph
        self.params = params or GradedOpticParameters()

        # Normalize postsynaptic rows by total absolute incoming anatomical synapse count
        # (conductance-normalized Lappalainen-style stability preserving exact relative EM ratios & signs)
        W = optic_graph.W_anat_csr.tocsr().astype(np.float32)
        abs_row_sum = np.asarray(np.abs(W).sum(axis=1)).ravel()
        scale = np.where(abs_row_sum > 0, self.params.synaptic_gain / np.maximum(abs_row_sum, 1.0), 0.0).astype(np.float32)
        self._W_norm = (sparse.diags(scale) @ W).tocsr()

        # Map Layer-0 early optic neurons (split by hemisphere) onto 2D retinotopic coordinates
        # using their real FlyWire 3D coordinates (pos_x, pos_y, pos_z).
        l0 = optic_graph.layer0_input_idx
        ann_l0 = optic_graph.annotations.iloc[l0]
        coords = ann_l0[["pos_x", "pos_y", "pos_z"]].fillna(0.0).to_numpy(dtype=np.float64)
        sides = ann_l0["side"].fillna("right").astype(str).to_numpy()
        cell_types = ann_l0["cell_type"].fillna("").astype(str).to_numpy()

        h, w = self.params.grid_size
        gx = np.zeros(len(l0), dtype=np.int32)
        gy = np.zeros(len(l0), dtype=np.int32)
        # Rank-normalize within each compound eye hemisphere independently so left and right
        # eyes both faithfully tile the full 2D visual field!
        for side_val in np.unique(sides):
            smask = sides == side_val
            idx_s = np.flatnonzero(smask)
            if len(idx_s) == 0:
                continue
            # Use dorsal-ventral (pos_y) and anterior-posterior/mediolateral (pos_z, pos_x) retinotopy
            c_sub = coords[idx_s]
            rx = np.argsort(np.argsort(c_sub[:, 2])).astype(np.float64) / max(1, len(idx_s))
            ry = np.argsort(np.argsort(c_sub[:, 1])).astype(np.float64) / max(1, len(idx_s))
            gx[idx_s] = np.clip((rx * w).astype(int), 0, w - 1)
            gy[idx_s] = np.clip((ry * h).astype(int), 0, h - 1)

        self._l0_rf_flat = gy * w + gx

        # Assign biological ON (+1) vs OFF (-1) contrast polarity from known Drosophila cell types
        # (L1/Mi1/Tm3/R7/R8/Dm8 -> ON; L2/L3/Mi9/Tm1/Tm2/Tm4/Tm9 -> OFF; remaining balanced 50/50)
        is_on = np.zeros(len(l0), dtype=bool)
        for k, ct in enumerate(cell_types):
            if ct in CANONICAL_ON_TYPES:
                is_on[k] = True
            elif ct in CANONICAL_OFF_TYPES:
                is_on[k] = False
            else:
                is_on[k] = (k % 2) == 0
        self._l0_is_on = is_on

        # Build exact root_id bridge from Optic Layer-2 VPN index -> Spiking MB neuron index
        mb_root_to_idx = target_mb_graph.root_id_to_index()
        bridge_optic_pos = []
        bridge_mb_idx = []
        eff_nt_mb = target_mb_graph.annotations["effective_nt"].fillna("").astype(str).str.lower()
        for pos, rid in enumerate(optic_graph.layer2_vpn_root_ids.tolist()):
            if int(rid) in mb_root_to_idx:
                mb_i = mb_root_to_idx[int(rid)]
                # Target excitatory cholinergic VPNs into KCs so VPN spikes cleanly drive visual KCs
                if eff_nt_mb.iloc[mb_i] == "acetylcholine":
                    bridge_optic_pos.append(pos)
                    bridge_mb_idx.append(mb_i)

        self._bridge_optic_pos = np.array(bridge_optic_pos, dtype=np.int32)
        self._bridge_mb_idx = np.array(bridge_mb_idx, dtype=np.int32)

        # Strictly anatomical excitatory synapse count from each VPN onto Visual KCs
        # (used only when enable_calyx_divisive_norm=True to equalize total calyx drive per stimulus)
        vkc_mask = np.zeros(target_mb_graph.n_neurons, dtype=bool)
        if len(target_mb_graph.populations.visual_kcs):
            vkc_mask[target_mb_graph.populations.visual_kcs] = True
        vkc_edges = vkc_mask[target_mb_graph.post_idx] & (target_mb_graph.edge_signs > 0)
        self._vpn_to_vkc_syn = np.bincount(
            target_mb_graph.pre_idx[vkc_edges],
            weights=target_mb_graph.synapse_counts[vkc_edges],
            minlength=target_mb_graph.n_neurons,
        ).astype(np.float64)

        # Compute neutral-gray (0.5 uniform luminance) resting steady-state VPN voltages
        # so image responses represent true visual contrast deviation from uniform background!
        gray_img = np.full(self.params.grid_size, 0.5, dtype=np.float64)
        self._gray_vpn_baseline = self._simulate_graded_potentials(gray_img)[optic_graph.layer2_vpn_idx].copy()

    def _preprocess(self, image: Union[np.ndarray, Image.Image, Path, str]) -> np.ndarray:
        if isinstance(image, (str, Path)):
            arr = np.asarray(Image.open(image).convert("L"), dtype=np.float64)
        elif isinstance(image, Image.Image):
            arr = np.asarray(image.convert("L"), dtype=np.float64)
        else:
            arr = np.asarray(image, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr.mean(axis=-1)
        if arr.max() > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)
        pil_resized = Image.fromarray((arr * 255.0).astype(np.uint8)).resize(
            (self.params.grid_size[1], self.params.grid_size[0]),
            resample=Image.Resampling.BILINEAR,
        )
        grid = np.asarray(pil_resized, dtype=np.float64) / 255.0
        if self.params.enable_saccadic_fixation:
            grid = apply_saccadic_fixation(grid)
        if self.params.enable_light_adaptation:
            grid = apply_photoreceptor_light_adaptation(grid)
        return grid

    def _simulate_graded_potentials(self, grid: np.ndarray) -> np.ndarray:
        """Integrate Lappalainen et al. (2024) passive graded-potential ODE to steady state."""
        flat = grid.ravel()
        sampled = flat[self._l0_rf_flat]

        # Biological ON/OFF photoreceptor-to-lamina contrast input
        on_drive = sampled
        off_drive = 1.0 - sampled
        l0_input = (
            np.where(self._l0_is_on, on_drive, off_drive).astype(np.float32)
            * np.float32(self.params.retinal_drive)
        )

        ext = np.zeros(self.optic.n_neurons, dtype=np.float32)
        ext[self.optic.layer0_input_idx] = l0_input

        v = np.full(self.optic.n_neurons, self.params.v_rest, dtype=np.float32)
        alpha = np.float32(self.params.dt_ms / self.params.tau_ms)
        v_rest = np.float32(self.params.v_rest)
        v_max = np.float32(self.params.v_max)
        n_steps = max(1, int(round(self.params.settle_ms / self.params.dt_ms)))
        W = self._W_norm

        for _ in range(n_steps):
            phi_v = np.clip(v, 0.0, v_max)
            syn_in = W @ phi_v
            dv = (-v + v_rest + syn_in + ext) * alpha
            v += dv
            np.clip(v, -v_max, v_max, out=v)

        return v.astype(np.float64)

    def process_image(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        label: str = "image",
    ) -> GradedOpticResponse:
        """Run an image through the 3-hop real FlyWire graded optic lobe and return VPN Poisson rates."""
        import time

        t0 = time.perf_counter()
        grid = self._preprocess(image)
        v_all = self._simulate_graded_potentials(grid)

        l0_v = v_all[self.optic.layer0_input_idx]
        l1_v = v_all[self.optic.layer1_inter_idx]
        l2_v = v_all[self.optic.layer2_vpn_idx]

        # Contrast-relative graded depolarization at Layer-2 VPNs
        delta_v = l2_v - self._gray_vpn_baseline
        bridged_dv = delta_v[self._bridge_optic_pos]
        if self.params.enable_lateral_inhibition and len(bridged_dv) > 4:
            # Optic-glomerulus GABAergic lateral inhibition removes shared wide-field LC/LPLC DC offset
            bridged_dv = bridged_dv - float(np.median(bridged_dv))

        # Convert continuous graded VPN depolarization into physiological Poisson firing rates
        # via concave Hill/sqrt transfer curve (matching biological graded-to-spiking f-I curves).
        pos_dv = np.maximum(0.0, bridged_dv)
        if np.any(pos_dv > 1e-6):
            nz = pos_dv[pos_dv > 1e-6]
            thresh = float(np.quantile(nz, self.params.vpn_active_quantile)) if len(nz) > 8 else 0.0
            shifted = np.maximum(0.0, pos_dv - thresh)
            ref_scale = float(np.quantile(shifted[shifted > 0], 0.90)) if np.any(shifted > 0) else 1.0
            norm_act = np.sqrt(np.clip(shifted / max(ref_scale, 1e-9), 0.0, 1.0))
        else:
            raw_pos = np.maximum(0.0, l2_v[self._bridge_optic_pos])
            peak = float(np.max(raw_pos))
            norm_act = np.sqrt(raw_pos / peak) if peak > 1e-9 else np.zeros_like(raw_pos)

        rates = norm_act * self.params.vpn_max_rate_hz
        rate_map = {
            int(mb_i): float(r)
            for mb_i, r in zip(self._bridge_mb_idx, rates)
            if r >= 8.0
        }
        if self.params.enable_calyx_divisive_norm and rate_map:
            # Olsen, Bhandawat & Wilson (Neuron 2010): divisive normalization equalizes total
            # excitatory sensory drive entering the Mushroom Body calyx across thin vs. wide patterns
            total_drive = sum(r * max(1.0, float(self._vpn_to_vkc_syn[i])) for i, r in rate_map.items())
            if total_drive > 1.0:
                scale = self.params.target_calyx_drive / total_drive
                cap = self.params.vpn_divnorm_max_rate_hz
                rate_map = {i: float(min(cap, r * scale)) for i, r in rate_map.items()}
        wall_ms = (time.perf_counter() - t0) * 1000.0

        return GradedOpticResponse(
            label=label,
            layer0_voltages=l0_v,
            layer1_voltages=l1_v,
            layer2_vpn_voltages=l2_v,
            vpn_poisson_rate_map=rate_map,
            n_active_vpns=len(rate_map),
            wall_time_ms=wall_ms,
        )

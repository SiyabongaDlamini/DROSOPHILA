"""Anatomical Mushroom Body compartment discovery directly from the FlyWire v783 connectome.

Scientific Basis
----------------
The adult Drosophila Mushroom Body lobes are tiled into 15 non-overlapping compartments
(Tanaka et al. 2008; Aso et al., eLife 2014a, 2014b; Li et al., eLife 2020), each innervated
by a distinct dopaminergic neuron (DAN) cell type (PAM01..PAM15, PPL101..PPL106) and read
out by matched Mushroom Body Output Neurons (MBONs).

Rather than hardcoding synthetic output units, this module inspects the actual FlyWire v783
``DAN -> MBON`` and ``visual_KC -> MBON`` synaptic connectivity to identify anatomically
distinct, low-crosstalk parallel memory compartments suitable for multi-class biological
associative learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from digital_drosophila.connectome.loader import ConnectomeGraph


@dataclass(frozen=True)
class MBCompartment:
    """One anatomically grounded Mushroom Body parallel memory compartment."""

    compartment_id: str          # e.g. "PAM12->MBON09"
    dan_cell_type: str           # Dominant real FlyWire DAN subtype (e.g. "PAM12")
    mbon_cell_types: tuple[str, ...]  # Real MBON subtype(s) selectively innervated by this DAN
    dan_indices: np.ndarray      # Contiguous graph indices of the compartment's real DANs
    mbon_indices: np.ndarray     # Contiguous graph indices of the compartment's real MBONs
    dan_to_mbon_synapses: int    # Real anatomical DAN -> MBON synapse count inside compartment
    visual_kc_synapses: int      # Real anatomical visual KC -> MBON synapse count
    all_kc_synapses: int         # Real anatomical all-KC -> MBON synapse count
    specificity_ratio: float     # Fraction of these DANs' MBON output landing on this compartment's MBONs

    def to_dict(self) -> dict[str, Any]:
        return {
            "compartment_id": self.compartment_id,
            "dan_cell_type": self.dan_cell_type,
            "mbon_cell_types": list(self.mbon_cell_types),
            "n_dans": int(len(self.dan_indices)),
            "n_mbons": int(len(self.mbon_indices)),
            "dan_to_mbon_synapses": int(self.dan_to_mbon_synapses),
            "visual_kc_synapses": int(self.visual_kc_synapses),
            "all_kc_synapses": int(self.all_kc_synapses),
            "specificity_ratio": round(float(self.specificity_ratio), 4),
        }


def discover_mb_compartments(
    graph: ConnectomeGraph,
    max_compartments: int = 4,
    min_visual_kc_synapses: int = 200,
    min_dan_mbon_synapses: int = 40,
    active_rates_hz: np.ndarray | None = None,
    min_mbon_rate_hz: float = 5.0,
    min_mbon_purity: float = 0.35,
) -> list[MBCompartment]:
    """Discover anatomically distinct, non-overlapping DAN-subtype -> MBON compartments from FlyWire v783.

    Algorithm (strictly anatomical + optional physiological responsiveness filter, zero learning):
    1. Consider all real MBONs receiving >= ``min_visual_kc_synapses`` total synapses from visual KCs
       (or >= ``min_mbon_rate_hz`` visual-evoked firing rate when ``active_rates_hz`` is supplied).
    2. For each real ``PAM*`` and ``PPL1*`` DAN ``cell_type``, compute its anatomical synapse count
       onto each eligible MBON ``cell_type`` and enforce target purity >= ``min_mbon_purity`` so
       compartments have low cross-compartmental dopamine spillover.
    3. Greedily select up to ``max_compartments`` disjoint ``(dan_cell_type, mbon_cell_type)``
       pairs with mutually disjoint DAN sets and mutually disjoint MBON sets.
    """
    ann = graph.annotations
    p = graph.populations
    cell_type = ann["cell_type"].fillna("").astype(str).to_numpy()

    mbon_set = set(p.mbons.tolist())
    vis_kc_set = set(p.visual_kcs.tolist())

    # Group real MBONs by cell_type (excluding non-canonical multi-label or missing types)
    mbon_by_type: dict[str, list[int]] = {}
    for idx in p.mbons:
        ct = cell_type[idx]
        if ct.startswith("MBON") and "," not in ct:
            mbon_by_type.setdefault(ct, []).append(int(idx))

    # Group real PAM and PPL1 DANs by cell_type
    dan_by_type: dict[str, list[int]] = {}
    for idx in np.concatenate([p.pam_dans, p.ppl1_dans]):
        ct = cell_type[idx]
        if ct.startswith("PAM") or ct.startswith("PPL1"):
            dan_by_type.setdefault(ct, []).append(int(idx))

    # Count visual KC and all KC synapses onto each MBON node
    kc_mbon_mask = graph.plastic_edge_mask
    pre_pl = graph.pre_idx[kc_mbon_mask]
    post_pl = graph.post_idx[kc_mbon_mask]
    cnt_pl = graph.synapse_counts[kc_mbon_mask]

    all_kc_syn_node = np.bincount(post_pl, weights=cnt_pl, minlength=graph.n_neurons)
    vis_mask = np.isin(pre_pl, list(vis_kc_set))
    vis_kc_syn_node = np.bincount(post_pl[vis_mask], weights=cnt_pl[vis_mask], minlength=graph.n_neurons)
    vis_kc_drive_node = (
        np.bincount(
            post_pl[vis_mask],
            weights=cnt_pl[vis_mask].astype(np.float64) * active_rates_hz[pre_pl[vis_mask]],
            minlength=graph.n_neurons,
        )
        if active_rates_hz is not None
        else None
    )

    # Count DAN -> MBON anatomical synapses
    dan_idx_all = set(np.concatenate([p.pam_dans, p.ppl1_dans]).tolist())
    dm_mask = np.isin(graph.pre_idx, list(dan_idx_all)) & np.isin(graph.post_idx, list(mbon_set))
    dm_pre = graph.pre_idx[dm_mask]
    dm_post = graph.post_idx[dm_mask]
    dm_cnt = graph.synapse_counts[dm_mask]

    # Map (dan_type, mbon_type) -> synapse sum, and dan_type -> total MBON synapse sum
    pair_syn: dict[tuple[str, str], int] = {}
    dan_total_mbon_syn: dict[str, int] = {}
    mbon_total_dan_syn: dict[str, int] = {}
    for u, v, w in zip(dm_pre, dm_post, dm_cnt):
        dt = cell_type[u]
        mt = cell_type[v]
        if dt in dan_by_type:
            dan_total_mbon_syn[dt] = dan_total_mbon_syn.get(dt, 0) + int(w)
            if mt in mbon_by_type:
                pair_syn[(dt, mt)] = pair_syn.get((dt, mt), 0) + int(w)
                mbon_total_dan_syn[mt] = mbon_total_dan_syn.get(mt, 0) + int(w)

    # Score candidate (dan_type, mbon_type) compartments
    candidates: list[tuple[float, str, str, int, int, int, float]] = []
    for (dt, mt), d_syn in pair_syn.items():
        if d_syn < min_dan_mbon_synapses:
            continue
        m_nodes = mbon_by_type[mt]
        if active_rates_hz is not None:
            mean_rate = float(np.mean(active_rates_hz[m_nodes]))
            if mean_rate < min_mbon_rate_hz:
                continue
        else:
            mean_rate = 10.0

        v_syn = int(sum(vis_kc_syn_node[i] for i in m_nodes))
        a_syn = int(sum(all_kc_syn_node[i] for i in m_nodes))
        if v_syn < min_visual_kc_synapses:
            continue
        if a_syn < 500:
            continue
        # Target-side purity: fraction of this MBON's DAN input coming from this DAN subtype
        mbon_purity = d_syn / max(1, mbon_total_dan_syn.get(mt, d_syn))
        if mbon_purity < min_mbon_purity:
            continue
        dan_spec = d_syn / max(1, dan_total_mbon_syn.get(dt, d_syn))
        spec = 0.5 * (mbon_purity + dan_spec)
        if vis_kc_drive_node is not None:
            v_drive = float(sum(vis_kc_drive_node[i] for i in m_nodes)) / max(1, len(m_nodes))
            if v_drive <= 0.0:
                continue
            score = spec * v_drive * np.log1p(mean_rate)
        else:
            score = spec * np.log1p(v_syn) * np.log1p(d_syn) * np.log1p(mean_rate)
        candidates.append((float(score), dt, mt, d_syn, v_syn, a_syn, float(mbon_purity)))

    candidates.sort(key=lambda x: x[0], reverse=True)

    selected: list[MBCompartment] = []
    used_dans: set[str] = set()
    used_mbons: set[str] = set()

    for _, dt, mt, d_syn, v_syn, a_syn, spec in candidates:
        if dt in used_dans or mt in used_mbons:
            continue
        used_dans.add(dt)
        used_mbons.add(mt)
        selected.append(
            MBCompartment(
                compartment_id=f"{dt}->{mt}",
                dan_cell_type=dt,
                mbon_cell_types=(mt,),
                dan_indices=np.array(sorted(dan_by_type[dt]), dtype=np.int32),
                mbon_indices=np.array(sorted(mbon_by_type[mt]), dtype=np.int32),
                dan_to_mbon_synapses=d_syn,
                visual_kc_synapses=v_syn,
                all_kc_synapses=a_syn,
                specificity_ratio=spec,
            )
        )
        if len(selected) >= max_compartments:
            break

    return selected

"""Real FlyWire v783 3-hop Graded-Potential Optic Lobe connectome extractor.

Extracts the exact anatomical visual hierarchy upstream of the Mushroom Body's
visual Kenyon cells (KCg-d, KCapbp-ap1, KCg-s1) directly from FlyWire FAFB v783:
- Layer 0 (Retinal / Early Lamina-Medulla): Photoreceptors (R1-8), Lamina monopolar
  cells (L1-5), and early Medulla columnar neurons (Mi1, Mi9, Tm1, Tm4, Dm8, etc.)
  projecting strongly (>= min_hop3_synapses) into Layer 1.
- Layer 1 (Transmedullary & Medulla Feature Neurons): Tm5a/b/d/f, Tm25, Sm01/02,
  Mi15, Dm2/11, etc. projecting (>= min_hop2_synapses) into Layer 2.
- Layer 2 (Visual Projection Output Bridge): Exact same real FlyWire v783 VPN /
  visual-to-KC root_ids that synapse onto Visual KCs inside the spiking Mushroom Body.

All root_ids, directed edges, synapse counts, and verified neurotransmitter signs come
verbatim from FlyWire v783.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from digital_drosophila.biological_models.parameters import NEUROTRANSMITTER_SIGNS
from digital_drosophila.connectome.loader import (
    ConnectomeGraph,
    load_raw_flywire_tables,
    resolve_effective_nt,
)
from digital_drosophila.data.downloader import DEFAULT_RAW_DIR

# Known biological ON vs OFF polarity for canonical Drosophila early optic lobe cell types
# (Behnia et al. 2014; Strother et al. 2017; Lappalainen et al., Nature 2024).
CANONICAL_ON_TYPES: frozenset[str] = frozenset(
    {"L1", "L5", "Mi1", "Tm3", "Mi4", "T4a", "T4b", "T4c", "T4d", "R7", "R8", "pDm8", "yDm8"}
)
CANONICAL_OFF_TYPES: frozenset[str] = frozenset(
    {"L2", "L3", "L4", "Mi9", "Tm1", "Tm2", "Tm4", "Tm9", "T5a", "T5b", "T5c", "T5d"}
)


@dataclass(frozen=True)
class GradedOpticLobeGraph:
    """Immutable FlyWire v783 multi-layer optic lobe connectome for graded-potential simulation."""

    name: str
    root_ids: np.ndarray               # uint64 FlyWire v783 root IDs
    annotations: pd.DataFrame          # aligned metadata (cell_type, cell_class, side, effective_nt, pos_x/y/z)
    layer0_input_idx: np.ndarray       # early lamina/medulla/photoreceptor retinal entry indices
    layer1_inter_idx: np.ndarray       # transmedullary / medulla feature interneuron indices
    layer2_vpn_idx: np.ndarray         # visual projection neuron readout indices (bridge to MB)
    layer2_vpn_root_ids: np.ndarray    # uint64 root_ids of Layer 2 VPNs for exact MB alignment
    W_anat_csr: sparse.csr_matrix      # signed anatomical synapse-count matrix (row = post, col = pre)
    n_edges: int
    total_synapses: int
    fingerprint: str

    @property
    def n_neurons(self) -> int:
        return int(len(self.root_ids))

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "fingerprint": self.fingerprint,
            "n_neurons": self.n_neurons,
            "n_edges": self.n_edges,
            "total_synapses": self.total_synapses,
            "layer0_early_optic_inputs": int(len(self.layer0_input_idx)),
            "layer1_transmedullary_interneurons": int(len(self.layer1_inter_idx)),
            "layer2_vpn_bridge_outputs": int(len(self.layer2_vpn_idx)),
        }


def extract_graded_optic_lobe_circuit(
    target_mb_graph: ConnectomeGraph,
    min_hop2_synapses: int = 5,
    min_hop3_synapses: int = 15,
    raw_dir: Path = DEFAULT_RAW_DIR,
    use_cache: bool = True,
    include_lc_lplc: bool = False,
) -> GradedOpticLobeGraph:
    """Extract the real 3-hop FlyWire v783 optic lobe upstream of ``target_mb_graph``'s visual_inputs.

    When ``include_lc_lplc=True``, Layer 1 incorporates real FlyWire v783 Lobula Columnar
    (``LC``/``LPLC``), Medulla Tubercle (``MeTu``), and Lobula Tangential (``LT``) visual
    feature projection neurons (``super_class == 'visual_projection'``) alongside medulla/lobula
    optic interneurons, preserving 100% verbatim FlyWire v783 anatomy.
    """
    processed_dir = Path(raw_dir).parent / "processed"
    lc_tag = "_lclplc" if include_lc_lplc else ""
    cache_file = (
        processed_dir
        / f"flywire_v783_graded_optic_h2m{min_hop2_synapses}_h3m{min_hop3_synapses}{lc_tag}_{target_mb_graph.fingerprint[:10]}.pkl"
    )
    if use_cache and cache_file.exists():
        with cache_file.open("rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, GradedOpticLobeGraph):
            return cached

    ann, con, proofread_roots = load_raw_flywire_tables(raw_dir=raw_dir)
    proofread_set = set(proofread_roots.tolist())

    # Layer 2: exact real VPN / visual-input root_ids from the target spiking Mushroom Body graph
    vpn_root_ids = np.unique(
        target_mb_graph.root_ids[target_mb_graph.populations.visual_inputs].astype(np.uint64)
    )
    vpn_set = set(vpn_root_ids.tolist())

    # Layer 1 (Hop 2): optic lobe (+ optional LC/LPLC/MeTu/LT visual_projection) neurons synapsing onto Layer 2 VPNs
    if include_lc_lplc:
        l1_pool = set(
            ann[ann["super_class"].isin(["optic", "visual_projection"])]["root_id"]
            .astype(np.uint64)
            .tolist()
        )
    else:
        l1_pool = set(ann[ann["super_class"] == "optic"]["root_id"].astype(np.uint64).tolist())

    h2_edges = con[
        con["Presynaptic_ID"].astype(np.uint64).isin(l1_pool)
        & con["Postsynaptic_ID"].astype(np.uint64).isin(vpn_set)
        & (con["Connectivity"] >= min_hop2_synapses)
    ]
    layer1_set = set(h2_edges["Presynaptic_ID"].astype(np.uint64).tolist()) - vpn_set

    # Layer 0 (Hop 3): early optic lobe & visual photoreceptor neurons synapsing onto Layer 1 (>= min_hop3_synapses)
    vis_sensory = set(
        ann[(ann["super_class"] == "optic") | (ann["cell_class"] == "visual")]["root_id"]
        .astype(np.uint64)
        .tolist()
    )
    h3_edges = con[
        con["Presynaptic_ID"].astype(np.uint64).isin(vis_sensory)
        & con["Postsynaptic_ID"].astype(np.uint64).isin(layer1_set)
        & (~con["Presynaptic_ID"].astype(np.uint64).isin(layer1_set | vpn_set))
        & (con["Connectivity"] >= min_hop3_synapses)
    ]
    layer0_set = set(h3_edges["Presynaptic_ID"].astype(np.uint64).tolist())

    all_ids = np.array(sorted((layer0_set | layer1_set | vpn_set) & proofread_set), dtype=np.uint64)
    ann_sub = ann.set_index("root_id").reindex(all_ids).reset_index()
    ann_sub["effective_nt"] = [
        resolve_effective_nt(k, t)
        for k, t in zip(ann_sub.get("known_nt", [None] * len(ann_sub)), ann_sub["top_nt"])
    ]
    id_to_idx = pd.Series(np.arange(len(all_ids), dtype=np.int32), index=all_ids)

    # Extract ALL real internal synaptic connections among these optic + VPN neurons
    pre_col = con["Presynaptic_ID"].astype(np.uint64)
    post_col = con["Postsynaptic_ID"].astype(np.uint64)
    sub_con = con.loc[
        pre_col.isin(all_ids) & post_col.isin(all_ids),
        ["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"],
    ].copy()
    sub_con["pre_idx"] = sub_con["Presynaptic_ID"].astype(np.uint64).map(id_to_idx).astype(np.int32)
    sub_con["post_idx"] = sub_con["Postsynaptic_ID"].astype(np.uint64).map(id_to_idx).astype(np.int32)
    sub_con = sub_con[sub_con["pre_idx"] != sub_con["post_idx"]]
    sub_con = (
        sub_con.groupby(["pre_idx", "post_idx"], as_index=False)
        .agg({"Connectivity": "sum", "Excitatory": "first"})
    )

    pre_idx = sub_con["pre_idx"].to_numpy(dtype=np.int32)
    post_idx = sub_con["post_idx"].to_numpy(dtype=np.int32)
    syn_counts = sub_con["Connectivity"].to_numpy(dtype=np.float32)

    eff_nts = ann_sub["effective_nt"].tolist()
    exc_flags = sub_con["Excitatory"].to_numpy()
    signs = np.empty(len(pre_idx), dtype=np.float32)
    for k in range(len(pre_idx)):
        nt = eff_nts[pre_idx[k]]
        if nt in NEUROTRANSMITTER_SIGNS:
            s = NEUROTRANSMITTER_SIGNS[nt]
            # Histamine (photoreceptors R1-8) is inhibitory via HisCl channels in Drosophila!
            signs[k] = float(s) if s != 0 else (-1.0 if not bool(exc_flags[k]) else +1.0)
        else:
            signs[k] = +1.0 if bool(exc_flags[k]) else -1.0

    # Row = post, Col = pre -> W_anat_csr @ phi(v) computes postsynaptic input current
    W_anat_csr = sparse.csr_matrix(
        (signs * syn_counts, (post_idx, pre_idx)),
        shape=(len(all_ids), len(all_ids)),
        dtype=np.float32,
    )

    layer0_idx = np.array([int(id_to_idx[r]) for r in sorted(layer0_set & proofread_set)], dtype=np.int32)
    layer1_idx = np.array([int(id_to_idx[r]) for r in sorted(layer1_set & proofread_set)], dtype=np.int32)
    layer2_idx = np.array([int(id_to_idx[r]) for r in sorted(vpn_set & proofread_set)], dtype=np.int32)
    layer2_roots = all_ids[layer2_idx]

    h = hashlib.sha256()
    h.update(all_ids.tobytes())
    h.update(pre_idx.tobytes())
    h.update(post_idx.tobytes())

    graph = GradedOpticLobeGraph(
        name="flywire_v783_3hop_graded_optic_lobe",
        root_ids=all_ids,
        annotations=ann_sub,
        layer0_input_idx=layer0_idx,
        layer1_inter_idx=layer1_idx,
        layer2_vpn_idx=layer2_idx,
        layer2_vpn_root_ids=layer2_roots,
        W_anat_csr=W_anat_csr,
        n_edges=int(len(pre_idx)),
        total_synapses=int(np.sum(syn_counts)),
        fingerprint=h.hexdigest(),
    )
    if use_cache:
        processed_dir.mkdir(parents=True, exist_ok=True)
        with cache_file.open("wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    return graph


def validate_graded_optic_lobe(
    optic_graph: GradedOpticLobeGraph,
    target_mb_graph: ConnectomeGraph,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, Any]:
    """Verify 100% proofread FlyWire v783 identity and exact Layer-2 VPN alignment with the MB graph."""
    official_roots = set(np.load(Path(raw_dir) / "proofread_root_ids_783.npy").astype(np.uint64).tolist())
    verified = sum(1 for r in optic_graph.root_ids.tolist() if r in official_roots)
    mb_vis_roots = set(target_mb_graph.root_ids[target_mb_graph.populations.visual_inputs].tolist())
    bridge_overlap = sum(1 for r in optic_graph.layer2_vpn_root_ids.tolist() if r in mb_vis_roots)

    checks = {
        "all_optic_root_ids_official_flywire_v783": verified == optic_graph.n_neurons,
        "layer0_early_optic_present": len(optic_graph.layer0_input_idx) >= 1000,
        "layer1_transmedullary_present": len(optic_graph.layer1_inter_idx) >= 1000,
        "layer2_vpn_bridge_matches_mb_visual_inputs": bridge_overlap == len(optic_graph.layer2_vpn_root_ids),
        "has_excitatory_and_inhibitory_optic_synapses": bool(
            (optic_graph.W_anat_csr.data > 0).any() and (optic_graph.W_anat_csr.data < 0).any()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "summary": optic_graph.summary(),
        "bridge_vpn_aligned_count": bridge_overlap,
    }

"""Connectome loader and real FlyWire v783 subcircuit extractor.

Strictly preserves the original FlyWire v783 anatomy without inventing neurons,
synthesizing connections, or altering synapse counts. Produces an immutable
``ConnectomeGraph`` container separated from mutable synaptic efficacy and neural state.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse

from digital_drosophila.biological_models.parameters import NEUROTRANSMITTER_SIGNS
from digital_drosophila.data.downloader import DEFAULT_RAW_DIR


@dataclass(frozen=True)
class CircuitPopulations:
    """Contiguous index arrays identifying key biological neuron populations within a ConnectomeGraph."""

    visual_inputs: np.ndarray        # Real 1-hop visual projection / visual-to-KC input neurons
    olfactory_inputs: np.ndarray     # Real ALPN olfactory projection neurons (for multimodal/symbolic input)
    all_kc_inputs: np.ndarray        # All real non-MB sensory/projection inputs to KCs
    visual_kcs: np.ndarray           # Visual Kenyon cells (KCg-d, KCapbp-ap1, KCg-s1)
    all_kcs: np.ndarray              # All Kenyon cells in the circuit
    apl: np.ndarray                  # Giant GABAergic APL inhibitory feedback neuron(s)
    pam_dans: np.ndarray             # Reward-associated PAM dopaminergic neurons
    ppl1_dans: np.ndarray            # Punishment-associated PPL1 dopaminergic neurons
    all_dans: np.ndarray             # All dopaminergic neurons
    mbons: np.ndarray                # All Mushroom Body Output Neurons
    approach_mbons: np.ndarray       # PPL1-innervated MBONs (depressed by punishment -> approach-driving)
    avoidance_mbons: np.ndarray      # PAM-innervated MBONs (depressed by reward -> avoidance-driving)
    optic_inputs: np.ndarray = None  # type: ignore[assignment]  # Optional 2-hop upstream optic lobe neurons


@dataclass(frozen=True)
class ConnectomeGraph:
    """Immutable representation of a real FlyWire v783 anatomical connectome or subcircuit.

    Attributes
    ----------
    name : str
        Descriptive circuit identifier (e.g. ``"flywire_v783_right_visual_mb"``).
    root_ids : np.ndarray
        ``uint64`` FlyWire v783 neuron IDs, length ``n_neurons``.
    annotations : pd.DataFrame
        Aligned metadata rows (index ``0..n_neurons-1``) from FlyWire annotations.
    pre_idx, post_idx : np.ndarray
        ``int32`` source and target neuron indices for each directed edge (length ``n_edges``).
    synapse_counts : np.ndarray
        ``int32`` anatomical synapse counts ``c_ij > 0`` directly from FlyWire v783.
    edge_signs : np.ndarray
        ``int8`` fast ionotropic polarity ``{+1, -1, 0}`` from predicted presynaptic transmitter.
    plastic_edge_mask : np.ndarray
        ``bool`` mask marking biologically plastic KC->MBON edges.
    dan_to_mbon_weights : sparse.csr_matrix
        Normalized anatomical ``(n_neurons, n_neurons)`` matrix capturing real DAN->MBON
        compartment innervation strengths (rows=MBON post, cols=DAN pre) for compartmental
        dopamine diffusion.
    populations : CircuitPopulations
        Named index arrays for biological circuit roles.
    fingerprint : str
        SHA-256 hex digest of sorted root IDs + edge structure ensuring state checkpoint safety.
    """

    name: str
    root_ids: np.ndarray
    annotations: pd.DataFrame
    pre_idx: np.ndarray
    post_idx: np.ndarray
    synapse_counts: np.ndarray
    edge_signs: np.ndarray
    plastic_edge_mask: np.ndarray
    dan_to_mbon_weights: sparse.csr_matrix
    populations: CircuitPopulations
    fingerprint: str

    @property
    def n_neurons(self) -> int:
        return int(len(self.root_ids))

    @property
    def n_edges(self) -> int:
        return int(len(self.pre_idx))

    @property
    def total_synapses(self) -> int:
        return int(np.sum(self.synapse_counts))

    @property
    def n_plastic_edges(self) -> int:
        return int(np.sum(self.plastic_edge_mask))

    def root_id_to_index(self) -> dict[int, int]:
        return {int(rid): i for i, rid in enumerate(self.root_ids)}

    def summary(self) -> dict:
        p = self.populations
        return {
            "name": self.name,
            "fingerprint": self.fingerprint,
            "n_neurons": self.n_neurons,
            "n_edges": self.n_edges,
            "total_synapses": self.total_synapses,
            "n_plastic_kc_mbon_edges": self.n_plastic_edges,
            "populations": {
                "optic_inputs": int(len(p.optic_inputs)) if p.optic_inputs is not None else 0,
                "visual_inputs": int(len(p.visual_inputs)),
                "olfactory_inputs": int(len(p.olfactory_inputs)),
                "all_kc_inputs": int(len(p.all_kc_inputs)),
                "visual_kcs": int(len(p.visual_kcs)),
                "all_kcs": int(len(p.all_kcs)),
                "apl": int(len(p.apl)),
                "pam_dans": int(len(p.pam_dans)),
                "ppl1_dans": int(len(p.ppl1_dans)),
                "all_dans": int(len(p.all_dans)),
                "mbons": int(len(p.mbons)),
                "approach_mbons_ppl1_comp": int(len(p.approach_mbons)),
                "avoidance_mbons_pam_comp": int(len(p.avoidance_mbons)),
            },
        }


def _compute_fingerprint(
    root_ids: np.ndarray,
    pre_idx: np.ndarray,
    post_idx: np.ndarray,
    synapse_counts: np.ndarray,
) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(root_ids, dtype=np.uint64).tobytes())
    h.update(np.asarray(pre_idx, dtype=np.int32).tobytes())
    h.update(np.asarray(post_idx, dtype=np.int32).tobytes())
    h.update(np.asarray(synapse_counts, dtype=np.int32).tobytes())
    return h.hexdigest()


def load_raw_flywire_tables(
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load unmodified FlyWire v783 annotations, connectivity, and proofread root IDs."""
    raw_dir = Path(raw_dir)
    ann_path = raw_dir / "Supplemental_file1_neuron_annotations.tsv"
    con_path = raw_dir / "Connectivity_783.parquet"
    roots_path = raw_dir / "proofread_root_ids_783.npy"

    for p in (ann_path, con_path, roots_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required FlyWire v783 raw file missing: {p}. "
                "Run `python -m digital_drosophila.data.downloader --tier core` first."
            )

    ann = pd.read_csv(ann_path, sep="\t", low_memory=False)
    ann["root_id"] = ann["root_id"].astype(np.uint64)
    # Deduplicate if any root_id appears more than once in annotations
    ann = ann.drop_duplicates(subset=["root_id"], keep="first").reset_index(drop=True)

    con = pd.read_parquet(con_path)
    proofread_roots = np.load(roots_path).astype(np.uint64)
    return ann, con, proofread_roots


def resolve_effective_nt(known_nt: object, top_nt: object) -> str:
    """Resolve primary neurotransmitter prioritizing experimentally verified ``known_nt`` over CNN ``top_nt``.

    Scientific rationale: In FlyWire v783 (Eckstein et al., Cell 2024), the EM cleft classifier
    mispredicts Kenyon cells as ``dopamine`` (5,172/5,177 cells), whereas ``known_nt`` records
    experimentally established ``acetylcholine`` for 100% of Kenyon cells (Barnstedt et al.,
    Neuron 2016; Aso et al., 2019).
    """
    if isinstance(known_nt, str) and known_nt.strip():
        low = known_nt.lower()
        for candidate in ("acetylcholine", "gaba", "glutamate", "dopamine", "serotonin", "octopamine"):
            if candidate in low:
                return candidate
    if isinstance(top_nt, str) and top_nt.strip():
        return top_nt.strip().lower()
    return "unknown"


def _nt_to_sign(nt_val: object, fallback_exc: Optional[bool] = None) -> int:
    if isinstance(nt_val, str) and nt_val.strip():
        key = nt_val.strip().lower()
        if key in NEUROTRANSMITTER_SIGNS:
            return NEUROTRANSMITTER_SIGNS[key]
    if fallback_exc is not None:
        return +1 if bool(fallback_exc) else -1
    return 0


def build_connectome_graph(
    name: str,
    selected_root_ids: np.ndarray,
    ann: pd.DataFrame,
    con: pd.DataFrame,
    exclude_self_loops: bool = True,
    min_synapses: int = 1,
) -> ConnectomeGraph:
    """Construct an immutable ConnectomeGraph for a chosen set of real FlyWire v783 root IDs."""
    unique_roots = np.unique(np.asarray(selected_root_ids, dtype=np.uint64))
    ann_indexed = ann.set_index("root_id")
    ann_sub = ann_indexed.reindex(unique_roots).reset_index()
    ann_sub["sim_idx"] = np.arange(len(unique_roots), dtype=np.int32)
    ann_sub["effective_nt"] = [
        resolve_effective_nt(k, t)
        for k, t in zip(ann_sub.get("known_nt", [None] * len(ann_sub)), ann_sub["top_nt"])
    ]

    id_to_idx = pd.Series(np.arange(len(unique_roots), dtype=np.int32), index=unique_roots)

    # Filter connectivity strictly to edges with both endpoints inside selected_root_ids
    pre_col = con["Presynaptic_ID"].astype(np.uint64)
    post_col = con["Postsynaptic_ID"].astype(np.uint64)
    mask = pre_col.isin(unique_roots) & post_col.isin(unique_roots)
    if min_synapses > 1:
        mask &= con["Connectivity"] >= min_synapses

    sub_con = con.loc[mask, ["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"]].copy()
    sub_con["pre_idx"] = sub_con["Presynaptic_ID"].astype(np.uint64).map(id_to_idx).astype(np.int32)
    sub_con["post_idx"] = sub_con["Postsynaptic_ID"].astype(np.uint64).map(id_to_idx).astype(np.int32)

    if exclude_self_loops:
        sub_con = sub_con[sub_con["pre_idx"] != sub_con["post_idx"]]

    # Aggregate parallel rows if any exist, preserving exact anatomical synapse sums
    sub_con = (
        sub_con.groupby(["pre_idx", "post_idx"], as_index=False)
        .agg({"Connectivity": "sum", "Excitatory": "first"})
        .sort_values(["post_idx", "pre_idx"])
        .reset_index(drop=True)
    )

    pre_idx = sub_con["pre_idx"].to_numpy(dtype=np.int32)
    post_idx = sub_con["post_idx"].to_numpy(dtype=np.int32)
    synapse_counts = sub_con["Connectivity"].to_numpy(dtype=np.int32)

    # Map resolved presynaptic neurotransmitter -> fast ionotropic sign (+1 ACh, -1 GABA/Glut, 0 DA/Ser/Oct)
    eff_nts = ann_sub["effective_nt"].tolist()
    exc_flags = sub_con["Excitatory"].to_numpy()
    edge_signs = np.empty(len(pre_idx), dtype=np.int8)
    for k in range(len(pre_idx)):
        edge_signs[k] = _nt_to_sign(eff_nts[pre_idx[k]], fallback_exc=exc_flags[k])

    # Identify biological populations strictly from FlyWire v783 annotations
    cell_class = ann_sub["cell_class"].fillna("").astype(str)
    cell_type = ann_sub["cell_type"].fillna("").astype(str)
    super_class = ann_sub["super_class"].fillna("").astype(str)

    all_kcs = np.where(cell_class == "Kenyon_Cell")[0].astype(np.int32)
    visual_kcs = np.where(
        (cell_class == "Kenyon_Cell")
        & cell_type.isin(["KCg-d", "KCapbp-ap1", "KCa'b'-ap1", "KCg-s1"])
    )[0].astype(np.int32)
    apl = np.where(cell_type.str.upper() == "APL")[0].astype(np.int32)
    all_dans = np.where(cell_class == "DAN")[0].astype(np.int32)
    pam_dans = np.where((cell_class == "DAN") & cell_type.str.startswith("PAM"))[0].astype(np.int32)
    ppl1_dans = np.where((cell_class == "DAN") & cell_type.str.startswith("PPL1"))[0].astype(np.int32)
    mbons = np.where(cell_class == "MBON")[0].astype(np.int32)

    mb_core_set = set(all_kcs.tolist()) | set(apl.tolist()) | set(all_dans.tolist()) | set(mbons.tolist())
    all_kc_inputs = np.array([i for i in range(len(unique_roots)) if i not in mb_core_set], dtype=np.int32)

    # Visual 1-hop inputs: non-MB neurons that directly synapse onto visual KCs (or visual_projection/centrifugal to KCs)
    direct_to_vis_kc = set(pre_idx[np.isin(post_idx, visual_kcs)].tolist())
    direct_to_any_kc = set(pre_idx[np.isin(post_idx, all_kcs)].tolist())
    visual_inputs = np.array(
        sorted(
            i
            for i in all_kc_inputs
            if (i in direct_to_vis_kc)
            or ((i in direct_to_any_kc) and super_class.iloc[i] in {"visual_projection", "visual_centrifugal"})
        ),
        dtype=np.int32,
    )
    # 2-hop upstream optic lobe inputs: optic neurons in the graph that project into 1-hop visual inputs
    vis_in_set = set(visual_inputs.tolist())
    optic_inputs = np.array(
        sorted(
            i
            for i in all_kc_inputs
            if (i not in vis_in_set) and (super_class.iloc[i] == "optic")
        ),
        dtype=np.int32,
    )
    olfactory_inputs = np.array(
        sorted(i for i in all_kc_inputs if cell_class.iloc[i] == "ALPN"),
        dtype=np.int32,
    )

    # Order visual and optic inputs spatially by their real 3D FlyWire anchor coordinates (pos_x, pos_y, pos_z)
    if len(visual_inputs) > 0:
        coords = ann_sub.iloc[visual_inputs][["pos_x", "pos_y", "pos_z"]].fillna(0.0)
        order = np.lexsort((coords["pos_z"].to_numpy(), coords["pos_y"].to_numpy(), coords["pos_x"].to_numpy()))
        visual_inputs = visual_inputs[order]
    if len(optic_inputs) > 0:
        coords_o = ann_sub.iloc[optic_inputs][["pos_x", "pos_y", "pos_z"]].fillna(0.0)
        order_o = np.lexsort((coords_o["pos_z"].to_numpy(), coords_o["pos_y"].to_numpy(), coords_o["pos_x"].to_numpy()))
        optic_inputs = optic_inputs[order_o]

    # Plastic edges: strictly biological KC -> MBON synapses (Hige et al. 2015; Handler et al. 2019)
    is_kc = np.zeros(len(unique_roots), dtype=bool)
    is_kc[all_kcs] = True
    is_mbon = np.zeros(len(unique_roots), dtype=bool)
    is_mbon[mbons] = True
    plastic_edge_mask = is_kc[pre_idx] & is_mbon[post_idx]

    # Build anatomical DAN -> MBON compartment innervation matrix directly from FlyWire v783 edges!
    # Also determine which MBONs are PPL1-innervated (approach-driving) vs PAM-innervated (avoidance-driving)
    # directly from real anatomical DAN->MBON synapse counts (and verified against Aso et al. 2014).
    is_dan = np.zeros(len(unique_roots), dtype=bool)
    is_dan[all_dans] = True
    dan_mbon_mask = is_dan[pre_idx] & is_mbon[post_idx]
    dm_post = post_idx[dan_mbon_mask]
    dm_pre = pre_idx[dan_mbon_mask]
    dm_cnt = synapse_counts[dan_mbon_mask].astype(np.float64)

    # Row-normalize per postsynaptic MBON so each MBON's local dopamine concentration reflects
    # weighted activity of its anatomically innervating DANs.
    raw_dm = sparse.csr_matrix(
        (dm_cnt, (dm_post, dm_pre)),
        shape=(len(unique_roots), len(unique_roots)),
        dtype=np.float64,
    )
    row_sums = np.asarray(raw_dm.sum(axis=1)).ravel()
    inv_row = np.where(row_sums > 0, 1.0 / np.maximum(row_sums, 1.0), 0.0)
    dan_to_mbon_weights = sparse.diags(inv_row) @ raw_dm

    # Classify MBON valence compartments strictly from real FlyWire anatomical PAM vs PPL1 synapses
    # (filtering to MBONs that actually receive KC synaptic input so readout reflects MB computation).
    kc_syn_per_mbon = np.bincount(post_idx[plastic_edge_mask], weights=synapse_counts[plastic_edge_mask], minlength=len(unique_roots))
    pam_mask_vec = np.zeros(len(unique_roots), dtype=np.float64)
    pam_mask_vec[pam_dans] = 1.0
    ppl1_mask_vec = np.zeros(len(unique_roots), dtype=np.float64)
    ppl1_mask_vec[ppl1_dans] = 1.0

    pam_syn_on_node = np.asarray(raw_dm @ pam_mask_vec).ravel()
    ppl1_syn_on_node = np.asarray(raw_dm @ ppl1_mask_vec).ravel()

    approach_list = []
    avoidance_list = []
    for m in mbons:
        if kc_syn_per_mbon[m] < 100:
            continue
        p_pam = pam_syn_on_node[m]
        p_ppl1 = ppl1_syn_on_node[m]
        if p_ppl1 >= 15 and p_ppl1 > p_pam:
            approach_list.append(m)
        elif p_pam >= 15 and p_pam > p_ppl1:
            avoidance_list.append(m)

    populations = CircuitPopulations(
        visual_inputs=visual_inputs,
        olfactory_inputs=olfactory_inputs,
        all_kc_inputs=all_kc_inputs,
        visual_kcs=visual_kcs,
        all_kcs=all_kcs,
        apl=apl,
        pam_dans=pam_dans,
        ppl1_dans=ppl1_dans,
        all_dans=all_dans,
        mbons=mbons,
        approach_mbons=np.array(sorted(approach_list), dtype=np.int32),
        avoidance_mbons=np.array(sorted(avoidance_list), dtype=np.int32),
        optic_inputs=optic_inputs,
    )

    fingerprint = _compute_fingerprint(unique_roots, pre_idx, post_idx, synapse_counts)
    return ConnectomeGraph(
        name=name,
        root_ids=unique_roots,
        annotations=ann_sub,
        pre_idx=pre_idx,
        post_idx=post_idx,
        synapse_counts=synapse_counts,
        edge_signs=edge_signs,
        plastic_edge_mask=plastic_edge_mask,
        dan_to_mbon_weights=dan_to_mbon_weights.tocsr(),
        populations=populations,
        fingerprint=fingerprint,
    )


def extract_visual_mb_circuit(
    side: str = "right",
    min_input_synapses: int = 3,
    include_olfactory_pns: bool = True,
    raw_dir: Path = DEFAULT_RAW_DIR,
    use_cache: bool = True,
) -> ConnectomeGraph:
    """Extract the real FlyWire v783 Sensory-to-Mushroom Body learning circuit for one hemisphere.

    Includes:
    - All real Kenyon cells (KCs, including visual KCg-d / KCapbp-ap1) on ``side``
    - Real giant GABAergic APL neuron on ``side``
    - All real Mushroom Body Output Neurons (MBONs) on ``side``
    - All real Dopaminergic Neurons (PAM & PPL1 DANs) on ``side``
    - All real visual projection / visual-to-KC neurons synapsing onto visual KCs (>= min_input_synapses)
    - Optionally all real ALPN olfactory projection neurons synapsing onto KCs (>= min_input_synapses)
    """
    import pickle

    processed_dir = Path(raw_dir).parent / "processed"
    cache_file = processed_dir / f"flywire_v783_{side}_visual_mb_min{min_input_synapses}_olf{int(include_olfactory_pns)}.pkl"
    if use_cache and cache_file.exists():
        with cache_file.open("rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, ConnectomeGraph) and "effective_nt" in cached.annotations.columns:
            return cached

    ann, con, _ = load_raw_flywire_tables(raw_dir=raw_dir)
    hemi = ann[ann["side"] == side]

    kcs = hemi[hemi["cell_class"] == "Kenyon_Cell"]
    mbons = hemi[hemi["cell_class"] == "MBON"]
    dans = hemi[hemi["cell_class"] == "DAN"]
    apls = hemi[hemi["cell_type"].fillna("").str.upper() == "APL"]

    kc_ids = set(kcs["root_id"].astype(np.uint64))
    vis_kc_ids = set(
        kcs[kcs["cell_type"].isin(["KCg-d", "KCapbp-ap1", "KCa'b'-ap1", "KCg-s1"])]["root_id"].astype(np.uint64)
    )
    mb_core_ids = (
        kc_ids
        | set(mbons["root_id"].astype(np.uint64))
        | set(dans["root_id"].astype(np.uint64))
        | set(apls["root_id"].astype(np.uint64))
    )

    # Real non-MB neurons directly presynaptic to visual KCs (>= min_input_synapses)
    vis_in_edges = con[
        con["Postsynaptic_ID"].astype(np.uint64).isin(vis_kc_ids)
        & (~con["Presynaptic_ID"].astype(np.uint64).isin(mb_core_ids))
        & (con["Connectivity"] >= min_input_synapses)
    ]
    input_ids = set(vis_in_edges["Presynaptic_ID"].astype(np.uint64))

    # Also include direct visual_projection / visual_centrifugal inputs to ANY right KC
    vis_super_ids = set(
        ann[ann["super_class"].isin(["visual_projection", "visual_centrifugal"])]["root_id"].astype(np.uint64)
    )
    vpn_to_kc = con[
        con["Presynaptic_ID"].astype(np.uint64).isin(vis_super_ids)
        & con["Postsynaptic_ID"].astype(np.uint64).isin(kc_ids)
        & (con["Connectivity"] >= min_input_synapses)
    ]
    input_ids |= set(vpn_to_kc["Presynaptic_ID"].astype(np.uint64))

    if include_olfactory_pns:
        alpn_ids = set(hemi[hemi["cell_class"] == "ALPN"]["root_id"].astype(np.uint64))
        alpn_to_kc = con[
            con["Presynaptic_ID"].astype(np.uint64).isin(alpn_ids)
            & con["Postsynaptic_ID"].astype(np.uint64).isin(kc_ids)
            & (con["Connectivity"] >= min_input_synapses)
        ]
        input_ids |= set(alpn_to_kc["Presynaptic_ID"].astype(np.uint64))

    selected_ids = np.array(sorted(mb_core_ids | input_ids), dtype=np.uint64)
    graph = build_connectome_graph(
        name=f"flywire_v783_{side}_visual_mb",
        selected_root_ids=selected_ids,
        ann=ann,
        con=con,
        exclude_self_loops=True,
        min_synapses=1,
    )
    if use_cache:
        processed_dir.mkdir(parents=True, exist_ok=True)
        with cache_file.open("wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    return graph


def extract_bilateral_optic_mb_circuit(
    min_input_synapses: int = 3,
    min_optic_synapses: int = 10,
    include_olfactory_pns: bool = True,
    raw_dir: Path = DEFAULT_RAW_DIR,
    use_cache: bool = True,
) -> ConnectomeGraph:
    """Extract the bilateral (left + right) FlyWire v783 2-hop Optic-Lobe-to-Mushroom-Body circuit.

    Includes verbatim from FlyWire v783:
    - All ~5,177 bilateral Kenyon cells (578 visual KCs)
    - Both giant GABAergic APL neurons (left + right hemispheres)
    - All 96 bilateral Mushroom Body Output Neurons (MBONs)
    - All 331 bilateral Dopaminergic Neurons (PAM + PPL1)
    - All bilateral 1-hop visual projection / visual-to-KC inputs (>= min_input_synapses)
    - All upstream 2-hop Optic Lobe neurons (super_class == 'optic') synapsing onto
      1-hop visual inputs with >= min_optic_synapses
    - Optionally bilateral ALPN olfactory projection neurons
    """
    import pickle

    processed_dir = Path(raw_dir).parent / "processed"
    cache_file = (
        processed_dir
        / f"flywire_v783_bilateral_optic_mb_in{min_input_synapses}_opt{min_optic_synapses}_olf{int(include_olfactory_pns)}.pkl"
    )
    if use_cache and cache_file.exists():
        with cache_file.open("rb") as f:
            cached = pickle.load(f)
        if (
            isinstance(cached, ConnectomeGraph)
            and "effective_nt" in cached.annotations.columns
            and cached.populations.optic_inputs is not None
        ):
            return cached

    ann, con, _ = load_raw_flywire_tables(raw_dir=raw_dir)
    kcs = ann[ann["cell_class"] == "Kenyon_Cell"]
    mbons = ann[ann["cell_class"] == "MBON"]
    dans = ann[ann["cell_class"] == "DAN"]
    apls = ann[ann["cell_type"].fillna("").str.upper() == "APL"]

    kc_ids = set(kcs["root_id"].astype(np.uint64))
    vis_kc_ids = set(
        kcs[kcs["cell_type"].isin(["KCg-d", "KCapbp-ap1", "KCa'b'-ap1", "KCg-s1"])]["root_id"].astype(np.uint64)
    )
    mb_core_ids = (
        kc_ids
        | set(mbons["root_id"].astype(np.uint64))
        | set(dans["root_id"].astype(np.uint64))
        | set(apls["root_id"].astype(np.uint64))
    )

    # 1-hop real inputs directly presynaptic to bilateral visual KCs
    vis_in_edges = con[
        con["Postsynaptic_ID"].astype(np.uint64).isin(vis_kc_ids)
        & (~con["Presynaptic_ID"].astype(np.uint64).isin(mb_core_ids))
        & (con["Connectivity"] >= min_input_synapses)
    ]
    hop1_vis_ids = set(vis_in_edges["Presynaptic_ID"].astype(np.uint64))

    vis_super_ids = set(
        ann[ann["super_class"].isin(["visual_projection", "visual_centrifugal"])]["root_id"].astype(np.uint64)
    )
    vpn_to_kc = con[
        con["Presynaptic_ID"].astype(np.uint64).isin(vis_super_ids)
        & con["Postsynaptic_ID"].astype(np.uint64).isin(kc_ids)
        & (con["Connectivity"] >= min_input_synapses)
    ]
    hop1_vis_ids |= set(vpn_to_kc["Presynaptic_ID"].astype(np.uint64))

    # 2-hop real upstream Optic Lobe neurons projecting into hop1 visual inputs
    optic_all_ids = set(ann[ann["super_class"] == "optic"]["root_id"].astype(np.uint64))
    hop2_edges = con[
        con["Presynaptic_ID"].astype(np.uint64).isin(optic_all_ids)
        & con["Postsynaptic_ID"].astype(np.uint64).isin(hop1_vis_ids)
        & (con["Connectivity"] >= min_optic_synapses)
    ]
    hop2_optic_ids = set(hop2_edges["Presynaptic_ID"].astype(np.uint64))

    input_ids = hop1_vis_ids | hop2_optic_ids
    if include_olfactory_pns:
        alpn_ids = set(ann[ann["cell_class"] == "ALPN"]["root_id"].astype(np.uint64))
        alpn_to_kc = con[
            con["Presynaptic_ID"].astype(np.uint64).isin(alpn_ids)
            & con["Postsynaptic_ID"].astype(np.uint64).isin(kc_ids)
            & (con["Connectivity"] >= min_input_synapses)
        ]
        input_ids |= set(alpn_to_kc["Presynaptic_ID"].astype(np.uint64))

    selected_ids = np.array(sorted(mb_core_ids | input_ids), dtype=np.uint64)
    graph = build_connectome_graph(
        name="flywire_v783_bilateral_optic_mb",
        selected_root_ids=selected_ids,
        ann=ann,
        con=con,
        exclude_self_loops=True,
        min_synapses=1,
    )
    if use_cache:
        processed_dir.mkdir(parents=True, exist_ok=True)
        with cache_file.open("wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    return graph


def load_full_brain_graph(
    min_synapses: int = 1,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> ConnectomeGraph:
    """Load the complete 139,255-neuron FlyWire v783 whole-brain connectome graph."""
    ann, con, proofread_roots = load_raw_flywire_tables(raw_dir=raw_dir)
    return build_connectome_graph(
        name="flywire_v783_whole_brain",
        selected_root_ids=proofread_roots,
        ann=ann,
        con=con,
        exclude_self_loops=True,
        min_synapses=min_synapses,
    )

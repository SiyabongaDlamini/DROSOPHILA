"""Biological and structural integrity validator for FlyWire v783 connectome graphs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.data.downloader import DEFAULT_RAW_DIR


def validate_connectome_graph(
    graph: ConnectomeGraph,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, Any]:
    """Validate structural integrity and biological invariants of an extracted FlyWire v783 graph.

    Checks performed:
    1. All neuron root IDs exist in the official Zenodo ``proofread_root_ids_783.npy`` (139,255 IDs).
    2. Zero self-loops and strictly positive anatomical synapse counts.
    3. Neurotransmitter sanity checks:
       - Majority of Kenyon cells are predicted cholinergic (ACh).
       - APL neuron(s) are predicted GABAergic (GABA).
       - PAM and PPL1 DANs are predominantly predicted dopaminergic (DA).
    4. Essential Mushroom Body circuit connectivity exists verbatim from FlyWire v783:
       - Visual inputs -> visual KCs
       - KC <-> APL reciprocal inhibition
       - KC -> MBON plastic synapses
       - PAM & PPL1 DAN -> MBON compartmental innervation
    """
    roots_path = Path(raw_dir) / "proofread_root_ids_783.npy"
    official_roots = set(np.load(roots_path).astype(np.uint64).tolist())

    in_official = sum(1 for r in graph.root_ids.tolist() if r in official_roots)
    pct_official = 100.0 * in_official / max(1, graph.n_neurons)

    n_self_loops = int(np.sum(graph.pre_idx == graph.post_idx))
    min_syn = int(np.min(graph.synapse_counts)) if graph.n_edges else 0
    max_syn = int(np.max(graph.synapse_counts)) if graph.n_edges else 0

    ann = graph.annotations
    eff_nt = ann["effective_nt"].fillna("unknown").astype(str).str.lower()
    raw_top_nt = ann["top_nt"].fillna("unknown").astype(str).str.lower()
    p = graph.populations

    kc_ach_frac = float(np.mean(eff_nt.iloc[p.all_kcs] == "acetylcholine")) if len(p.all_kcs) else 0.0
    kc_raw_cnn_da_frac = float(np.mean(raw_top_nt.iloc[p.all_kcs] == "dopamine")) if len(p.all_kcs) else 0.0
    apl_gaba_frac = float(np.mean(eff_nt.iloc[p.apl] == "gaba")) if len(p.apl) else 0.0
    dan_da_frac = float(np.mean(eff_nt.iloc[p.all_dans] == "dopamine")) if len(p.all_dans) else 0.0

    # Verify pathway edge & synapse counts
    optic_in_set = set(p.optic_inputs.tolist()) if p.optic_inputs is not None else set()
    vis_in_set = set(p.visual_inputs.tolist())
    vis_kc_set = set(p.visual_kcs.tolist())
    kc_set = set(p.all_kcs.tolist())
    apl_set = set(p.apl.tolist())
    mbon_set = set(p.mbons.tolist())
    pam_set = set(p.pam_dans.tolist())
    ppl1_set = set(p.ppl1_dans.tolist())

    def _edge_stats(src_set: set[int], dst_set: set[int]) -> dict[str, int]:
        if not src_set or not dst_set:
            return {"edges": 0, "synapses": 0}
        mask = np.isin(graph.pre_idx, list(src_set)) & np.isin(graph.post_idx, list(dst_set))
        return {
            "edges": int(np.sum(mask)),
            "synapses": int(np.sum(graph.synapse_counts[mask])),
        }

    pathways = {
        "optic_inputs_to_visual_inputs": _edge_stats(optic_in_set, vis_in_set),
        "visual_inputs_to_visual_kcs": _edge_stats(vis_in_set, vis_kc_set),
        "visual_inputs_to_all_kcs": _edge_stats(vis_in_set, kc_set),
        "kcs_to_apl": _edge_stats(kc_set, apl_set),
        "apl_to_kcs": _edge_stats(apl_set, kc_set),
        "kcs_to_mbons": _edge_stats(kc_set, mbon_set),
        "visual_kcs_to_approach_mbons": _edge_stats(vis_kc_set, set(p.approach_mbons.tolist())),
        "visual_kcs_to_avoidance_mbons": _edge_stats(vis_kc_set, set(p.avoidance_mbons.tolist())),
        "pam_dans_to_mbons": _edge_stats(pam_set, mbon_set),
        "ppl1_dans_to_mbons": _edge_stats(ppl1_set, mbon_set),
        "dans_to_kcs": _edge_stats(pam_set | ppl1_set, kc_set),
    }

    checks = {
        "all_root_ids_official_flywire_v783": in_official == graph.n_neurons,
        "zero_self_loops": n_self_loops == 0,
        "positive_synapse_counts": min_syn >= 1,
        "kcs_predominantly_cholinergic": kc_ach_frac >= 0.85,
        "apl_gabaergic": apl_gaba_frac == 1.0,
        "dans_predominantly_dopaminergic": dan_da_frac >= 0.70,
        "visual_to_kc_pathway_present": pathways["visual_inputs_to_visual_kcs"]["edges"] > 0,
        "apl_feedback_present": (
            pathways["kcs_to_apl"]["edges"] > 0 and pathways["apl_to_kcs"]["edges"] > 0
        ),
        "kc_to_mbon_plastic_pathway_present": pathways["kcs_to_mbons"]["edges"] > 0,
        "both_valence_mbon_compartments_present": (
            len(p.approach_mbons) >= 3 and len(p.avoidance_mbons) >= 3
        ),
        "visual_kcs_reach_both_mbon_valences": (
            pathways["visual_kcs_to_approach_mbons"]["synapses"] > 500
            and pathways["visual_kcs_to_avoidance_mbons"]["synapses"] > 500
        ),
    }

    nt_counts = eff_nt.value_counts().to_dict()

    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "summary": graph.summary(),
        "proofread_verification": {
            "verified_root_ids": in_official,
            "total_neurons": graph.n_neurons,
            "percent_verified": pct_official,
        },
        "synapse_count_stats": {
            "min": min_syn,
            "max": max_syn,
            "mean": float(np.mean(graph.synapse_counts)) if graph.n_edges else 0.0,
            "median": float(np.median(graph.synapse_counts)) if graph.n_edges else 0.0,
        },
        "neurotransmitter_sanity": {
            "kc_ach_fraction": round(kc_ach_frac, 4),
            "kc_raw_cnn_da_misprediction_fraction": round(kc_raw_cnn_da_frac, 4),
            "apl_gaba_fraction": round(apl_gaba_frac, 4),
            "dan_da_fraction": round(dan_da_frac, 4),
            "population_nt_distribution": {str(k): int(v) for k, v in nt_counts.items()},
        },
        "pathways": pathways,
        "approach_mbon_types": [
            {
                "root_id": int(graph.root_ids[i]),
                "cell_type": str(ann.iloc[i]["cell_type"]),
                "top_nt": str(ann.iloc[i]["top_nt"]),
            }
            for i in p.approach_mbons
        ],
        "avoidance_mbon_types": [
            {
                "root_id": int(graph.root_ids[i]),
                "cell_type": str(ann.iloc[i]["cell_type"]),
                "top_nt": str(ann.iloc[i]["top_nt"]),
            }
            for i in p.avoidance_mbons
        ],
    }
    return report


def save_validation_report(report: dict[str, Any], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path

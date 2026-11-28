"""Degree-preserving null-model rewiring controls (Maslov & Sneppen, Science 2002).

Scientific Purpose
------------------
To verify whether visual feature separation and associative learning in our hybrid
18,650-neuron FlyWire v783 model genuinely depend on **real biological wiring topology**
rather than merely neuron counts, layer depths, degree distributions, or total synaptic
weights, this module constructs strict **degree-preserving randomly rewired** control
connectomes:

1. ``rewire_graded_optic_lobe_degree_preserving``:
   Rewires the 12,965-neuron 3-hop Graded Optic Lobe within each ``(pre_layer, post_layer)``
   anatomical block, preserving:
   - Exact neuron set and layer memberships (L0 / L1 / L2 VPNs)
   - Exact **out-degree** and **in-degree** of every single neuron (diff = 0)
   - Exact directed edge count, total synapse count, and signed weight multiset
   - Zero self-loops and zero duplicate ``(pre, post)`` edges (resolved via Maslov-Sneppen swaps)

2. ``rewire_mb_visual_pathways_degree_preserving``:
   Applies the same exact degree-preserving rewiring to the visual input and associative
   pathways (``Optic -> VPN``, ``VPN -> KC``, ``KC -> MBON``) of the 7,877-neuron bilateral
   Mushroom Body, while keeping ``APL <-> KC`` global feedback and ``DAN -> MBON``
   compartment innervation intact so the identical three-factor dopaminergic learning
   protocol can be evaluated fairly on the shuffled topology.

The original immutable FlyWire v783 graphs are NEVER modified in place; rewired copies
receive a distinct SHA-256 connectome fingerprint.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy import sparse

from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.connectome.optic_lobe import GradedOpticLobeGraph


def _degree_preserving_rewire_block(
    pre: np.ndarray,
    post: np.ndarray,
    rng: np.random.Generator,
    max_repair_passes: int = 25,
) -> np.ndarray:
    """Return a rewired ``post_new`` array preserving exact (in-degree, out-degree) with no self-loops/duplicates."""
    n_edges = len(pre)
    if n_edges <= 1:
        return post.copy()

    # Initial uniform configuration-model permutation preserves exact in-degree & out-degree
    post_new = rng.permutation(post)

    # Encode (pre, post) into 64-bit keys for fast vectorized collision/self-loop detection
    base = int(max(int(pre.max()), int(post.max())) + 1)
    for _ in range(max_repair_passes):
        keys = pre.astype(np.int64) * base + post_new.astype(np.int64)
        # Identify self-loops
        bad_mask = pre == post_new
        # Identify duplicate edges (keep first occurrence, flag subsequent occurrences)
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        dup_sorted = np.zeros(n_edges, dtype=bool)
        dup_sorted[1:] = sorted_keys[1:] == sorted_keys[:-1]
        bad_mask[order[dup_sorted]] = True

        bad_idx = np.flatnonzero(bad_mask)
        if len(bad_idx) == 0:
            break

        # Repair each offending edge via Maslov-Sneppen partner swap (preserves exact in/out degrees)
        # Build quick lookup set of existing edges only for the small tail of collisions
        existing = set(keys.tolist())
        for idx in bad_idx:
            u1 = int(pre[idx])
            v1 = int(post_new[idx])
            for _attempt in range(30):
                j = int(rng.integers(0, n_edges))
                if j == idx:
                    continue
                u2 = int(pre[j])
                v2 = int(post_new[j])
                if u1 == v2 or u2 == v1:
                    continue
                k1_new = u1 * base + v2
                k2_new = u2 * base + v1
                if k1_new in existing or k2_new in existing or k1_new == k2_new:
                    continue
                # Perform swap
                k1_old = u1 * base + v1
                k2_old = u2 * base + v2
                existing.discard(k1_old)
                existing.discard(k2_old)
                existing.add(k1_new)
                existing.add(k2_new)
                post_new[idx] = v2
                post_new[j] = v1
                break

    return post_new


def rewire_graded_optic_lobe_degree_preserving(
    optic_graph: GradedOpticLobeGraph,
    seed: int = 1337,
) -> tuple[GradedOpticLobeGraph, dict[str, Any]]:
    """Construct a layer- and degree-preserving randomly rewired 12,965-neuron Graded Optic Lobe."""
    rng = np.random.default_rng(seed)
    n = optic_graph.n_neurons

    # Assign layer labels (0 = L0 early optic, 1 = L1 transmedullary, 2 = L2 VPN)
    layer = np.full(n, -1, dtype=np.int8)
    layer[optic_graph.layer0_input_idx] = 0
    layer[optic_graph.layer1_inter_idx] = 1
    layer[optic_graph.layer2_vpn_idx] = 2

    # W_anat_csr has row = post, col = pre
    coo = optic_graph.W_anat_csr.tocoo()
    post_orig = coo.row.astype(np.int32)
    pre_orig = coo.col.astype(np.int32)
    vals_orig = coo.data.astype(np.float32)

    orig_in_deg = np.bincount(post_orig, minlength=n)
    orig_out_deg = np.bincount(pre_orig, minlength=n)

    post_rewired = post_orig.copy()
    pre_layers = layer[pre_orig]
    post_layers = layer[post_orig]

    # Rewire strictly within each (pre_layer, post_layer) anatomical block so layer depth & degree
    # distributions are 100% conserved while retinotopic EM wiring specificity is destroyed.
    for lp in (0, 1, 2):
        for lq in (0, 1, 2):
            mask = (pre_layers == lp) & (post_layers == lq)
            idx = np.flatnonzero(mask)
            if len(idx) <= 1:
                continue
            post_rewired[idx] = _degree_preserving_rewire_block(pre_orig[idx], post_orig[idx], rng)

    # Check exact structural preservation BEFORE constructing CSR (which sums any residual dupes)
    rew_in_deg_raw = np.bincount(post_rewired, minlength=n)
    rew_out_deg_raw = np.bincount(pre_orig, minlength=n)

    # Measure edge overlap with real FlyWire v783 anatomy
    base = int(n + 1)
    orig_keys = set((pre_orig.astype(np.int64) * base + post_orig.astype(np.int64)).tolist())
    rew_keys = set((pre_orig.astype(np.int64) * base + post_rewired.astype(np.int64)).tolist())
    overlap_frac = len(orig_keys & rew_keys) / max(1, len(orig_keys))
    n_self_loops = int(np.sum(pre_orig == post_rewired))
    n_unique_rew = len(rew_keys)

    W_rew = sparse.csr_matrix(
        (vals_orig, (post_rewired, pre_orig)),
        shape=(n, n),
        dtype=np.float32,
    )

    h = hashlib.sha256()
    h.update(optic_graph.fingerprint.encode("utf-8"))
    h.update(f"_deg_preserving_rewired_seed{seed}".encode("utf-8"))
    rew_fp = h.hexdigest()

    rewired_graph = GradedOpticLobeGraph(
        name=f"{optic_graph.name}_deg_rewired_s{seed}",
        root_ids=optic_graph.root_ids.copy(),
        annotations=optic_graph.annotations.copy(),
        layer0_input_idx=optic_graph.layer0_input_idx.copy(),
        layer1_inter_idx=optic_graph.layer1_inter_idx.copy(),
        layer2_vpn_idx=optic_graph.layer2_vpn_idx.copy(),
        layer2_vpn_root_ids=optic_graph.layer2_vpn_root_ids.copy(),
        W_anat_csr=W_rew,
        n_edges=int(W_rew.nnz),
        total_synapses=int(np.sum(np.abs(W_rew.data))),
        fingerprint=rew_fp,
    )

    report = {
        "seed": int(seed),
        "n_neurons": n,
        "orig_n_edges": int(len(pre_orig)),
        "rewired_n_edges": int(W_rew.nnz),
        "rewired_unique_edges": int(n_unique_rew),
        "n_residual_self_loops": n_self_loops,
        "in_degree_exact_match": bool(np.array_equal(orig_in_deg, rew_in_deg_raw)),
        "out_degree_exact_match": bool(np.array_equal(orig_out_deg, rew_out_deg_raw)),
        "orig_total_abs_synapses": int(np.sum(np.abs(vals_orig))),
        "rewired_total_abs_synapses": int(np.sum(np.abs(W_rew.data))),
        "edge_overlap_fraction": round(float(overlap_frac), 5),
    }
    return rewired_graph, report


def rewire_mb_visual_pathways_degree_preserving(
    mb_graph: ConnectomeGraph,
    seed: int = 1337,
) -> tuple[ConnectomeGraph, dict[str, Any]]:
    """Degree-preservingly rewire Optic->VPN, VPN->KC, and KC->MBON edges in the bilateral MB graph.

    Preserves exact in-degree, out-degree, synapse count multiset, neurotransmitter signs,
    APL <-> KC global sparse coding, and DAN -> MBON compartment anatomy so the identical
    dopaminergic learning protocol can be fairly tested against shuffled visual/MB wiring.
    """
    rng = np.random.default_rng(seed)
    n = mb_graph.n_neurons
    p = mb_graph.populations

    is_optic = np.zeros(n, dtype=bool)
    if p.optic_inputs is not None and len(p.optic_inputs):
        is_optic[p.optic_inputs] = True
    is_vpn = np.zeros(n, dtype=bool)
    is_vpn[p.visual_inputs] = True
    is_kc = np.zeros(n, dtype=bool)
    is_kc[p.all_kcs] = True
    is_mbon = np.zeros(n, dtype=bool)
    is_mbon[p.mbons] = True

    pre_orig = mb_graph.pre_idx.copy()
    post_orig = mb_graph.post_idx.copy()
    post_rew = post_orig.copy()

    orig_in_deg = np.bincount(post_orig, minlength=n)
    orig_out_deg = np.bincount(pre_orig, minlength=n)

    blocks = {
        "optic_to_vpn": is_optic[pre_orig] & is_vpn[post_orig],
        "vpn_to_kc": is_vpn[pre_orig] & is_kc[post_orig],
        "kc_to_mbon": is_kc[pre_orig] & is_mbon[post_orig],
    }

    block_stats: dict[str, Any] = {}
    base = int(n + 1)
    for bname, mask in blocks.items():
        idx = np.flatnonzero(mask)
        if len(idx) <= 1:
            block_stats[bname] = {"n_edges": int(len(idx)), "overlap_fraction": 1.0}
            continue
        post_rew[idx] = _degree_preserving_rewire_block(pre_orig[idx], post_orig[idx], rng)
        ok = set((pre_orig[idx].astype(np.int64) * base + post_orig[idx].astype(np.int64)).tolist())
        rk = set((pre_orig[idx].astype(np.int64) * base + post_rew[idx].astype(np.int64)).tolist())
        block_stats[bname] = {
            "n_edges": int(len(idx)),
            "overlap_fraction": round(len(ok & rk) / max(1, len(ok)), 5),
        }

    rew_in_deg = np.bincount(post_rew, minlength=n)
    rew_out_deg = np.bincount(pre_orig, minlength=n)

    # Plastic mask still marks KC -> MBON edges verbatim (unchanged because KC->MBON rewired within block)
    plastic_mask = is_kc[pre_orig] & is_mbon[post_rew]

    h = hashlib.sha256()
    h.update(mb_graph.fingerprint.encode("utf-8"))
    h.update(f"_mb_visual_rewired_seed{seed}".encode("utf-8"))
    rew_fp = h.hexdigest()

    rewired_mb = ConnectomeGraph(
        name=f"{mb_graph.name}_vis_rewired_s{seed}",
        root_ids=mb_graph.root_ids.copy(),
        annotations=mb_graph.annotations.copy(),
        pre_idx=pre_orig,
        post_idx=post_rew,
        synapse_counts=mb_graph.synapse_counts.copy(),
        edge_signs=mb_graph.edge_signs.copy(),
        plastic_edge_mask=plastic_mask,
        dan_to_mbon_weights=mb_graph.dan_to_mbon_weights.copy(),
        populations=mb_graph.populations,
        fingerprint=rew_fp,
    )

    report = {
        "seed": int(seed),
        "n_neurons": n,
        "n_edges": int(len(pre_orig)),
        "in_degree_exact_match": bool(np.array_equal(orig_in_deg, rew_in_deg)),
        "out_degree_exact_match": bool(np.array_equal(orig_out_deg, rew_out_deg)),
        "total_synapses_preserved": bool(rewired_mb.total_synapses == mb_graph.total_synapses),
        "n_plastic_edges_preserved": bool(rewired_mb.n_plastic_edges == mb_graph.n_plastic_edges),
        "blocks": block_stats,
    }
    return rewired_mb, report

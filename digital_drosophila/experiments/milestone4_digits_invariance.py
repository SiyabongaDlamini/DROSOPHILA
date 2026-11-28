"""Milestone 4: Real-World Unseen Handwritten Digits (0, 1, 4, 7) & Shift/Rotation Invariance.

Implements a strict causal ablation ladder on the unmodified FlyWire FAFB v783 adult
Drosophila connectome with zero backpropagation, zero learned visual weights, and zero
Clever-Hans ML preprocessing:

1. ``plasticity_only`` (Stage M4.1 — Isolated Plasticity Ablation, ZERO Visual Front-End Changes):
   Tests Eschbach (2020) RPE-gated + Handler (2019) bidirectional Dop1R1 (CS->US LTD) /
   Dop1R2 (US->CS LTP) excitatory action-selection plasticity + end-of-epoch L2 dendritic
   homeostasis on the exact Milestone 3 visual front-end to isolate how much of the 23.4%
   (59/64 digit_1) collapse was caused by one-sided familiarity LTD imbalance vs. visual shift.
2. ``kc_ablation`` (Stage M4.2A Part 1 — Visual KC Ablation & 22,102-Neuron LC/LPLC Validation):
   Validates the expanded 16,417-neuron graded optic lobe incorporating real FlyWire v783
   Lobula Columnar (LC/LPLC/MeTu/LT) pathways (22,102 unique real neurons combined) and
   benchmarks Visual KC separation margins + zero-weight nearest-centroid separability across
   M3 baseline, M4 biological Fix+Adapt+LatInh+DivNorm, and M4 + LC/LPLC vs. raw 8x8 pixels.
3. ``silhouettes_real`` & ``silhouettes_shuffled`` (Stage M4.2A — Strongly Warped Silhouettes, N=64):
   Benchmarks +, O, /, = at ±2 px translation and ±15 deg rotation (N=64) across Naive Before,
   Real FlyWire Trained, Strict No-DA Control, and Degree-Preserving Shuffled Connectome.
4. ``uci_digits_real``, ``uci_no_da`` & ``uci_shuffled`` (Stage M4.2B–M4.3 — Unseen UCI Digits, N=64):
   Trains on 18 real human writers/class and evaluates on N=64 completely unseen writers across
   Naive Before, Real FlyWire Trained, SHA-256 Fresh-Seed Checkpoint Reload (seed=777), Strict
   No-DA Control, and identical-pipeline Maslov-Sneppen Degree-Preserving Shuffled Connectome.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.connectome.compartments import MBCompartment, discover_mb_compartments
from digital_drosophila.connectome.loader import ConnectomeGraph, extract_bilateral_optic_mb_circuit
from digital_drosophila.connectome.optic_lobe import (
    extract_graded_optic_lobe_circuit,
    validate_graded_optic_lobe,
)
from digital_drosophila.connectome.rewire import (
    rewire_graded_optic_lobe_degree_preserving,
    rewire_mb_visual_pathways_degree_preserving,
)
from digital_drosophila.experiments.milestone35_rigor_controls import (
    _binom_p_greater,
    _cos,
    _fisher_p_greater,
    _load_uci_digits,
    _make_canonical_silhouettes,
    _transform_image,
    _wilson_ci,
)
from digital_drosophila.learning.multiclass_trainer import (
    evaluate_multiclass_dataset,
    train_multiclass_dataset_error_gated_bidirectional,
)
from digital_drosophila.memory.persistence import load_biological_state, save_biological_state
from digital_drosophila.output_decoding.multiclass_decoder import MultiCompartmentMBONDecoder
from digital_drosophila.reinforcement.compartmental_dopamine import (
    CompartmentalReinforcementController,
)
from digital_drosophila.sensory_encoding.graded_visual_encoder import GradedOpticVisualEncoder
from digital_drosophila.simulation.graded_optic_engine import GradedOpticParameters
from digital_drosophila.simulation.sparse_engine import SparseLIFEngine

LOGS_DIR = Path(__file__).resolve().parent / "logs"


def _m4_optic_params() -> GradedOpticParameters:
    """Strictly biological zero-parameter peripheral visual processing:
    saccadic centroid fixation (Heisenberg & Wolf 1984) + photoreceptor light adaptation
    (Laughlin 1981) + optic-glomerulus lateral inhibition (Klapoetke 2022) + calyx divisive
    normalization (Olsen, Bhandawat & Wilson, Neuron 2010).
    """
    return GradedOpticParameters(
        vpn_max_rate_hz=260.0,
        vpn_active_quantile=0.15,
        enable_saccadic_fixation=True,
        enable_light_adaptation=True,
        enable_lateral_inhibition=True,
        enable_calyx_divisive_norm=True,
        target_calyx_drive=780_000.0,
    )


def _discover_and_bind_visual_compartments(
    mb_graph: ConnectomeGraph,
    encoder: GradedOpticVisualEncoder,
    lif_params: LIFNeuronParameters,
    train_by_class: dict[str, list[np.ndarray]],
    n_probe_per_class: int = 4,
    innate_recruitment: bool = True,
) -> tuple[dict[str, MBCompartment], dict[str, float]]:
    """Discover top 4 active Visual-KC-driven real FlyWire MB compartments and optionally bind
    each class to its naturally most responsive compartment using TRAINING exemplars only
    (zero test data; applied identically to Naive, Trained, No-DA Control, and Shuffled Connectome).
    """
    probe = SparseLIFEngine(
        mb_graph,
        lif_params=lif_params,
        plasticity_params=DopaminePlasticityParameters(enabled=False),
        seed=42,
    )
    cls_names = list(train_by_class.keys())
    cls_rates = {k: np.zeros(mb_graph.n_neurons, dtype=np.float64) for k in cls_names}
    for k in cls_names:
        imgs = train_by_class[k][:n_probe_per_class]
        for idx, img in enumerate(imgs):
            probe.reset_fast_dynamics()
            cls_rates[k] += (
                probe.run(
                    160.0,
                    poisson_rates_hz=encoder.encode(img, label=f"p_{k}_{idx}").poisson_rate_map,
                    enable_plasticity=False,
                ).firing_rates_hz
                / max(1, len(imgs))
            )
    mean_r = sum(cls_rates.values()) / max(1, len(cls_names))

    comps: list[MBCompartment] = []
    for min_vis, min_rate, min_pur in [
        (600, 4.0, 0.40),
        (400, 2.0, 0.35),
        (200, 0.5, 0.25),
        (200, 0.0, 0.25),
    ]:
        comps = discover_mb_compartments(
            mb_graph,
            max_compartments=4,
            min_visual_kc_synapses=min_vis,
            min_dan_mbon_synapses=60,
            active_rates_hz=mean_r,
            min_mbon_rate_hz=min_rate,
            min_mbon_purity=min_pur,
        )
        if len(comps) == 4:
            break
    if len(comps) < 4:
        comps = discover_mb_compartments(
            mb_graph,
            max_compartments=4,
            min_visual_kc_synapses=200,
            min_dan_mbon_synapses=40,
            min_mbon_purity=0.25,
        )
    if len(comps) < 4:
        raise RuntimeError(f"Could not discover 4 disjoint visual MB compartments (got {len(comps)}).")

    if innate_recruitment:
        r_mat = np.array(
            [[float(np.mean(cls_rates[k][c.mbon_indices])) for c in comps] for k in cls_names],
            dtype=np.float64,
        )
        r_norm = r_mat / (r_mat.mean(axis=0, keepdims=True) + 1e-6)
        best_perm = max(
            itertools.permutations(range(len(comps))),
            key=lambda p: sum(r_norm[i, p[i]] for i in range(len(comps))),
        )
        c2c = {cls_names[i]: comps[best_perm[i]] for i in range(len(comps))}
    else:
        c2c = dict(zip(cls_names, comps))

    base_rates = {
        k: max(
            0.5,
            float(
                np.mean(
                    [float(np.mean(cls_rates[ck][c2c[k].mbon_indices])) for ck in cls_names]
                )
            ),
        )
        for k in cls_names
    }
    return c2c, base_rates


def run_section_plasticity_only() -> dict[str, Any]:
    """Stage M4.1: Isolated bidirectional Dop1R1/Dop1R2 + L2 homeostasis on UCI digits (ZERO visual changes)."""
    print("=== M4.1 Stage 1: Isolated Bidirectional Dop1R1/Dop1R2 Plasticity (ZERO Visual Front-End Changes) ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_m3 = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    # Exact Milestone 3.5 visual front-end (all Milestone 4 visual flags OFF)
    enc_m3 = GradedOpticVisualEncoder(mb, opt_m3, params=GradedOpticParameters())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.8)

    tr_digits, te_digits = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=16, n_test_per_class=16)
    c2c, base = _discover_and_bind_visual_compartments(
        mb, enc_m3, lif, tr_digits, n_probe_per_class=4, innate_recruitment=True
    )
    reinf = CompartmentalReinforcementController(c2c, rate_hz=72.0, balance_by_purity=True)
    pl = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.13,
        eta_ltp_backward=0.082,
        homeostasis_rate=0.0,
        dopamine_threshold=2.40,
        efficacy_max=2.8,
    )
    eng = SparseLIFEngine(mb, lif_params=lif, plasticity_params=pl, seed=42)
    dec = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec.set_baseline_from_rates(base)

    ev_naive = evaluate_multiclass_dataset(eng, enc_m3, dec, te_digits, duration_ms=180.0, n_fixations=2)
    hist = train_multiclass_dataset_error_gated_bidirectional(
        eng,
        enc_m3,
        dec,
        reinf,
        tr_digits,
        n_epochs=5,
        probe_ms=130.0,
        pre_da_ms=75.0,
        stimulus_ms=115.0,
        reinforcement_ms=90.0,
        margin_target=0.25,
        deliver_dopamine=True,
        lr_decay=0.35,
        epoch_homeostasis_rate=0.35,
    )
    ev = evaluate_multiclass_dataset(eng, enc_m3, dec, te_digits, duration_ms=200.0, n_fixations=2)
    eff = eng.state.synaptic_efficacy[mb.plastic_edge_mask]
    p_val = _binom_p_greater(ev["total_correct"], 64, 0.25)
    print(
        f"  M4.1 Plasticity-Only Unseen UCI Digits (N=64): Naive={ev_naive['accuracy']*100:.1f}% -> "
        f"Trained={ev['accuracy']*100:.1f}% ({ev['total_correct']}/64, p={p_val:.3e}) "
        f"| per_class={ev['per_class_accuracy']} | depressed={int(np.sum(eff<0.95))}, potentiated={int(np.sum(eff>1.05))}"
    )
    return {
        "m4_1_plasticity_only_uci_digits": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "compartments": {k: c.compartment_id for k, c in c2c.items()},
            "training_history": hist,
            "naive_before": {**ev_naive, "wilson_95_ci": _wilson_ci(ev_naive["total_correct"], 64)},
            "unseen_eval": {**ev, "wilson_95_ci": _wilson_ci(ev["total_correct"], 64), "p_vs_chance": p_val},
            "n_depressed_synapses": int(np.sum(eff < 0.95)),
            "n_potentiated_synapses": int(np.sum(eff > 1.05)),
        }
    }


def run_section_kc_ablation() -> dict[str, Any]:
    """Stage M4.2A Part 1: Visual KC separation ablation + 22,102-neuron LC/LPLC circuit validation."""
    print("=== M4.2A Part 1: Visual KC Ablation & 22,102-Neuron Real FlyWire LC/LPLC Validation ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    opt_lc = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=True)
    val_lc = validate_graded_optic_lobe(opt_lc, mb)
    comb_lc_unique = len(set(mb.root_ids.tolist()) | set(opt_lc.root_ids.tolist()))
    ct_l1 = opt_lc.annotations.iloc[opt_lc.layer1_inter_idx]["cell_type"].fillna("")
    n_lc_l1 = int(ct_l1.str.match(r"^(LC|LPLC|LoVP|MeTu|TuBu|LT)").sum())

    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_digits, te_digits = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=16, n_test_per_class=16)
    cls_d = list(tr_digits.keys())
    sil = _make_canonical_silhouettes(size=16)
    rng = np.random.default_rng(707)
    te_sil_strong = {
        k: [_transform_image(img, rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-15.0, 15.0)) for _ in range(8)]
        for k, img in sil.items()
    }

    # Raw 8x8 pixel nearest-centroid reference on the exact same UCI split (documents intrinsic digit_1 overlap)
    xtr_px = np.array([img.ravel() for k in cls_d for img in tr_digits[k]])
    ytr_px = np.array([ci for ci, k in enumerate(cls_d) for _ in tr_digits[k]])
    xte_px = np.array([img.ravel() for k in cls_d for img in te_digits[k]])
    yte_px = np.array([ci for ci, k in enumerate(cls_d) for _ in te_digits[k]])
    c_px = np.array([xtr_px[ytr_px == c].mean(axis=0) for c in range(4)])
    p_px = np.argmax(
        (xte_px @ c_px.T) / (np.linalg.norm(xte_px, axis=1, keepdims=True) * np.linalg.norm(c_px, axis=1) + 1e-9),
        axis=1,
    )
    raw_pixel_nc = {
        "accuracy": round(float(np.mean(p_px == yte_px)), 4),
        "per_class_accuracy": {cls_d[c]: round(float(np.mean(p_px[yte_px == c] == c)), 4) for c in range(4)},
    }
    print(f"  Raw 8x8 pixel NC reference (N=64 unseen UCI): {raw_pixel_nc['accuracy']*100:.1f}% | per_class={raw_pixel_nc['per_class_accuracy']}")

    eng_p = SparseLIFEngine(mb, lif_params=lif, plasticity_params=DopaminePlasticityParameters(enabled=False), seed=42)
    vkcs = mb.populations.visual_kcs
    kc_ablation: dict[str, Any] = {}
    for label, og, op in [
        ("m3_baseline", opt_base, GradedOpticParameters()),
        ("m4_fix_adapt_lat_inh", opt_base, _m4_optic_params()),
        (
            "m4_lclplc_22102",
            opt_lc,
            GradedOpticParameters(
                vpn_max_rate_hz=260.0,
                vpn_active_quantile=0.45,
                enable_saccadic_fixation=True,
                enable_light_adaptation=True,
                enable_lateral_inhibition=True,
                enable_calyx_divisive_norm=True,
                target_calyx_drive=780_000.0,
            ),
        ),
    ]:
        enc_x = GradedOpticVisualEncoder(mb, og, params=op)
        x_tr_kc, x_te_kc, act_d = [], [], []
        d_vecs: dict[str, list[np.ndarray]] = {k: [] for k in cls_d}
        for k in cls_d:
            for idx_i, img in enumerate(tr_digits[k]):
                eng_p.reset_fast_dynamics()
                v = eng_p.run(
                    150.0, poisson_rates_hz=enc_x.encode(img, label=f"{k}_tr{idx_i}").poisson_rate_map, enable_plasticity=False
                ).spike_counts[vkcs].astype(float)
                x_tr_kc.append(v)
                if idx_i < 6:
                    act_d.append(int(np.sum(v > 0)))
                    d_vecs[k].append(v)
            for idx_i, img in enumerate(te_digits[k]):
                eng_p.reset_fast_dynamics()
                v = eng_p.run(
                    150.0, poisson_rates_hz=enc_x.encode(img, label=f"{k}_te{idx_i}").poisson_rate_map, enable_plasticity=False
                ).spike_counts[vkcs].astype(float)
                x_te_kc.append(v)
        x_tr_kc_a = np.asarray(x_tr_kc)
        x_te_kc_a = np.asarray(x_te_kc)
        cents = np.array([x_tr_kc_a[ytr_px == c].mean(axis=0) for c in range(4)])
        nc_pred = np.argmax(
            (x_te_kc_a @ cents.T) / (np.linalg.norm(x_te_kc_a, axis=1, keepdims=True) * np.linalg.norm(cents, axis=1) + 1e-9),
            axis=1,
        )
        w_d = float(np.mean([_cos(d_vecs[k][i], d_vecs[k][j]) for k in cls_d for i in range(6) for j in range(i + 1, 6)]))
        b_d = float(np.mean([_cos(d_vecs[cls_d[a]][i], d_vecs[cls_d[b]][j]) for a in range(4) for b in range(a + 1, 4) for i in range(6) for j in range(6)]))

        proto_v = {}
        for k, img in sil.items():
            eng_p.reset_fast_dynamics()
            proto_v[k] = eng_p.run(
                150.0, poisson_rates_hz=enc_x.encode(img, label=k).poisson_rate_map, enable_plasticity=False
            ).spike_counts[vkcs].astype(float)
        same_s, diff_s = [], []
        for k, wimgs in te_sil_strong.items():
            for wi in wimgs[:6]:
                eng_p.reset_fast_dynamics()
                wv = eng_p.run(
                    150.0, poisson_rates_hz=enc_x.encode(wi, label=k).poisson_rate_map, enable_plasticity=False
                ).spike_counts[vkcs].astype(float)
                same_s.append(_cos(wv, proto_v[k]))
                for k2 in sil:
                    if k2 != k:
                        diff_s.append(_cos(wv, proto_v[k2]))
        kc_ablation[label] = {
            "uci_active_visual_kcs": round(float(np.mean(act_d)), 2),
            "uci_within_cosine": round(w_d, 4),
            "uci_between_cosine": round(b_d, 4),
            "uci_margin": round(w_d - b_d, 4),
            "uci_kc_nearest_centroid_acc": round(float(np.mean(nc_pred == yte_px)), 4),
            "warped_sil_same_cosine": round(float(np.mean(same_s)), 4),
            "warped_sil_diff_cosine": round(float(np.mean(diff_s)), 4),
            "warped_sil_margin": round(float(np.mean(same_s) - np.mean(diff_s)), 4),
        }
        print(
            f"  KC Ablation [{label:20s}]: UCI margin={kc_ablation[label]['uci_margin']:+.4f} "
            f"(NC={kc_ablation[label]['uci_kc_nearest_centroid_acc']*100:.1f}%) | "
            f"WarpedSil margin={kc_ablation[label]['warped_sil_margin']:+.4f}"
        )

    return {
        "m4_2_kc_ablation": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "raw_8x8_pixel_nc_reference": raw_pixel_nc,
            "lclplc_optic_summary": {
                **opt_lc.summary(),
                "combined_unique_neurons": comb_lc_unique,
                "n_layer1_lc_lplc_metu_lt": n_lc_l1,
                "validation_passed": val_lc["passed"],
            },
            "visual_kc_ablation": kc_ablation,
        }
    }


def _build_silhouette_datasets() -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
    sil = _make_canonical_silhouettes(size=16)
    tr_sil = {
        k: [_transform_image(img, 0.0, 0.0, ang) for ang in (-10.0, -5.0, 0.0, 5.0, 10.0)]
        for k, img in sil.items()
    }
    rng = np.random.default_rng(707)
    te_sil_strong = {
        k: [_transform_image(img, rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-15.0, 15.0)) for _ in range(16)]
        for k, img in sil.items()
    }
    return tr_sil, te_sil_strong


def run_section_silhouettes_real() -> dict[str, Any]:
    """Stage M4.2A Part 2: Strongly Warped Silhouettes (+-2px, +-15deg; N=64) — Real FlyWire vs Naive vs No-DA."""
    print("=== M4.2A Part 2: Strongly Warped Silhouettes (+-2px, +-15deg; N=64) — Real FlyWire & No-DA Control ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    enc = GradedOpticVisualEncoder(mb, opt_base, params=_m4_optic_params())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_sil, te_sil_strong = _build_silhouette_datasets()

    # Discover top 4 active visual-KC-driven real FlyWire compartments (MBON27/09/32/05)
    c2c, base_s = _discover_and_bind_visual_compartments(
        mb, enc, lif, tr_sil, n_probe_per_class=5, innate_recruitment=True
    )
    reinf = CompartmentalReinforcementController(c2c, rate_hz=72.0, balance_by_purity=True)
    pl = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.16,
        eta_ltp_backward=0.065,
        homeostasis_rate=0.0,
        dopamine_threshold=2.40,
        efficacy_max=2.5,
    )

    eng_tr = SparseLIFEngine(mb, lif_params=lif, plasticity_params=pl, seed=42)
    eng_ctrl = SparseLIFEngine(mb, lif_params=lif, plasticity_params=pl, seed=42)
    dec_tr = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec_ctrl = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec_tr.set_baseline_from_rates(base_s)
    dec_ctrl.set_baseline_from_rates(base_s)

    ev_naive = evaluate_multiclass_dataset(eng_tr, enc, dec_tr, te_sil_strong, duration_ms=200.0, n_fixations=2)
    hist_tr = train_multiclass_dataset_error_gated_bidirectional(
        eng_tr,
        enc,
        dec_tr,
        reinf,
        tr_sil,
        n_epochs=6,
        probe_ms=150.0,
        pre_da_ms=80.0,
        stimulus_ms=140.0,
        reinforcement_ms=100.0,
        margin_target=0.25,
        deliver_dopamine=True,
    )
    train_multiclass_dataset_error_gated_bidirectional(
        eng_ctrl,
        enc,
        dec_ctrl,
        reinf,
        tr_sil,
        n_epochs=6,
        probe_ms=150.0,
        pre_da_ms=80.0,
        stimulus_ms=140.0,
        reinforcement_ms=100.0,
        margin_target=0.25,
        deliver_dopamine=False,
    )
    ev_tr = evaluate_multiclass_dataset(eng_tr, enc, dec_tr, te_sil_strong, duration_ms=200.0, n_fixations=2)
    ev_ctrl = evaluate_multiclass_dataset(eng_ctrl, enc, dec_ctrl, te_sil_strong, duration_ms=200.0, n_fixations=2)
    eff = eng_tr.state.synaptic_efficacy[mb.plastic_edge_mask]

    p_ch = _binom_p_greater(ev_tr["total_correct"], 64, 0.25)
    p_ctrl = _fisher_p_greater(ev_tr["total_correct"], 64, ev_ctrl["total_correct"], 64)
    print(
        f"  Warped Silhouettes (+-2px, +-15deg; N=64): Naive={ev_naive['accuracy']*100:.1f}% -> "
        f"Trained={ev_tr['accuracy']*100:.1f}% ({ev_tr['total_correct']}/64, p={p_ch:.2e}) | "
        f"No-DA Ctrl={ev_ctrl['accuracy']*100:.1f}% (Fisher p={p_ctrl:.2e}) | per_class={ev_tr['per_class_accuracy']}"
    )
    return {
        "m4_2_silhouettes_real": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "compartments": {k: c.compartment_id for k, c in c2c.items()},
            "training_history": hist_tr,
            "n_depressed_synapses": int(np.sum(eff < 0.95)),
            "n_potentiated_synapses": int(np.sum(eff > 1.05)),
            "naive_before": {**ev_naive, "wilson_95_ci": _wilson_ci(ev_naive["total_correct"], 64)},
            "trained_real_flywire": {
                **ev_tr,
                "wilson_95_ci": _wilson_ci(ev_tr["total_correct"], 64),
                "p_vs_chance": p_ch,
                "p_vs_no_da_control": p_ctrl,
            },
            "strict_no_da_control": {
                **ev_ctrl,
                "wilson_95_ci": _wilson_ci(ev_ctrl["total_correct"], 64),
                "p_vs_chance": _binom_p_greater(ev_ctrl["total_correct"], 64, 0.25),
            },
        }
    }


def run_section_silhouettes_shuffled() -> dict[str, Any]:
    """Stage M4.2A Part 3: Degree-Preserving Shuffled-Connectome Control on Warped Silhouettes (N=64)."""
    print("=== M4.2A Part 3: Shuffled-Connectome Control on Warped Silhouettes (+-2px, +-15deg; N=64) ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    opt_rew, _ = rewire_graded_optic_lobe_degree_preserving(opt_base, seed=1337)
    mb_rew, _ = rewire_mb_visual_pathways_degree_preserving(mb, seed=1337)
    enc_shuf = GradedOpticVisualEncoder(mb_rew, opt_rew, params=_m4_optic_params())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_sil, te_sil_strong = _build_silhouette_datasets()

    c2c_shuf, base_shuf = _discover_and_bind_visual_compartments(
        mb_rew, enc_shuf, lif, tr_sil, n_probe_per_class=5, innate_recruitment=True
    )
    reinf_shuf = CompartmentalReinforcementController(c2c_shuf, rate_hz=72.0, balance_by_purity=True)
    pl = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.16,
        eta_ltp_backward=0.065,
        homeostasis_rate=0.0,
        dopamine_threshold=2.40,
        efficacy_max=2.5,
    )
    eng_shuf = SparseLIFEngine(mb_rew, lif_params=lif, plasticity_params=pl, seed=42)
    dec_shuf = MultiCompartmentMBONDecoder(c2c_shuf, mode="approach")
    dec_shuf.set_baseline_from_rates(base_shuf)
    train_multiclass_dataset_error_gated_bidirectional(
        eng_shuf,
        enc_shuf,
        dec_shuf,
        reinf_shuf,
        tr_sil,
        n_epochs=6,
        probe_ms=150.0,
        pre_da_ms=80.0,
        stimulus_ms=140.0,
        reinforcement_ms=100.0,
        margin_target=0.25,
        deliver_dopamine=True,
    )
    ev_shuf = evaluate_multiclass_dataset(eng_shuf, enc_shuf, dec_shuf, te_sil_strong, duration_ms=200.0, n_fixations=2)
    p_ch = _binom_p_greater(ev_shuf["total_correct"], 64, 0.25)
    print(
        f"  Shuffled Warped Silhouettes (+-2px, +-15deg; N=64): {ev_shuf['accuracy']*100:.1f}% "
        f"({ev_shuf['total_correct']}/64, p_chance={p_ch:.2e}) | per_class={ev_shuf['per_class_accuracy']}"
    )
    return {
        "m4_2_silhouettes_shuffled": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "compartments": {k: c.compartment_id for k, c in c2c_shuf.items()},
            "shuffled_connectome_control": {
                **ev_shuf,
                "wilson_95_ci": _wilson_ci(ev_shuf["total_correct"], 64),
                "p_vs_chance": p_ch,
            },
        }
    }


def run_section_uci_digits_real() -> dict[str, Any]:
    """Stage M4.2B: Authentic Unseen UCI Handwritten Digits (0, 1, 4, 7; N=64) + SHA-256 Reload."""
    print("=== M4.2B Authentic Unseen UCI Human Handwritten Digits (0, 1, 4, 7; N=64 Held-Out Writers) ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    enc = GradedOpticVisualEncoder(mb, opt_base, params=_m4_optic_params())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_digits, te_digits = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=18, n_test_per_class=16)

    c2c, base_d = _discover_and_bind_visual_compartments(
        mb, enc, lif, tr_digits, n_probe_per_class=4, innate_recruitment=True
    )
    reinf = CompartmentalReinforcementController(c2c, rate_hz=72.0, balance_by_purity=True)
    pl = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.13,
        eta_ltp_backward=0.082,
        homeostasis_rate=0.0,
        dopamine_threshold=2.40,
        efficacy_max=2.8,
    )

    eng_tr = SparseLIFEngine(mb, lif_params=lif, plasticity_params=pl, seed=42)
    dec_tr = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec_tr.set_baseline_from_rates(base_d)

    hist_tr = train_multiclass_dataset_error_gated_bidirectional(
        eng_tr,
        enc,
        dec_tr,
        reinf,
        tr_digits,
        n_epochs=6,
        probe_ms=130.0,
        pre_da_ms=75.0,
        stimulus_ms=115.0,
        reinforcement_ms=90.0,
        margin_target=0.25,
        deliver_dopamine=True,
        lr_decay=0.35,
        epoch_homeostasis_rate=0.35,
    )
    ev_tr = evaluate_multiclass_dataset(eng_tr, enc, dec_tr, te_digits, duration_ms=220.0, n_fixations=2)

    # Persist SHA-256 biological checkpoint (verified separately in uci_naive_and_reload on fresh RNG seed 777)
    ckpt = "flywire_v783_m4_uci_digits_trained"
    save_biological_state(
        eng_tr.state, checkpoint_name=ckpt, metadata={"experiment": "Milestone 4 UCI Digits 0,1,4,7"}
    )

    eff = eng_tr.state.synaptic_efficacy[mb.plastic_edge_mask]
    p_ch = _binom_p_greater(ev_tr["total_correct"], 64, 0.25)
    print(
        f"  UCI Unseen Digits (0,1,4,7; N=64): Trained={ev_tr['accuracy']*100:.1f}% "
        f"({ev_tr['total_correct']}/64, p={p_ch:.2e}) | per_class={ev_tr['per_class_accuracy']}"
    )
    print(f"    depressed={int(np.sum(eff<0.95))}, potentiated={int(np.sum(eff>1.05))} | cm={ev_tr['confusion_matrix']}")
    return {
        "m4_3_uci_digits_real_flywire": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "digits": [0, 1, 4, 7],
            "n_train_per_class": 18,
            "n_test_unseen_total": 64,
            "compartments": {k: c.compartment_id for k, c in c2c.items()},
            "training_history": hist_tr,
            "n_depressed_synapses": int(np.sum(eff < 0.95)),
            "n_potentiated_synapses": int(np.sum(eff > 1.05)),
            "trained_real_flywire": {
                **ev_tr,
                "wilson_95_ci": _wilson_ci(ev_tr["total_correct"], 64),
                "p_vs_chance": p_ch,
            },
        }
    }


def run_section_uci_naive_and_reload() -> dict[str, Any]:
    """Stage M4.2B Verification: Naive untrained baseline & SHA-256 fresh-seed (777) reload on unseen UCI digits."""
    print("=== M4.2B Verification: Naive Baseline & SHA-256 Fresh-Seed (777) Reload on Unseen UCI Digits (N=64) ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    enc = GradedOpticVisualEncoder(mb, opt_base, params=_m4_optic_params())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_digits, te_digits = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=18, n_test_per_class=16)

    c2c, base_d = _discover_and_bind_visual_compartments(
        mb, enc, lif, tr_digits, n_probe_per_class=4, innate_recruitment=True
    )
    pl = DopaminePlasticityParameters(enabled=False)
    dec = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec.set_baseline_from_rates(base_d)

    eng_naive = SparseLIFEngine(mb, lif_params=lif, plasticity_params=pl, seed=42)
    ev_naive = evaluate_multiclass_dataset(eng_naive, enc, dec, te_digits, duration_ms=220.0, n_fixations=2)

    ckpt = "flywire_v783_m4_uci_digits_trained"
    rel_state, _ = load_biological_state(ckpt, expected_connectome_fingerprint=mb.fingerprint)
    eng_rel = SparseLIFEngine(mb, lif_params=lif, plasticity_params=pl, state=rel_state, seed=777)
    ev_rel = evaluate_multiclass_dataset(eng_rel, enc, dec, te_digits, duration_ms=220.0, n_fixations=2)
    p_rel = _binom_p_greater(ev_rel["total_correct"], 64, 0.25)
    print(
        f"  UCI Verification (N=64): Naive={ev_naive['accuracy']*100:.1f}% ({ev_naive['total_correct']}/64) | "
        f"Reloaded(seed=777)={ev_rel['accuracy']*100:.1f}% ({ev_rel['total_correct']}/64, p={p_rel:.2e})"
    )
    return {
        "m4_3_uci_naive_and_reload": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "naive_before": {**ev_naive, "wilson_95_ci": _wilson_ci(ev_naive["total_correct"], 64)},
            "reloaded_fresh_seed777": {
                **ev_rel,
                "wilson_95_ci": _wilson_ci(ev_rel["total_correct"], 64),
                "p_vs_chance": p_rel,
            },
        }
    }


def run_section_uci_no_da() -> dict[str, Any]:
    """Stage M4.2B Control: Strict No-Dopamine Control on Unseen UCI Digits (N=64)."""
    print("=== M4.2B Control: Strict No-DA Negative Control on Unseen UCI Digits (0, 1, 4, 7; N=64) ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    enc = GradedOpticVisualEncoder(mb, opt_base, params=_m4_optic_params())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_digits, te_digits = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=18, n_test_per_class=16)

    c2c, base_d = _discover_and_bind_visual_compartments(
        mb, enc, lif, tr_digits, n_probe_per_class=4, innate_recruitment=True
    )
    reinf = CompartmentalReinforcementController(c2c, rate_hz=72.0, balance_by_purity=True)
    pl = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.13,
        eta_ltp_backward=0.082,
        homeostasis_rate=0.0,
        dopamine_threshold=2.40,
        efficacy_max=2.8,
    )
    eng_ctrl = SparseLIFEngine(mb, lif_params=lif, plasticity_params=pl, seed=42)
    dec_ctrl = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec_ctrl.set_baseline_from_rates(base_d)

    train_multiclass_dataset_error_gated_bidirectional(
        eng_ctrl,
        enc,
        dec_ctrl,
        reinf,
        tr_digits,
        n_epochs=6,
        probe_ms=130.0,
        pre_da_ms=75.0,
        stimulus_ms=115.0,
        reinforcement_ms=90.0,
        margin_target=0.25,
        deliver_dopamine=False,
        lr_decay=0.35,
        epoch_homeostasis_rate=0.35,
    )
    ev_ctrl = evaluate_multiclass_dataset(eng_ctrl, enc, dec_ctrl, te_digits, duration_ms=220.0, n_fixations=2)
    p_ch = _binom_p_greater(ev_ctrl["total_correct"], 64, 0.25)
    print(
        f"  Strict No-DA Control Unseen UCI Digits (N=64): {ev_ctrl['accuracy']*100:.1f}% "
        f"({ev_ctrl['total_correct']}/64, p_chance={p_ch:.3f}) | per_class={ev_ctrl['per_class_accuracy']}"
    )
    return {
        "m4_3_uci_no_da_control": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "strict_no_da_control": {
                **ev_ctrl,
                "wilson_95_ci": _wilson_ci(ev_ctrl["total_correct"], 64),
                "p_vs_chance": p_ch,
            },
        }
    }


def run_section_uci_shuffled_train() -> dict[str, Any]:
    """Stage M4.3 Part 1: Train Anti-Clever-Hans Shuffled-Connectome Control on UCI Digits & save checkpoint."""
    print("=== M4.3 Part 1: Shuffled-Connectome Control Training on UCI Digits (0, 1, 4, 7; 6 Epochs) ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    opt_rew, rep_opt = rewire_graded_optic_lobe_degree_preserving(opt_base, seed=1337)
    mb_rew, rep_mb = rewire_mb_visual_pathways_degree_preserving(mb, seed=1337)

    enc_shuf = GradedOpticVisualEncoder(mb_rew, opt_rew, params=_m4_optic_params())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_digits, _ = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=18, n_test_per_class=16)

    c2c, base_d = _discover_and_bind_visual_compartments(
        mb_rew, enc_shuf, lif, tr_digits, n_probe_per_class=4, innate_recruitment=True
    )
    reinf = CompartmentalReinforcementController(c2c, rate_hz=72.0, balance_by_purity=True)
    pl = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.13,
        eta_ltp_backward=0.082,
        homeostasis_rate=0.0,
        dopamine_threshold=2.40,
        efficacy_max=2.8,
    )
    eng = SparseLIFEngine(mb_rew, lif_params=lif, plasticity_params=pl, seed=42)
    dec = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec.set_baseline_from_rates(base_d)

    hist = train_multiclass_dataset_error_gated_bidirectional(
        eng,
        enc_shuf,
        dec,
        reinf,
        tr_digits,
        n_epochs=6,
        probe_ms=130.0,
        pre_da_ms=75.0,
        stimulus_ms=115.0,
        reinforcement_ms=90.0,
        margin_target=0.25,
        deliver_dopamine=True,
        lr_decay=0.35,
        epoch_homeostasis_rate=0.35,
    )
    save_biological_state(
        eng.state,
        checkpoint_name="flywire_v783_m4_uci_shuffled_control",
        metadata={"experiment": "Milestone 4 UCI Shuffled Control"},
    )
    return {
        "m4_4_uci_shuffled_train": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "optic_rewiring_verification": rep_opt,
            "mb_rewiring_verification": rep_mb,
            "compartments": {k: c.compartment_id for k, c in c2c.items()},
            "training_history": hist,
        }
    }


def run_section_uci_shuffled_eval() -> dict[str, Any]:
    """Stage M4.3 Part 2: Evaluate saved Shuffled-Connectome Control on N=64 unseen UCI digits."""
    print("=== M4.3 Part 2: Shuffled-Connectome Control Unseen Evaluation (0, 1, 4, 7; N=64) ===")
    t0 = time.perf_counter()
    mb = extract_bilateral_optic_mb_circuit(use_cache=True)
    opt_base = extract_graded_optic_lobe_circuit(mb, use_cache=True, include_lc_lplc=False)
    opt_rew, _ = rewire_graded_optic_lobe_degree_preserving(opt_base, seed=1337)
    mb_rew, _ = rewire_mb_visual_pathways_degree_preserving(mb, seed=1337)

    enc_shuf = GradedOpticVisualEncoder(mb_rew, opt_rew, params=_m4_optic_params())
    lif = LIFNeuronParameters(mbon_tonic_drive_mv=6.0)
    tr_digits, te_digits = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=18, n_test_per_class=16)

    c2c, base_d = _discover_and_bind_visual_compartments(
        mb_rew, enc_shuf, lif, tr_digits, n_probe_per_class=4, innate_recruitment=True
    )
    state, _ = load_biological_state(
        "flywire_v783_m4_uci_shuffled_control", expected_connectome_fingerprint=mb_rew.fingerprint
    )
    eng = SparseLIFEngine(mb_rew, lif_params=lif, plasticity_params=DopaminePlasticityParameters(enabled=False), state=state, seed=42)
    dec = MultiCompartmentMBONDecoder(c2c, mode="approach")
    dec.set_baseline_from_rates(base_d)

    ev = evaluate_multiclass_dataset(eng, enc_shuf, dec, te_digits, duration_ms=220.0, n_fixations=2)
    p_ch = _binom_p_greater(ev["total_correct"], 64, 0.25)
    print(
        f"  Shuffled Connectome Unseen UCI Digits (N=64): {ev['accuracy']*100:.1f}% "
        f"({ev['total_correct']}/64, p_chance={p_ch:.3e}) | per_class={ev['per_class_accuracy']} | cm={ev['confusion_matrix']}"
    )
    return {
        "m4_4_uci_shuffled_eval": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "unseen_eval": {
                **ev,
                "wilson_95_ci": _wilson_ci(ev["total_correct"], 64),
                "p_vs_chance": p_ch,
            },
        }
    }


def run_section_uci_shuffled() -> dict[str, Any]:
    """Stage M4.3: Anti-Clever-Hans Degree-Preserving Shuffled-Connectome Control on Unseen UCI Digits (N=64)."""
    tr_part = run_section_uci_shuffled_train()["m4_4_uci_shuffled_train"]
    ev_part = run_section_uci_shuffled_eval()["m4_4_uci_shuffled_eval"]
    return {
        "m4_4_uci_digits_shuffled_control": {
            **tr_part,
            "unseen_eval": ev_part["unseen_eval"],
            "wall_time_s": round(tr_part["wall_time_s"] + ev_part["wall_time_s"], 2),
        }
    }


def _merge_and_finalize(save_dir: Path, section_name: str, partial: dict[str, Any]) -> dict[str, Any]:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    part_path = save_dir / f".milestone4_part_{section_name}.json"
    part_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

    raw: dict[str, Any] = {}
    for p in sorted(save_dir.glob(".milestone4_part_*.json")):
        try:
            raw.update(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue

    merged: dict[str, Any] = {}
    if "m4_1_plasticity_only_uci_digits" in raw:
        merged["m4_1_plasticity_only_uci_digits"] = raw["m4_1_plasticity_only_uci_digits"]

    # Combine Stage M4.2A sub-parts into canonical m4_2_visual_and_silhouettes block
    m42: dict[str, Any] = {}
    for key in ("m4_2_kc_ablation", "m4_2_silhouettes_real", "m4_2_silhouettes_shuffled"):
        if key in raw:
            m42.update({k: v for k, v in raw[key].items() if k != "wall_time_s"})
    if m42:
        m42["wall_time_s"] = round(
            sum(raw[k].get("wall_time_s", 0.0) for k in ("m4_2_kc_ablation", "m4_2_silhouettes_real", "m4_2_silhouettes_shuffled") if k in raw),
            2,
        )
        if "trained_real_flywire" in m42 and "shuffled_connectome_control" in m42:
            m42["trained_real_flywire"]["p_vs_shuffled_connectome"] = _fisher_p_greater(
                m42["trained_real_flywire"]["total_correct"],
                64,
                m42["shuffled_connectome_control"]["total_correct"],
                64,
            )
        merged["m4_2_visual_and_silhouettes"] = m42

    # Combine Stage M4.2B real + no-DA control into canonical m4_3_uci_digits_real_flywire block
    if "m4_3_uci_digits_real_flywire" in raw:
        m43 = dict(raw["m4_3_uci_digits_real_flywire"])
        if "m4_3_uci_naive_and_reload" in raw:
            m43["naive_before"] = raw["m4_3_uci_naive_and_reload"]["naive_before"]
            m43["reloaded_fresh_seed777"] = raw["m4_3_uci_naive_and_reload"]["reloaded_fresh_seed777"]
            m43["wall_time_s"] = round(
                m43.get("wall_time_s", 0.0) + raw["m4_3_uci_naive_and_reload"].get("wall_time_s", 0.0),
                2,
            )
        if "m4_3_uci_no_da_control" in raw:
            m43["strict_no_da_control"] = raw["m4_3_uci_no_da_control"]["strict_no_da_control"]
            m43["trained_real_flywire"]["p_vs_no_da_control"] = _fisher_p_greater(
                m43["trained_real_flywire"]["total_correct"],
                64,
                m43["strict_no_da_control"]["total_correct"],
                64,
            )
            m43["wall_time_s"] = round(
                m43.get("wall_time_s", 0.0) + raw["m4_3_uci_no_da_control"].get("wall_time_s", 0.0),
                2,
            )
        merged["m4_3_uci_digits_real_flywire"] = m43

    if "m4_4_uci_digits_shuffled_control" in raw or "m4_4_uci_shuffled_train" in raw:
        m44: dict[str, Any] = {}
        if "m4_4_uci_shuffled_train" in raw:
            m44.update(raw["m4_4_uci_shuffled_train"])
        if "m4_4_uci_shuffled_eval" in raw:
            m44["unseen_eval"] = raw["m4_4_uci_shuffled_eval"]["unseen_eval"]
            m44["wall_time_s"] = round(
                m44.get("wall_time_s", 0.0) + raw["m4_4_uci_shuffled_eval"].get("wall_time_s", 0.0),
                2,
            )
        if "m4_4_uci_digits_shuffled_control" in raw:
            m44 = dict(raw["m4_4_uci_digits_shuffled_control"])
        if "m4_3_uci_digits_real_flywire" in merged and "unseen_eval" in m44:
            m44["fisher_p_real_flywire_gt_shuffled"] = _fisher_p_greater(
                merged["m4_3_uci_digits_real_flywire"]["trained_real_flywire"]["total_correct"],
                64,
                m44["unseen_eval"]["total_correct"],
                64,
            )
        merged["m4_4_uci_digits_shuffled_control"] = m44

    merged["wall_time_s"] = round(
        sum(v.get("wall_time_s", 0.0) for v in merged.values() if isinstance(v, dict) and "wall_time_s" in v),
        2,
    )
    out_path = save_dir / "milestone4_results.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


SECTION_RUNNERS = {
    "plasticity_only": run_section_plasticity_only,
    "kc_ablation": run_section_kc_ablation,
    "silhouettes_real": run_section_silhouettes_real,
    "silhouettes_shuffled": run_section_silhouettes_shuffled,
    "uci_digits_real": run_section_uci_digits_real,
    "uci_naive_and_reload": run_section_uci_naive_and_reload,
    "uci_no_da": run_section_uci_no_da,
    "uci_shuffled_train": run_section_uci_shuffled_train,
    "uci_shuffled_eval": run_section_uci_shuffled_eval,
    "uci_shuffled": run_section_uci_shuffled,
}


def run_milestone4(save_dir: Path = LOGS_DIR, section: str = "all") -> dict[str, Any]:
    if section != "all":
        res = SECTION_RUNNERS[section]()
        return _merge_and_finalize(save_dir, section, res)

    merged: dict[str, Any] = {}
    for name in SECTION_RUNNERS:
        part = SECTION_RUNNERS[name]()
        merged = _merge_and_finalize(save_dir, name, part)
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", default="all", choices=["all", *SECTION_RUNNERS.keys()])
    args = parser.parse_args()
    run_milestone4(section=args.section)
    print(f"Merged Milestone 4 section={args.section} into {LOGS_DIR / 'milestone4_results.json'}")

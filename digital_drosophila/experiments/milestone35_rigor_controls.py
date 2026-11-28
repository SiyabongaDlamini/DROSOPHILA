"""Milestone 3.5: Scientific Rigor, Large-N Controls, Real-World Stress Tests & Shuffled-Connectome Null Model.

Modularly structured into 4 reproducible sections (runnable individually or end-to-end via
``run_milestone35()``) that merge cleanly into ``milestone35_results.json``:
1. ``reload``       (M3.5.1): Bit-exact checkpoint audit & 5-fresh-seed readout sweep (160ms, 320ms, 2x250ms; N=80 each).
2. ``high_n``       (M3.5.2A): High-N (N=64) Experiment H2 with 95% Wilson CIs, binomial & Fisher exact tests.
3. ``stress_tests`` (M3.5.2B-C): Real UCI Human Handwritten Digits (0,1,4,7; N=64 unseen) & Shifted/Rotated Silhouettes (+,O,/,=).
4. ``shuffled``     (M3.5.3): Exact Maslov-Sneppen degree-preserving randomly rewired 18,650-neuron connectome control.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import stats

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.connectome.compartments import discover_mb_compartments
from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit
from digital_drosophila.connectome.optic_lobe import extract_graded_optic_lobe_circuit
from digital_drosophila.connectome.rewire import (
    rewire_graded_optic_lobe_degree_preserving,
    rewire_mb_visual_pathways_degree_preserving,
)
from digital_drosophila.data.downloader import DEFAULT_RAW_DIR
from digital_drosophila.learning.multiclass_trainer import (
    calibrate_compartment_baselines,
    evaluate_multiclass_dataset,
    evaluate_multiclass_visual,
    train_multiclass_dataset,
    train_multiclass_visual,
)
from digital_drosophila.memory.persistence import load_biological_state, save_biological_state
from digital_drosophila.output_decoding.multiclass_decoder import MultiCompartmentMBONDecoder
from digital_drosophila.reinforcement.compartmental_dopamine import (
    CompartmentalReinforcementController,
)
from digital_drosophila.sensory_encoding.graded_visual_encoder import GradedOpticVisualEncoder
from digital_drosophila.sensory_encoding.visual_encoder import make_benchmark_patterns
from digital_drosophila.simulation.sparse_engine import SparseLIFEngine

LOGS_DIR = Path(__file__).resolve().parent / "logs"
CKPT_NAME = "flywire_v783_m35_rigor_4class"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _fisher_p_greater(k1: int, n1: int, k2: int, n2: int) -> float:
    _, pval = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="greater")
    return float(pval)


def _binom_p_greater(k: int, n: int, p0: float = 0.25) -> float:
    return float(stats.binomtest(k, n, p=p0, alternative="greater").pvalue)


def _discover_visual_compartments(
    mb_graph,
    encoder: GradedOpticVisualEncoder,
    lif_params: LIFNeuronParameters,
    probe_images: list[np.ndarray],
    min_visual_kc_synapses: int = 1200,
    min_mbon_rate_hz: float = 8.0,
) -> list:
    probe_eng = SparseLIFEngine(
        mb_graph,
        lif_params=lif_params,
        plasticity_params=DopaminePlasticityParameters(enabled=False),
        seed=42,
    )
    mean_rates = np.zeros(mb_graph.n_neurons, dtype=np.float64)
    for idx, img in enumerate(probe_images):
        probe_eng.reset_fast_dynamics()
        res = probe_eng.run(
            160.0,
            poisson_rates_hz=encoder.encode(img, label=f"probe_{idx}").poisson_rate_map,
            enable_plasticity=False,
        )
        mean_rates += res.firing_rates_hz / max(1, len(probe_images))

    comps = discover_mb_compartments(
        mb_graph,
        max_compartments=4,
        min_visual_kc_synapses=min_visual_kc_synapses,
        min_dan_mbon_synapses=60,
        active_rates_hz=mean_rates,
        min_mbon_rate_hz=min_mbon_rate_hz,
        min_mbon_purity=0.35,
    )
    if len(comps) < 4:
        comps = discover_mb_compartments(
            mb_graph,
            max_compartments=4,
            min_visual_kc_synapses=200,
            min_dan_mbon_synapses=60,
            active_rates_hz=mean_rates,
            min_mbon_rate_hz=3.0,
            min_mbon_purity=0.25,
        )
    return comps


def _load_uci_digits(
    digits: tuple[int, ...] = (0, 1, 4, 7),
    n_train_per_class: int = 8,
    n_test_per_class: int = 16,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
    gz_path = Path(raw_dir) / "uci_digits.csv.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"UCI digits dataset not found at {gz_path}")
    with gzip.open(gz_path, "rt") as f:
        raw = np.loadtxt(f, delimiter=",")
    X = raw[:, :64].reshape(-1, 8, 8) / 16.0
    y = raw[:, 64].astype(int)

    train_by_cls: dict[str, list[np.ndarray]] = {}
    test_by_cls: dict[str, list[np.ndarray]] = {}
    for d in digits:
        idxs = np.flatnonzero(y == d)
        tr_idxs = idxs[:n_train_per_class]
        te_idxs = idxs[50 : 50 + n_test_per_class]
        cls_key = f"digit_{d}"
        train_by_cls[cls_key] = [
            np.asarray(
                Image.fromarray((X[i] * 255.0).astype(np.uint8)).resize((16, 16), Image.Resampling.BILINEAR),
                dtype=np.float64,
            )
            / 255.0
            for i in tr_idxs
        ]
        test_by_cls[cls_key] = [
            np.asarray(
                Image.fromarray((X[i] * 255.0).astype(np.uint8)).resize((16, 16), Image.Resampling.BILINEAR),
                dtype=np.float64,
            )
            / 255.0
            for i in te_idxs
        ]
    return train_by_cls, test_by_cls


def _make_canonical_silhouettes(size: int = 16) -> dict[str, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0

    plus = np.zeros((size, size), dtype=np.float64)
    plus[6:10, 2:14] = 1.0
    plus[2:14, 6:10] = 1.0

    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    ring = ((r >= 3.5) & (r <= 6.5)).astype(np.float64)

    slash = (np.abs((xx - c) + (yy - c)) <= 2.0).astype(np.float64)
    slash[:1, :] = 0.0
    slash[-1:, :] = 0.0

    eq_bars = np.zeros((size, size), dtype=np.float64)
    eq_bars[3:6, 2:14] = 1.0
    eq_bars[10:13, 2:14] = 1.0

    return {"plus": plus, "ring_O": ring, "slash": slash, "bars_eq": eq_bars}


def _transform_image(img: np.ndarray, dx: float, dy: float, angle_deg: float) -> np.ndarray:
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    rotated = pil.rotate(angle_deg, resample=Image.Resampling.BILINEAR, fillcolor=0)
    shifted = rotated.transform(
        rotated.size,
        Image.Transform.AFFINE,
        (1.0, 0.0, -dx, 0.0, 1.0, -dy),
        resample=Image.Resampling.BILINEAR,
        fillcolor=0,
    )
    return np.asarray(shifted, dtype=np.float64) / 255.0


def _load_core_hybrid():
    mb_graph = extract_bilateral_optic_mb_circuit(use_cache=True)
    optic_graph = extract_graded_optic_lobe_circuit(
        mb_graph, min_hop2_synapses=5, min_hop3_synapses=15, use_cache=True
    )
    graded_enc = GradedOpticVisualEncoder(mb_graph, optic_graph)
    patterns = make_benchmark_patterns(size=16)
    four_classes = {k: patterns[k] for k in ("top_bright", "bottom_bright", "left_bright", "right_bright")}
    lif_mc = LIFNeuronParameters(mbon_tonic_drive_mv=6.8)
    pl_mc = DopaminePlasticityParameters(enabled=True, eta_ltd=0.14, dopamine_threshold=0.95)
    return mb_graph, optic_graph, graded_enc, patterns, four_classes, lif_mc, pl_mc


def run_section_reload() -> dict[str, Any]:
    """M3.5.1: Bit-exact checkpoint audit & 5-fresh-seed readout stabilization (160ms, 320ms, 2x250ms)."""
    print("=== M3.5.1 Checkpoint Reload Audit & Multi-Seed Readout Stabilization (5 Seeds x 16 = 80 Trials) ===")
    t0 = time.perf_counter()
    mb_graph, _, graded_enc, _, four_classes, lif_mc, pl_mc = _load_core_hybrid()
    comps = _discover_visual_compartments(mb_graph, graded_enc, lif_mc, list(four_classes.values()))
    c2c = dict(zip(four_classes.keys(), comps))
    reinf = CompartmentalReinforcementController(c2c, rate_hz=185.0)

    trained_eng = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
    train_multiclass_visual(
        trained_eng, graded_enc, reinf, four_classes, n_epochs=5, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=True, mode="familiarity"
    )
    save_biological_state(trained_eng.state, checkpoint_name=CKPT_NAME, metadata={"experiment": "Milestone 3.5 Rigor"})
    reloaded_state, _ = load_biological_state(CKPT_NAME, expected_connectome_fingerprint=mb_graph.fingerprint)

    # Bit-exact same-seed verification
    eff_max_diff = float(np.max(np.abs(trained_eng.state.synaptic_efficacy - reloaded_state.synaptic_efficacy)))
    eng_live = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, state=trained_eng.state.clone(), seed=999)
    eng_load = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, state=reloaded_state.clone(), seed=999)
    rmap_check = graded_enc.encode(four_classes["top_bright"], label="check").poisson_rate_map
    eng_live.reset_fast_dynamics()
    eng_load.reset_fast_dynamics()
    r_live = eng_live.run(250.0, poisson_rates_hz=rmap_check, enable_plasticity=False)
    r_load = eng_load.run(250.0, poisson_rates_hz=rmap_check, enable_plasticity=False)
    same_seed_spike_max_diff = int(np.max(np.abs(r_live.spike_counts - r_load.spike_counts)))
    print(f"  Bit-exact reload audit: max_efficacy_diff={eff_max_diff:.2e}, same_seed_max_spike_diff={same_seed_spike_max_diff}")

    fresh_seeds = [101, 202, 303, 404, 777]
    window_sweep: dict[str, Any] = {}
    for w_label, dur_ms, n_fix in [
        ("single_160ms", 160.0, 1),
        ("single_320ms", 320.0, 1),
        ("fixation_2x250ms", 250.0, 2),
    ]:
        naive_cal = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
        w_dec = MultiCompartmentMBONDecoder(c2c, mode="familiarity")
        calibrate_compartment_baselines(naive_cal, graded_enc, w_dec, four_classes, n_repeats=4, duration_ms=dur_ms)
        per_seed = []
        tot_corr, tot_tr = 0, 0
        for sd in fresh_seeds:
            r_eng = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, state=reloaded_state.clone(), seed=sd)
            ev = evaluate_multiclass_visual(r_eng, graded_enc, w_dec, four_classes, n_repeats=4, duration_ms=dur_ms, n_fixations=n_fix)
            per_seed.append({"seed": sd, "accuracy": ev["accuracy"], "correct": ev["total_correct"], "trials": ev["total_trials"]})
            tot_corr += ev["total_correct"]
            tot_tr += ev["total_trials"]
        accs = [s["accuracy"] for s in per_seed]
        window_sweep[w_label] = {
            "duration_ms": dur_ms,
            "n_fixations": n_fix,
            "total_integration_ms": dur_ms * n_fix,
            "total_correct": tot_corr,
            "total_trials": tot_tr,
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "std_accuracy": round(float(np.std(accs)), 4),
            "wilson_95_ci": _wilson_ci(tot_corr, tot_tr),
            "per_seed": per_seed,
        }
        print(
            f"  Reload [{w_label:16s}] (N={tot_tr}): {np.mean(accs)*100:5.1f}% +/- {np.std(accs)*100:4.1f}% "
            f"| per-seed={[round(a*100,1) for a in accs]} | 95% CI={window_sweep[w_label]['wilson_95_ci']}"
        )

    return {
        "m35_1_checkpoint_reload_audit": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "bit_exact_efficacy_max_diff": eff_max_diff,
            "same_seed_spike_count_max_diff": same_seed_spike_max_diff,
            "fresh_seeds_tested": fresh_seeds,
            "window_sweep": window_sweep,
        }
    }


def run_section_high_n() -> dict[str, Any]:
    """M3.5.2A: High-N (N = 64) Experiment H2 statistical verification (2 x 220ms fixation)."""
    print("=== M3.5.2A High-N (N = 64) Experiment H2 Statistical Power (2 x 220ms Fixation) ===")
    t0 = time.perf_counter()
    mb_graph, _, graded_enc, _, four_classes, lif_mc, pl_mc = _load_core_hybrid()
    comps = _discover_visual_compartments(mb_graph, graded_enc, lif_mc, list(four_classes.values()))
    c2c = dict(zip(four_classes.keys(), comps))
    reinf = CompartmentalReinforcementController(c2c, rate_hz=185.0)

    trained_eng = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
    ctrl_eng = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
    dec = MultiCompartmentMBONDecoder(c2c, mode="familiarity")
    cdec = MultiCompartmentMBONDecoder(c2c, mode="familiarity")
    base = calibrate_compartment_baselines(trained_eng, graded_enc, dec, four_classes, n_repeats=4, duration_ms=220.0)
    cdec.set_baseline_from_rates(base)

    ev_naive = evaluate_multiclass_visual(trained_eng, graded_enc, dec, four_classes, n_repeats=16, duration_ms=220.0, n_fixations=2)
    train_multiclass_visual(trained_eng, graded_enc, reinf, four_classes, n_epochs=5, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=True, mode="familiarity")
    train_multiclass_visual(ctrl_eng, graded_enc, reinf, four_classes, n_epochs=5, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=False, mode="familiarity")

    ev_trained = evaluate_multiclass_visual(trained_eng, graded_enc, dec, four_classes, n_repeats=16, duration_ms=220.0, n_fixations=2)
    ev_ctrl = evaluate_multiclass_visual(ctrl_eng, graded_enc, cdec, four_classes, n_repeats=16, duration_ms=220.0, n_fixations=2)

    rng_noise = np.random.default_rng(2026)
    noisy_sets = {
        k: [np.clip(img + rng_noise.normal(0.0, 0.18, size=img.shape), 0.0, 1.0) for _ in range(16)]
        for k, img in four_classes.items()
    }
    ev_noisy = evaluate_multiclass_dataset(trained_eng, graded_enc, dec, noisy_sets, duration_ms=220.0, n_fixations=2)

    p_tr_chance = _binom_p_greater(ev_trained["total_correct"], 64, 0.25)
    p_tr_ctrl = _fisher_p_greater(ev_trained["total_correct"], 64, ev_ctrl["total_correct"], 64)
    p_ctrl_chance = _binom_p_greater(ev_ctrl["total_correct"], 64, 0.25)
    print(
        f"  High-N (N=64): Naive={ev_naive['accuracy']*100:.1f}% ({ev_naive['total_correct']}/64) | "
        f"Trained={ev_trained['accuracy']*100:.1f}% ({ev_trained['total_correct']}/64, p_chance={p_tr_chance:.2e}) | "
        f"No-DA Ctrl={ev_ctrl['accuracy']*100:.1f}% ({ev_ctrl['total_correct']}/64, p_chance={p_ctrl_chance:.3f}) | "
        f"Fisher(Trained>Ctrl) p={p_tr_ctrl:.2e} | Unseen Noisy={ev_noisy['accuracy']*100:.1f}%"
    )
    return {
        "m35_2a_high_n_exp_h2": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "n_trials": 64,
            "readout": "2x220ms_fixation",
            "naive_before": {**ev_naive, "wilson_95_ci": _wilson_ci(ev_naive["total_correct"], 64)},
            "trained_graded_da": {
                **ev_trained,
                "wilson_95_ci": _wilson_ci(ev_trained["total_correct"], 64),
                "p_vs_chance": p_tr_chance,
                "p_vs_no_da_control": p_tr_ctrl,
                "n_modified_synapses": int(np.sum(trained_eng.state.synaptic_efficacy[mb_graph.plastic_edge_mask] < 0.99)),
            },
            "strict_no_da_control": {
                **ev_ctrl,
                "wilson_95_ci": _wilson_ci(ev_ctrl["total_correct"], 64),
                "p_vs_chance": p_ctrl_chance,
                "n_modified_synapses": int(np.sum(ctrl_eng.state.synaptic_efficacy[mb_graph.plastic_edge_mask] < 0.99)),
            },
            "unseen_noisy_sigma018": {
                **ev_noisy,
                "wilson_95_ci": _wilson_ci(ev_noisy["total_correct"], 64),
                "p_vs_chance": _binom_p_greater(ev_noisy["total_correct"], 64, 0.25),
            },
        }
    }


def run_section_stress_tests() -> dict[str, Any]:
    """M3.5.2B-C: Real UCI Handwritten Digits (0,1,4,7; N=64 unseen) & Shifted/Rotated Silhouettes."""
    t0 = time.perf_counter()
    mb_graph, _, graded_enc, _, _, lif_mc, pl_mc = _load_core_hybrid()

    print("=== M3.5.2B Stress Test A: Authentic UCI Human Handwritten Digits (0, 1, 4, 7; N = 64 Unseen) ===")
    tr_digits, te_digits = _load_uci_digits(digits=(0, 1, 4, 7), n_train_per_class=8, n_test_per_class=16)
    probe_dig = [tr_digits[k][0] for k in tr_digits] + [tr_digits[k][1] for k in tr_digits]
    comps_dig = _discover_visual_compartments(mb_graph, graded_enc, lif_mc, probe_dig)
    c2c_dig = dict(zip(tr_digits.keys(), comps_dig))
    reinf_dig = CompartmentalReinforcementController(c2c_dig, rate_hz=185.0)
    pl_dig = DopaminePlasticityParameters(enabled=True, eta_ltd=0.045, dopamine_threshold=0.95)
    eng_dig = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_dig, seed=42)
    ctrl_dig = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_dig, seed=42)
    dec_dig = MultiCompartmentMBONDecoder(c2c_dig, mode="familiarity")
    cdec_dig = MultiCompartmentMBONDecoder(c2c_dig, mode="familiarity")

    mean_tr_digits = {k: np.mean(v, axis=0) for k, v in tr_digits.items()}
    base_dig = calibrate_compartment_baselines(eng_dig, graded_enc, dec_dig, mean_tr_digits, n_repeats=3, duration_ms=180.0)
    cdec_dig.set_baseline_from_rates(base_dig)

    ev_dig_naive = evaluate_multiclass_dataset(eng_dig, graded_enc, dec_dig, te_digits, duration_ms=180.0, n_fixations=2)
    train_multiclass_dataset(eng_dig, graded_enc, reinf_dig, tr_digits, n_epochs=2, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=True, mode="familiarity")
    train_multiclass_dataset(ctrl_dig, graded_enc, reinf_dig, tr_digits, n_epochs=2, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=False, mode="familiarity")
    ev_dig_trained = evaluate_multiclass_dataset(eng_dig, graded_enc, dec_dig, te_digits, duration_ms=180.0, n_fixations=2)
    ev_dig_ctrl = evaluate_multiclass_dataset(ctrl_dig, graded_enc, cdec_dig, te_digits, duration_ms=180.0, n_fixations=2)
    p_dig_chance = _binom_p_greater(ev_dig_trained["total_correct"], 64, 0.25)
    p_dig_ctrl = _fisher_p_greater(ev_dig_trained["total_correct"], 64, ev_dig_ctrl["total_correct"], 64)
    print(
        f"  UCI Unseen Digits (0,1,4,7; N=64): Naive={ev_dig_naive['accuracy']*100:.1f}% -> "
        f"Trained={ev_dig_trained['accuracy']*100:.1f}% ({ev_dig_trained['total_correct']}/64, p_chance={p_dig_chance:.3e}) | "
        f"No-DA Ctrl={ev_dig_ctrl['accuracy']*100:.1f}% ({ev_dig_ctrl['total_correct']}/64, Fisher p={p_dig_ctrl:.3e}) | "
        f"per-class={ev_dig_trained['per_class_accuracy']}"
    )

    print("=== M3.5.2C Stress Test B: Shifted & Rotated Silhouettes (+, O, /, =; Saturation Curve) ===")
    sil_proto = _make_canonical_silhouettes(size=16)
    comps_sil = _discover_visual_compartments(mb_graph, graded_enc, lif_mc, list(sil_proto.values()))
    c2c_sil = dict(zip(sil_proto.keys(), comps_sil))
    reinf_sil = CompartmentalReinforcementController(c2c_sil, rate_hz=185.0)
    eng_sil = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
    dec_sil = MultiCompartmentMBONDecoder(c2c_sil, mode="familiarity")
    calibrate_compartment_baselines(eng_sil, graded_enc, dec_sil, sil_proto, n_repeats=3, duration_ms=180.0)
    train_multiclass_visual(eng_sil, graded_enc, reinf_sil, sil_proto, n_epochs=5, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=True, mode="familiarity")

    rng_sil = np.random.default_rng(707)
    sil_tiers = {
        "canonical_0px_0deg": {k: [img.copy() for _ in range(4)] for k, img in sil_proto.items()},
        "mild_1px_8deg": {
            k: [_transform_image(img, rng_sil.uniform(-1.0, 1.0), rng_sil.uniform(-1.0, 1.0), rng_sil.uniform(-8.0, 8.0)) for _ in range(6)]
            for k, img in sil_proto.items()
        },
        "strong_2px_15deg": {
            k: [_transform_image(img, rng_sil.uniform(-2.0, 2.0), rng_sil.uniform(-2.0, 2.0), rng_sil.uniform(-15.0, 15.0)) for _ in range(6)]
            for k, img in sil_proto.items()
        },
    }
    sil_results: dict[str, Any] = {}
    for tier_name, ds in sil_tiers.items():
        ev_t = evaluate_multiclass_dataset(eng_sil, graded_enc, dec_sil, ds, duration_ms=180.0, n_fixations=2)
        ev_t["wilson_95_ci"] = _wilson_ci(ev_t["total_correct"], ev_t["total_trials"])
        ev_t["p_vs_chance"] = _binom_p_greater(ev_t["total_correct"], ev_t["total_trials"], 0.25)
        sil_results[tier_name] = ev_t
        print(f"  Silhouettes [{tier_name:18s}] (N={ev_t['total_trials']}): {ev_t['accuracy']*100:.1f}% ({ev_t['total_correct']}/{ev_t['total_trials']}, p={ev_t['p_vs_chance']:.3e})")

    return {
        "m35_2b_uci_handwritten_digits": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "digits": [0, 1, 4, 7],
            "n_train_per_class": 8,
            "n_test_unseen_total": 64,
            "compartments": [c.compartment_id for c in comps_dig],
            "naive_before": {**ev_dig_naive, "wilson_95_ci": _wilson_ci(ev_dig_naive["total_correct"], 64)},
            "trained_graded_da": {
                **ev_dig_trained,
                "wilson_95_ci": _wilson_ci(ev_dig_trained["total_correct"], 64),
                "p_vs_chance": p_dig_chance,
                "p_vs_no_da_control": p_dig_ctrl,
            },
            "strict_no_da_control": {
                **ev_dig_ctrl,
                "wilson_95_ci": _wilson_ci(ev_dig_ctrl["total_correct"], 64),
            },
        },
        "m35_2c_shifted_rotated_silhouettes": {
            "classes": list(sil_proto.keys()),
            "compartments": [c.compartment_id for c in comps_sil],
            "tiers": sil_results,
        },
    }


def run_section_shuffled() -> dict[str, Any]:
    """M3.5.3: Exact Maslov-Sneppen degree-preserving randomly rewired 18,650-neuron connectome control."""
    print("=== M3.5.3 Degree-Preserving Shuffled-Connectome Null Control (18,650 Neurons) ===")
    t0 = time.perf_counter()
    mb_graph, optic_graph, graded_enc, patterns, four_classes, lif_mc, pl_mc = _load_core_hybrid()

    opt_rew, rep_opt_rew = rewire_graded_optic_lobe_degree_preserving(optic_graph, seed=1337)
    mb_rew, rep_mb_rew = rewire_mb_visual_pathways_degree_preserving(mb_graph, seed=1337)
    enc_shuf_opt = GradedOpticVisualEncoder(mb_graph, opt_rew)
    enc_shuf_both = GradedOpticVisualEncoder(mb_rew, opt_rew)

    pat8 = ["top_bright", "bottom_bright", "left_bright", "right_bright", "horizontal_bars", "vertical_bars", "checkerboard", "ring"]
    topo_ablation: dict[str, Any] = {}
    for topo_name, g_mb, enc_obj in [
        ("real_flywire_v783", mb_graph, graded_enc),
        ("shuffled_optic_only", mb_graph, enc_shuf_opt),
        ("shuffled_optic_and_mb", mb_rew, enc_shuf_both),
    ]:
        t_eng = SparseLIFEngine(g_mb, lif_params=lif_mc, plasticity_params=DopaminePlasticityParameters(enabled=False), seed=42)
        vecs, same_s, shift_s, act_vkcs = {}, [], [], []
        for nm in pat8:
            reps = []
            for _ in range(2):
                t_eng.reset_fast_dynamics()
                r = t_eng.run(200.0, poisson_rates_hz=enc_obj.encode(patterns[nm], label=nm).poisson_rate_map, enable_plasticity=False)
                vkc = r.spike_counts[g_mb.populations.visual_kcs].astype(np.float64)
                act_vkcs.append(int(np.sum(vkc > 0)))
                reps.append(vkc)
            same_s.append(_cos(reps[0], reps[1]))
            vecs[nm] = 0.5 * (reps[0] + reps[1])

            sh_img = _transform_image(patterns[nm], dx=1.0, dy=1.0, angle_deg=0.0)
            t_eng.reset_fast_dynamics()
            r_sh = t_eng.run(200.0, poisson_rates_hz=enc_obj.encode(sh_img, label=f"{nm}_sh").poisson_rate_map, enable_plasticity=False)
            shift_s.append(_cos(vecs[nm], r_sh.spike_counts[g_mb.populations.visual_kcs].astype(np.float64)))

        diff_s = [_cos(vecs[a], vecs[b]) for i, a in enumerate(pat8) for b in pat8[i + 1 :]]
        topo_ablation[topo_name] = {
            "mean_active_visual_kcs": round(float(np.mean(act_vkcs)), 2),
            "same_cosine": round(float(np.mean(same_s)), 4),
            "diff_cosine": round(float(np.mean(diff_s)), 4),
            "separation_margin": round(float(np.mean(same_s) - np.mean(diff_s)), 4),
            "shift_1px_coherence": round(float(np.mean(shift_s)), 4),
        }
        print(
            f"  Topology [{topo_name:22s}]: active_VisKCs={topo_ablation[topo_name]['mean_active_visual_kcs']:5.1f} | "
            f"margin={topo_ablation[topo_name]['separation_margin']:+.4f} | shift_1px_coherence={topo_ablation[topo_name]['shift_1px_coherence']:.4f}"
        )

    comps_shuf = _discover_visual_compartments(mb_rew, enc_shuf_both, lif_mc, list(four_classes.values()))
    c2c_shuf = dict(zip(four_classes.keys(), comps_shuf))
    reinf_shuf = CompartmentalReinforcementController(c2c_shuf, rate_hz=185.0)
    eng_shuf = SparseLIFEngine(mb_rew, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
    dec_shuf = MultiCompartmentMBONDecoder(c2c_shuf, mode="familiarity")
    calibrate_compartment_baselines(eng_shuf, enc_shuf_both, dec_shuf, four_classes, n_repeats=4, duration_ms=220.0)
    ev_shuf_before = evaluate_multiclass_visual(eng_shuf, enc_shuf_both, dec_shuf, four_classes, n_repeats=16, duration_ms=220.0, n_fixations=2)
    train_multiclass_visual(eng_shuf, enc_shuf_both, reinf_shuf, four_classes, n_epochs=5, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=True, mode="familiarity")
    ev_shuf_after = evaluate_multiclass_visual(eng_shuf, enc_shuf_both, dec_shuf, four_classes, n_repeats=16, duration_ms=220.0, n_fixations=2)
    n_mod_shuf = int(np.sum(eng_shuf.state.synaptic_efficacy[mb_rew.plastic_edge_mask] < 0.99))
    print(
        f"  Shuffled Connectome Exp H2 (N=64): Before={ev_shuf_before['accuracy']*100:.1f}% ({ev_shuf_before['total_correct']}/64) -> "
        f"After={ev_shuf_after['accuracy']*100:.1f}% ({ev_shuf_after['total_correct']}/64, mod={n_mod_shuf})"
    )

    return {
        "m35_3_shuffled_connectome_control": {
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "optic_rewiring_verification": rep_opt_rew,
            "mb_rewiring_verification": rep_mb_rew,
            "topology_representation_ablation": topo_ablation,
            "shuffled_compartments": [c.compartment_id for c in comps_shuf],
            "shuffled_exp_h2_before": {**ev_shuf_before, "wilson_95_ci": _wilson_ci(ev_shuf_before["total_correct"], 64)},
            "shuffled_exp_h2_after": {
                **ev_shuf_after,
                "wilson_95_ci": _wilson_ci(ev_shuf_after["total_correct"], 64),
                "p_vs_chance": _binom_p_greater(ev_shuf_after["total_correct"], 64, 0.25),
                "n_modified_synapses": n_mod_shuf,
            },
        }
    }


def _merge_and_finalize(save_dir: Path, section_name: str, partial: dict[str, Any]) -> dict[str, Any]:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    part_path = save_dir / f".milestone35_part_{section_name}.json"
    part_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

    merged: dict[str, Any] = {}
    for p in sorted(save_dir.glob(".milestone35_part_*.json")):
        try:
            merged.update(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    if "m35_2a_high_n_exp_h2" in merged and "m35_3_shuffled_connectome_control" in merged:
        k_real = merged["m35_2a_high_n_exp_h2"]["trained_graded_da"]["total_correct"]
        k_shuf = merged["m35_3_shuffled_connectome_control"]["shuffled_exp_h2_after"]["total_correct"]
        merged["m35_3_shuffled_connectome_control"]["fisher_p_real_flywire_gt_shuffled"] = _fisher_p_greater(
            k_real, 64, k_shuf, 64
        )
    merged["wall_time_s"] = round(
        sum(
            v.get("wall_time_s", 0.0)
            for v in merged.values()
            if isinstance(v, dict) and "wall_time_s" in v
        ),
        2,
    )
    out_path = save_dir / "milestone35_results.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def run_milestone35(save_dir: Path = LOGS_DIR, section: str = "all") -> dict[str, Any]:
    runners = {
        "reload": run_section_reload,
        "high_n": run_section_high_n,
        "stress_tests": run_section_stress_tests,
        "shuffled": run_section_shuffled,
    }
    if section != "all":
        res = runners[section]()
        return _merge_and_finalize(save_dir, section, res)

    merged: dict[str, Any] = {}
    for name in ("reload", "high_n", "stress_tests", "shuffled"):
        part = runners[name]()
        merged = _merge_and_finalize(save_dir, name, part)
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", default="all", choices=["all", "reload", "high_n", "stress_tests", "shuffled"])
    args = parser.parse_args()
    out = run_milestone35(section=args.section)
    print(f"Merged Milestone 3.5 section={args.section} into {LOGS_DIR / 'milestone35_results.json'}")

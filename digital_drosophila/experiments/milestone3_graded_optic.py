"""Milestone 3 Experimental Suite: Hybrid Graded-Potential Optic Lobe (Lappalainen et al. 2024)
+ Spiking Bilateral Mushroom Body (Shiu et al. 2024 + Handler et al. 2019) on Real FlyWire v783.

Executes and measures:
- M3.1: Real 3-hop FlyWire v783 Graded Optic Lobe extraction & validation (12,965 neurons,
        684,639 edges, 2,405,338 synapses -> 18,650 unique real FlyWire v783 neurons combined!)
- M3.2: Direct Head-to-Head Ablation (Spiking-Only Optic vs. Graded-Potential Optic) on
        Visual KC pattern separation across 8 diverse visual patterns
- M3.3: Experiment H2 — 4-Class Biological Visual Recognition via Graded Optic Lobe +
        Strict Zero-Drift No-Dopamine Control + Unseen Noisy Generalization + Persistent Reload
- M3.4: Experiment F2 — Spatial Rule Learning & Unseen Exemplar Transfer via Graded Optic Lobe
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.connectome.compartments import discover_mb_compartments
from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit
from digital_drosophila.connectome.optic_lobe import (
    extract_graded_optic_lobe_circuit,
    validate_graded_optic_lobe,
)
from digital_drosophila.experiments.rule_learning import run_rule_learning_experiment
from digital_drosophila.learning.multiclass_trainer import (
    calibrate_compartment_baselines,
    evaluate_multiclass_visual,
    train_multiclass_visual,
)
from digital_drosophila.memory.persistence import load_biological_state, save_biological_state
from digital_drosophila.output_decoding.multiclass_decoder import MultiCompartmentMBONDecoder
from digital_drosophila.reinforcement.compartmental_dopamine import (
    CompartmentalReinforcementController,
)
from digital_drosophila.sensory_encoding.graded_visual_encoder import GradedOpticVisualEncoder
from digital_drosophila.sensory_encoding.visual_encoder import (
    RetinotopicVisualEncoder,
    make_benchmark_patterns,
)
from digital_drosophila.simulation.sparse_engine import SparseLIFEngine

LOGS_DIR = Path(__file__).resolve().parent / "logs"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_spiking_vs_graded_ablation(
    mb_graph,
    graded_encoder: GradedOpticVisualEncoder,
    patterns: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Direct head-to-head comparison of Spiking-Only Optic vs Graded-Potential Optic on Visual KC separation."""
    test_names = [
        "top_bright",
        "bottom_bright",
        "left_bright",
        "right_bright",
        "horizontal_bars",
        "vertical_bars",
        "checkerboard",
        "ring",
    ]
    sp_eng = SparseLIFEngine(
        mb_graph,
        lif_params=LIFNeuronParameters(mbon_tonic_drive_mv=6.4),
        plasticity_params=DopaminePlasticityParameters(enabled=False),
        seed=42,
    )
    sp_optic_enc = RetinotopicVisualEncoder(mb_graph, pathway="optic", max_rate_hz=140.0)

    out: dict[str, Any] = {}
    for mode in ("spiking_optic", "graded_optic"):
        kc_vecs = {}
        same_sims = []
        optic_ms = []
        act_vpns = []
        act_vkcs = []
        mbon_sps = []

        for name in test_names:
            reps = []
            for _ in range(2):
                sp_eng.reset_fast_dynamics()
                if mode == "spiking_optic":
                    t1 = time.perf_counter()
                    rmap = sp_optic_enc.encode(patterns[name], label=name).poisson_rate_map
                    optic_ms.append((time.perf_counter() - t1) * 1000.0)
                    res = sp_eng.run(200.0, poisson_rates_hz=rmap, enable_plasticity=False)
                    act_vpns.append(int(np.sum(res.spike_counts[mb_graph.populations.visual_inputs] > 0)))
                else:
                    enc_stim = graded_encoder.encode(patterns[name], label=name)
                    assert graded_encoder.last_response is not None
                    optic_ms.append(graded_encoder.last_response.wall_time_ms)
                    act_vpns.append(graded_encoder.last_response.n_active_vpns)
                    res = sp_eng.run(200.0, poisson_rates_hz=enc_stim.poisson_rate_map, enable_plasticity=False)

                vkc = res.spike_counts[mb_graph.populations.visual_kcs].astype(np.float64)
                act_vkcs.append(int(np.sum(vkc > 0)))
                mbon_sps.append(int(np.sum(res.spike_counts[mb_graph.populations.mbons])))
                reps.append(vkc)
            same_sims.append(_cos(reps[0], reps[1]))
            kc_vecs[name] = 0.5 * (reps[0] + reps[1])

        diff_sims = [
            _cos(kc_vecs[a], kc_vecs[b])
            for i, a in enumerate(test_names)
            for b in test_names[i + 1 :]
        ]
        same_m = float(np.mean(same_sims))
        diff_m = float(np.mean(diff_sims))
        out[mode] = {
            "mean_optic_wall_ms": round(float(np.mean(optic_ms)), 2),
            "mean_active_vpns": round(float(np.mean(act_vpns)), 2),
            "mean_active_visual_kcs": round(float(np.mean(act_vkcs)), 2),
            "mean_mbon_spikes": round(float(np.mean(mbon_sps)), 2),
            "same_cosine": round(same_m, 4),
            "diff_cosine": round(diff_m, 4),
            "separation_margin": round(same_m - diff_m, 4),
        }

    out["separation_improvement_factor"] = round(
        out["graded_optic"]["separation_margin"] / max(out["spiking_optic"]["separation_margin"], 1e-6),
        2,
    )
    return out


def run_milestone3(save_dir: Path = LOGS_DIR) -> dict[str, Any]:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=== M3.1 Extracting & Validating 3-Hop Real FlyWire v783 Graded Optic Lobe + Bilateral MB ===")
    t0 = time.perf_counter()
    mb_graph = extract_bilateral_optic_mb_circuit(use_cache=True)
    optic_graph = extract_graded_optic_lobe_circuit(
        mb_graph, min_hop2_synapses=5, min_hop3_synapses=15, use_cache=True
    )
    optic_val = validate_graded_optic_lobe(optic_graph, mb_graph)
    combined_unique_neurons = len(set(mb_graph.root_ids.tolist()) | set(optic_graph.root_ids.tolist()))
    print(
        f"  Graded Optic Lobe: {optic_graph.n_neurons:,} real neurons ({optic_graph.n_edges:,} edges, "
        f"{optic_graph.total_synapses:,} synapses) | Bilateral MB: {mb_graph.n_neurons:,} neurons | "
        f"Combined unique real FlyWire v783 neurons: {combined_unique_neurons:,} in {time.perf_counter()-t0:.2f}s | "
        f"validation_passed={optic_val['passed']}"
    )

    graded_encoder = GradedOpticVisualEncoder(mb_graph, optic_graph)
    patterns = make_benchmark_patterns(size=16)

    print("=== M3.2 Head-to-Head Ablation: Spiking Optic vs. Graded-Potential Optic (8 Visual Patterns) ===")
    ablation = run_spiking_vs_graded_ablation(mb_graph, graded_encoder, patterns)
    sp = ablation["spiking_optic"]
    gr = ablation["graded_optic"]
    print(
        f"  Spiking Optic: active_VisKCs={sp['mean_active_visual_kcs']:.1f}, same={sp['same_cosine']:.3f}, "
        f"diff={sp['diff_cosine']:.3f}, margin={sp['separation_margin']:+.3f}"
    )
    print(
        f"  Graded  Optic: active_VisKCs={gr['mean_active_visual_kcs']:.1f}, same={gr['same_cosine']:.3f}, "
        f"diff={gr['diff_cosine']:.3f}, margin={gr['separation_margin']:+.3f} "
        f"({ablation['separation_improvement_factor']}x improvement, optic_time={gr['mean_optic_wall_ms']:.1f}ms)"
    )

    print("=== M3.3 Experiment H2: 4-Class Biological Recognition via Graded Optic + Strict No-DA Control ===")
    four_classes = {
        "top_bright": patterns["top_bright"],
        "bottom_bright": patterns["bottom_bright"],
        "left_bright": patterns["left_bright"],
        "right_bright": patterns["right_bright"],
    }
    lif_mc = LIFNeuronParameters(mbon_tonic_drive_mv=6.8)
    # Non-saturating biological LTD (eta=0.14, 5 epochs) prevents 0 Hz floor-clipping ties while
    # higher Dop1R1 phasic threshold (0.95) suppresses spontaneous KC->DAN drift in No-DA control
    pl_mc = DopaminePlasticityParameters(enabled=True, eta_ltd=0.14, dopamine_threshold=0.95)

    probe_eng = SparseLIFEngine(
        mb_graph,
        lif_params=lif_mc,
        plasticity_params=DopaminePlasticityParameters(enabled=False),
        seed=42,
    )
    mean_vis_rates = np.zeros(mb_graph.n_neurons, dtype=np.float64)
    for label, img in four_classes.items():
        probe_eng.reset_fast_dynamics()
        r_p = probe_eng.run(
            160.0,
            poisson_rates_hz=graded_encoder.encode(img, label=label).poisson_rate_map,
            enable_plasticity=False,
        )
        mean_vis_rates += r_p.firing_rates_hz / len(four_classes)

    compartments = discover_mb_compartments(
        mb_graph,
        max_compartments=4,
        min_visual_kc_synapses=1200,
        min_dan_mbon_synapses=60,
        active_rates_hz=mean_vis_rates,
        min_mbon_rate_hz=8.0,
        min_mbon_purity=0.35,
    )
    for c in compartments:
        c_rate = float(np.mean(mean_vis_rates[c.mbon_indices]))
        print(
            f"  Compartment {c.compartment_id:14s}: naive={c_rate:5.1f} Hz, "
            f"visKC={c.visual_kc_synapses:4d}, DAN->MBON={c.dan_to_mbon_synapses:4d} syn, purity={c.specificity_ratio:.2f}"
        )

    c2c = dict(zip(four_classes.keys(), compartments))
    reinf = CompartmentalReinforcementController(c2c, rate_hz=185.0)
    mc_eng = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
    ctrl_eng = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, seed=42)
    mc_dec = MultiCompartmentMBONDecoder(c2c, mode="familiarity")
    ctrl_dec = MultiCompartmentMBONDecoder(c2c, mode="familiarity")

    baselines = calibrate_compartment_baselines(mc_eng, graded_encoder, mc_dec, four_classes, n_repeats=2, duration_ms=160.0)
    ctrl_dec.set_baseline_from_rates(baselines)

    ev_before = evaluate_multiclass_visual(mc_eng, graded_encoder, mc_dec, four_classes, n_repeats=4, duration_ms=160.0)
    train_hist = train_multiclass_visual(
        mc_eng, graded_encoder, reinf, four_classes, n_epochs=5, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=True, mode="familiarity"
    )
    ctrl_hist = train_multiclass_visual(
        ctrl_eng, graded_encoder, reinf, four_classes, n_epochs=5, stimulus_ms=160.0, reinforcement_ms=140.0, deliver_dopamine=False, mode="familiarity"
    )

    ev_after = evaluate_multiclass_visual(mc_eng, graded_encoder, mc_dec, four_classes, n_repeats=4, duration_ms=160.0)
    ev_ctrl = evaluate_multiclass_visual(ctrl_eng, graded_encoder, ctrl_dec, four_classes, n_repeats=4, duration_ms=160.0)

    rng = np.random.default_rng(2026)
    noisy_four = {
        k: np.clip(v + rng.normal(0.0, 0.18, size=v.shape), 0.0, 1.0)
        for k, v in four_classes.items()
    }
    ev_noisy = evaluate_multiclass_visual(mc_eng, graded_encoder, mc_dec, noisy_four, n_repeats=4, duration_ms=160.0)

    ckpt_name = "flywire_v783_hybrid_graded_4class_trained"
    save_biological_state(
        mc_eng.state,
        checkpoint_name=ckpt_name,
        metadata={"experiment": "Milestone 3 Exp H2 Hybrid Graded Optic 4-Class", "compartments": [c.compartment_id for c in compartments]},
    )
    reloaded_state, _ = load_biological_state(ckpt_name, expected_connectome_fingerprint=mb_graph.fingerprint)
    reloaded_eng = SparseLIFEngine(mb_graph, lif_params=lif_mc, plasticity_params=pl_mc, state=reloaded_state, seed=777)
    ev_reloaded = evaluate_multiclass_visual(reloaded_eng, graded_encoder, mc_dec, four_classes, n_repeats=4, duration_ms=160.0)

    n_mod_trained = int(np.sum(mc_eng.state.synaptic_efficacy[mb_graph.plastic_edge_mask] < 0.99))
    n_mod_ctrl = int(np.sum(ctrl_eng.state.synaptic_efficacy[mb_graph.plastic_edge_mask] < 0.99))
    print(
        f"  Exp H2 4-Class (chance=25%): BEFORE={ev_before['accuracy']*100:.1f}% -> "
        f"AFTER={ev_after['accuracy']*100:.1f}% (mod={n_mod_trained:,}) | "
        f"Strict No-DA Ctrl={ev_ctrl['accuracy']*100:.1f}% (mod={n_mod_ctrl:,}) | "
        f"Unseen Noisy={ev_noisy['accuracy']*100:.1f}% | Reloaded={ev_reloaded['accuracy']*100:.1f}%"
    )

    print("=== M3.4 Experiment F2: Spatial Rule Learning & Unseen Exemplar Transfer via Graded Optic ===")
    rule_brain = BrainInterface(
        graph=mb_graph,
        lif_params=LIFNeuronParameters(mbon_tonic_drive_mv=5.0),
        plasticity_params=DopaminePlasticityParameters(enabled=True, eta_ltd=0.18, dopamine_threshold=0.55),
        seed=404,
        visual_encoder=graded_encoder,
    )
    exp_f2 = run_rule_learning_experiment(rule_brain, n_epochs=3, seed=404)
    print(
        f"  Exp F2 Unseen Rule Gap: BEFORE={exp_f2['unseen_rule_gap_before']:+.3f} -> "
        f"AFTER={exp_f2['unseen_rule_gap_after']:+.3f} (gain={exp_f2['rule_transfer_gain']:+.3f})"
    )

    results = {
        "graded_optic_validation_passed": optic_val["passed"],
        "graded_optic_summary": optic_graph.summary(),
        "bilateral_mb_summary": mb_graph.summary(),
        "combined_unique_neurons": combined_unique_neurons,
        "combined_total_edges": int(optic_graph.n_edges + mb_graph.n_edges),
        "combined_total_synapses": int(optic_graph.total_synapses + mb_graph.total_synapses),
        "spiking_vs_graded_ablation": ablation,
        "discovered_compartments": [c.to_dict() for c in compartments],
        "experiment_h2_graded_4class": {
            "baseline_compartment_rates_hz": {k: round(v, 3) for k, v in baselines.items()},
            "before_training": ev_before,
            "after_training": ev_after,
            "no_dopamine_control": ev_ctrl,
            "unseen_noisy_test": ev_noisy,
            "reloaded_checkpoint_test": ev_reloaded,
            "n_modified_synapses_trained": n_mod_trained,
            "n_modified_synapses_control": n_mod_ctrl,
            "training_history": train_hist,
            "control_history": ctrl_hist,
        },
        "experiment_f2_graded_rule_transfer": exp_f2,
    }

    out_path = save_dir / "milestone3_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Milestone 3 results to {out_path}")
    return results


if __name__ == "__main__":
    run_milestone3()

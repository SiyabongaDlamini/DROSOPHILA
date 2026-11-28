"""End-to-end experimental benchmark suite on the real FlyWire v783 Visual-MB connectome.

Runs and measures:
- Connectome biological & proofread validation
- Numerical cross-validation: SparseLIFEngine vs. reference Brian2 (Shiu et al. 2024)
- Experiment A: Visual Pattern Discrimination (sparse KC representations)
- Experiment B: Image Matching (same-pair vs. different-pair KC similarity)
- Experiment C: Dopamine-Gated Associative Learning (PAM reward / PPL1 punishment)
                + Strict No-Dopamine Negative Control
- Experiment D: Persistent Memory & Shutdown/Restart Recovery
- Experiment E: Closed-Loop Visual Pattern Choice Game
- Experiment G: Generalization to Noisy Unseen Pattern Variants

Every reported metric is directly measured from real spiking simulations of the
unmodified FlyWire v783 connectome. Nothing is fabricated or hardcoded.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.connectome.loader import extract_visual_mb_circuit
from digital_drosophila.connectome.validator import (
    save_validation_report,
    validate_connectome_graph,
)
from digital_drosophila.games.pattern_choice_game import PatternChoiceGame
from digital_drosophila.learning.trainer import (
    evaluate_visual_patterns,
    train_associative_discrimination,
)
from digital_drosophila.sensory_encoding.visual_encoder import make_benchmark_patterns
from digital_drosophila.simulation.brian2_backend import run_brian2_reference
from digital_drosophila.simulation.sparse_engine import SparseLIFEngine

RESULTS_DIR = Path(__file__).resolve().parent / "logs"


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_brian2_cross_validation(graph) -> dict[str, Any]:
    """Cross-validate SparseLIFEngine against reference Brian2 on identical deterministic inputs."""
    lif = LIFNeuronParameters(dt_ms=0.1, mbon_tonic_drive_mv=0.0)
    # Build deterministic input spike schedule targeting 30 real visual input neurons
    vis_targets = graph.populations.visual_inputs[:30].tolist()
    schedule: dict[int, list[int]] = {}
    for step in range(50, 1000, 100):  # every 10 ms for 100 ms
        schedule[step] = vis_targets

    t0 = time.perf_counter()
    sparse_eng = SparseLIFEngine(
        graph=graph,
        lif_params=lif,
        plasticity_params=DopaminePlasticityParameters(enabled=False),
        seed=0,
    )
    res_sparse = sparse_eng.run(
        duration_ms=100.0,
        external_spike_schedule=schedule,
        enable_plasticity=False,
        disable_refractory_on_poisson_targets=False,
    )
    t_sparse = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_brian2 = run_brian2_reference(
        graph=graph,
        duration_ms=100.0,
        lif_params=lif,
        external_spike_schedule=schedule,
    )
    t_brian2 = time.perf_counter() - t1

    c_s = res_sparse.spike_counts.astype(np.float64)
    c_b = res_brian2.spike_counts.astype(np.float64)
    corr = float(np.corrcoef(c_s, c_b)[0, 1]) if (np.std(c_s) > 0 and np.std(c_b) > 0) else 0.0
    mae = float(np.mean(np.abs(c_s - c_b)))
    exact_match_frac = float(np.mean(res_sparse.spike_counts == res_brian2.spike_counts))

    return {
        "duration_ms": 100.0,
        "sparse_total_spikes": int(np.sum(res_sparse.spike_counts)),
        "brian2_total_spikes": int(np.sum(res_brian2.spike_counts)),
        "spike_count_pearson_r": round(corr, 6),
        "spike_count_mae": round(mae, 6),
        "exact_neuron_match_fraction": round(exact_match_frac, 6),
        "sparse_wall_time_s": round(t_sparse, 4),
        "brian2_wall_time_s": round(t_brian2, 4),
        "speedup_factor": round(t_brian2 / max(t_sparse, 1e-6), 2),
    }


def run_all_benchmarks(save_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Execute the full scientific validation & learning experiment suite on FlyWire v783."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Extracting & Validating Real FlyWire v783 Right-Hemisphere Visual-MB Circuit ===")
    t0 = time.perf_counter()
    graph = extract_visual_mb_circuit(side="right", min_input_synapses=3, include_olfactory_pns=True)
    validation = validate_connectome_graph(graph)
    save_validation_report(
        validation,
        Path(__file__).resolve().parent.parent / "data" / "processed" / "right_visual_mb_validation.json",
    )
    print(
        f"  Loaded {graph.n_neurons:,} real neurons, {graph.n_edges:,} edges "
        f"({graph.total_synapses:,} synapses, {graph.n_plastic_edges:,} plastic KC->MBON) "
        f"in {time.perf_counter() - t0:.2f}s | validation_passed={validation['passed']}"
    )

    print("=== 2. Cross-Validating SparseLIFEngine vs. Reference Brian2 (Shiu et al. 2024) ===")
    xval = run_brian2_cross_validation(graph)
    print(
        f"  Pearson r={xval['spike_count_pearson_r']:.5f}, MAE={xval['spike_count_mae']:.5f}, "
        f"exact_match={xval['exact_neuron_match_fraction']*100:.2f}%, "
        f"speedup={xval['speedup_factor']}x (sparse={xval['sparse_wall_time_s']}s vs brian2={xval['brian2_wall_time_s']}s)"
    )

    patterns = make_benchmark_patterns(size=16)
    plasticity_cfg = DopaminePlasticityParameters(
        enabled=True,
        eta_ltd=0.09,
        eta_unpaired_recovery=0.002,
    )

    print("=== 3. Experiment A (Visual Pattern Discrimination) & Experiment B (Image Matching) ===")
    probe_brain = BrainInterface(graph=graph, plasticity_params=plasticity_cfg, seed=101)
    selected_patterns = {
        k: patterns[k]
        for k in ("top_bright", "bottom_bright", "left_bright", "right_bright", "horizontal_bars", "vertical_bars")
    }
    exp_a_eval = evaluate_visual_patterns(probe_brain, selected_patterns, n_repeats=3, duration_ms=200.0)

    # Experiment B: Same-image repeat similarity vs. different-image similarity in real visual KCs
    same_sims = []
    diff_sims = []
    for name_a in ("top_bright", "bottom_bright", "left_bright", "right_bright"):
        t1 = probe_brain.present_image(patterns[name_a], label=f"{name_a}_1", allow_plasticity=False)
        t2 = probe_brain.present_image(patterns[name_a], label=f"{name_a}_2", allow_plasticity=False)
        v1 = t1.sim_result.spike_counts[graph.populations.visual_kcs].astype(np.float64)
        v2 = t2.sim_result.spike_counts[graph.populations.visual_kcs].astype(np.float64)
        same_sims.append(_cosine_similarity(v1, v2))

    pairs = [
        ("top_bright", "bottom_bright"),
        ("left_bright", "right_bright"),
        ("top_bright", "left_bright"),
        ("bottom_bright", "right_bright"),
    ]
    for a, b in pairs:
        va = np.asarray(exp_a_eval[a]["mean_visual_kc_vector"], dtype=np.float64)
        vb = np.asarray(exp_a_eval[b]["mean_visual_kc_vector"], dtype=np.float64)
        diff_sims.append(_cosine_similarity(va, vb))

    exp_b_matching = {
        "mean_same_image_kc_cosine": round(float(np.mean(same_sims)), 4),
        "mean_diff_image_kc_cosine": round(float(np.mean(diff_sims)), 4),
        "separation_margin": round(float(np.mean(same_sims) - np.mean(diff_sims)), 4),
    }
    print(
        f"  Visual KC cosine similarity: same-image={exp_b_matching['mean_same_image_kc_cosine']:.3f} "
        f"vs diff-image={exp_b_matching['mean_diff_image_kc_cosine']:.3f}"
    )

    print("=== 4. Experiment C (Dopamine-Gated Associative Learning + No-Dopamine Control) ===")
    cond_log = save_dir / "experiment_c_conditioning.jsonl"
    if cond_log.exists():
        cond_log.unlink()

    trained_brain = BrainInterface(
        graph=graph,
        plasticity_params=plasticity_cfg,
        seed=202,
        log_path=cond_log,
    )
    control_brain = BrainInterface(
        graph=graph,
        plasticity_params=plasticity_cfg,
        seed=202,
    )

    pair_patterns = {"top_bright": patterns["top_bright"], "bottom_bright": patterns["bottom_bright"]}
    pre_trained = evaluate_visual_patterns(trained_brain, pair_patterns, n_repeats=4, duration_ms=200.0)
    pre_control = evaluate_visual_patterns(control_brain, pair_patterns, n_repeats=4, duration_ms=200.0)

    train_hist = train_associative_discrimination(
        trained_brain,
        rewarded_label="top_bright",
        rewarded_image=patterns["top_bright"],
        punished_label="bottom_bright",
        punished_image=patterns["bottom_bright"],
        n_trials=8,
        deliver_dopamine=True,
    )
    control_hist = train_associative_discrimination(
        control_brain,
        rewarded_label="top_bright",
        rewarded_image=patterns["top_bright"],
        punished_label="bottom_bright",
        punished_image=patterns["bottom_bright"],
        n_trials=8,
        deliver_dopamine=False,
    )

    post_trained = evaluate_visual_patterns(trained_brain, pair_patterns, n_repeats=4, duration_ms=200.0)
    post_control = evaluate_visual_patterns(control_brain, pair_patterns, n_repeats=4, duration_ms=200.0)

    trained_pre_gap = pre_trained["top_bright"]["mean_valence_index"] - pre_trained["bottom_bright"]["mean_valence_index"]
    trained_post_gap = post_trained["top_bright"]["mean_valence_index"] - post_trained["bottom_bright"]["mean_valence_index"]
    control_pre_gap = pre_control["top_bright"]["mean_valence_index"] - pre_control["bottom_bright"]["mean_valence_index"]
    control_post_gap = post_control["top_bright"]["mean_valence_index"] - post_control["bottom_bright"]["mean_valence_index"]

    plastic_eff = trained_brain.engine.state.synaptic_efficacy[graph.plastic_edge_mask]
    n_depressed = int(np.sum(plastic_eff < 0.99))

    print(
        f"  Trained Valence (rewarded vs punished): "
        f"BEFORE {pre_trained['top_bright']['mean_valence_index']:+.3f} vs {pre_trained['bottom_bright']['mean_valence_index']:+.3f} (gap={trained_pre_gap:+.3f}) -> "
        f"AFTER {post_trained['top_bright']['mean_valence_index']:+.3f} vs {post_trained['bottom_bright']['mean_valence_index']:+.3f} (gap={trained_post_gap:+.3f})"
    )
    print(
        f"  Control (NO dopamine): "
        f"BEFORE gap={control_pre_gap:+.3f} -> AFTER gap={control_post_gap:+.3f} | "
        f"depressed KC->MBON synapses in trained={n_depressed:,}"
    )

    print("=== 5. Experiment D (Persistent Biological Memory & Shutdown/Restart Recovery) ===")
    ckpt_name = "flywire_v783_visual_mb_trained"
    npz_path, meta_path = trained_brain.save_memory(
        checkpoint_name=ckpt_name,
        metadata={"experiment": "Experiment C+D", "rewarded": "top_bright", "punished": "bottom_bright"},
    )
    # Create a brand-new BrainInterface (simulating full process shutdown + restart)
    restarted_brain = BrainInterface(graph=graph, plasticity_params=plasticity_cfg, seed=555)
    naive_restart_eval = evaluate_visual_patterns(restarted_brain, pair_patterns, n_repeats=3, duration_ms=200.0)
    restarted_brain.load_memory(ckpt_name)
    restored_eval = evaluate_visual_patterns(restarted_brain, pair_patterns, n_repeats=4, duration_ms=200.0)
    restored_gap = restored_eval["top_bright"]["mean_valence_index"] - restored_eval["bottom_bright"]["mean_valence_index"]
    efficacy_max_diff = float(
        np.max(np.abs(trained_brain.engine.state.synaptic_efficacy - restarted_brain.engine.state.synaptic_efficacy))
    )
    print(
        f"  Restored Valence gap={restored_gap:+.3f} (vs naive restart gap="
        f"{naive_restart_eval['top_bright']['mean_valence_index'] - naive_restart_eval['bottom_bright']['mean_valence_index']:+.3f}), "
        f"synaptic efficacy max diff={efficacy_max_diff:.2e}"
    )

    print("=== 6. Experiment G (Generalization to Unseen Noisy Variants) ===")
    rng = np.random.default_rng(777)
    noisy_top = np.clip(patterns["top_bright"] + rng.normal(0.0, 0.20, size=patterns["top_bright"].shape), 0.0, 1.0)
    noisy_bot = np.clip(patterns["bottom_bright"] + rng.normal(0.0, 0.20, size=patterns["bottom_bright"].shape), 0.0, 1.0)
    gen_eval = evaluate_visual_patterns(
        restarted_brain,
        {"noisy_top_bright": noisy_top, "noisy_bottom_bright": noisy_bot},
        n_repeats=4,
        duration_ms=200.0,
    )
    gen_gap = gen_eval["noisy_top_bright"]["mean_valence_index"] - gen_eval["noisy_bottom_bright"]["mean_valence_index"]
    print(
        f"  Unseen noisy variants: noisy_top={gen_eval['noisy_top_bright']['mean_valence_index']:+.3f} "
        f"vs noisy_bottom={gen_eval['noisy_bottom_bright']['mean_valence_index']:+.3f} (gap={gen_gap:+.3f})"
    )

    print("=== 7. Experiment E (Closed-Loop Visual Pattern Choice Game) ===")
    game_brain = BrainInterface(graph=graph, plasticity_params=plasticity_cfg, seed=303)
    game = PatternChoiceGame(
        brain=game_brain,
        good_label="left_bright",
        good_pattern=patterns["left_bright"],
        bad_label="right_bright",
        bad_pattern=patterns["right_bright"],
        seed=303,
    )
    game_rounds = game.play_rounds(n_rounds=16, teach=True)
    game_summary = game.summarize_rounds(game_rounds)
    print(
        f"  Game accuracy: 1st half={game_summary['first_half_accuracy']*100:.1f}% -> "
        f"2nd half={game_summary['second_half_accuracy']*100:.1f}% "
        f"(overall={game_summary['overall_accuracy']*100:.1f}%)"
    )

    print("=== 8. Experiment F (Spatial Rule Learning & Transfer to Unseen Exemplars) ===")
    from digital_drosophila.experiments.rule_learning import run_rule_learning_experiment

    rule_brain = BrainInterface(graph=graph, plasticity_params=plasticity_cfg, seed=404)
    exp_f_rule = run_rule_learning_experiment(rule_brain, n_epochs=2, seed=404)
    print(
        f"  Rule transfer gap on unseen exemplars: BEFORE={exp_f_rule['unseen_rule_gap_before']:+.3f} -> "
        f"AFTER={exp_f_rule['unseen_rule_gap_after']:+.3f} (gain={exp_f_rule['rule_transfer_gain']:+.3f})"
    )

    # Strip large KC vectors from compact JSON summary while keeping all scalar metrics
    def _compact(ev: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {
            k: {fk: fv for fk, fv in v.items() if fk != "mean_visual_kc_vector"}
            for k, v in ev.items()
        }

    summary = {
        "validation_passed": validation["passed"],
        "connectome_summary": graph.summary(),
        "brian2_cross_validation": xval,
        "experiment_a_visual_discrimination": _compact(exp_a_eval),
        "experiment_b_image_matching": exp_b_matching,
        "experiment_c_associative_learning": {
            "trained_before": _compact(pre_trained),
            "trained_after": _compact(post_trained),
            "trained_valence_gap_before": round(trained_pre_gap, 4),
            "trained_valence_gap_after": round(trained_post_gap, 4),
            "trained_learning_shift": round(trained_post_gap - trained_pre_gap, 4),
            "control_before": _compact(pre_control),
            "control_after": _compact(post_control),
            "control_valence_gap_before": round(control_pre_gap, 4),
            "control_valence_gap_after": round(control_post_gap, 4),
            "control_learning_shift": round(control_post_gap - control_pre_gap, 4),
            "n_depressed_kc_mbon_synapses": n_depressed,
            "mean_plastic_efficacy_after": round(float(np.mean(plastic_eff)), 5),
            "min_plastic_efficacy_after": round(float(np.min(plastic_eff)), 5),
            "training_history": [asdict(r) for r in train_hist],
            "control_history": [asdict(r) for r in control_hist],
        },
        "experiment_d_persistent_memory": {
            "checkpoint_npz": str(npz_path),
            "checkpoint_meta": str(meta_path),
            "naive_restart_before_load": _compact(naive_restart_eval),
            "restored_after_load": _compact(restored_eval),
            "restored_valence_gap": round(restored_gap, 4),
            "synaptic_efficacy_exact_max_diff": efficacy_max_diff,
        },
        "experiment_e_pattern_choice_game": {
            "summary": game_summary,
            "rounds": [asdict(r) for r in game_rounds],
        },
        "experiment_f_rule_learning": exp_f_rule,
        "experiment_g_generalization": {
            "noisy_eval": _compact(gen_eval),
            "noisy_valence_gap": round(gen_gap, 4),
        },
    }

    out_json = save_dir / "benchmark_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark results to {out_json}")
    return summary


if __name__ == "__main__":
    run_all_benchmarks()

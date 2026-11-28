"""Milestone 5 Benchmark Suite: Real FlyWire v783 Downstream Central-Brain Circuit,
"FlySpeak" Human-to-Fruit-Fly-Brain Two-Way Protocol & Closed-Loop Multimodal Choice Game.

Experiments
-----------
- **Experiment K (5-Layer Real FlyWire v783 Connectome Propagation & Causal Plasticity):**
  Validates the ~19,655-neuron real FlyWire v783 brain (12,965-neuron Graded Optic Lobe +
  8,882-neuron Spiking Bilateral Optic-MB + Downstream Central-Brain SMP/CRE/LAL/LH/FB/SIP/DN),
  verifies end-to-end 5-layer spike propagation for both FlySpeak text and multimodal visual+text,
  and proves causally that strictly local KC->MBON dopaminergic plasticity alters downstream
  Central-Brain decision firing rates.

- **Experiment I ("FlySpeak" Human-Language Concept Learning, Zero-Shot Compositional Phrases,
  Novelty Detection, SHA-256 Reload, Selective Semantic Reversal & Strict No-DA Control):**
  1. Teach 8 human words (4 positive via real PAM: ``honey, nectar, berry, safe``; 4 negative
     via real PPL1: ``fire, poison, spider, danger``).
  2. Evaluate 8-word recall strictly from **downstream Central-Brain (SMP/CRE/LAL/FB/SIP/DN)**
     spike trains (N=16 probes), verifying strong upstream MBON <-> downstream Central-Brain
     causal concordance.
  3. Test **zero-shot unseen compositional phrases** (N=12 unseen 2-3 word human phrases +
     2 conflicting ambivalent phrases) never presented during training.
  4. Test **novelty vs. familiarity** on 4 completely untaught novel words.
  5. Verify **SHA-256 checkpoint reload on fresh RNG seed 777**.
  6. Perform **selective mid-session semantic reversal** (flipping ``"berry"`` positive ->
     negative via PPL1 + Handler 2019 backward Dop1R2 priming while preserving unrelated concepts).
  7. Run **Strict No-DA Negative Control** (identical exposures, zero dopamine) with Fisher's
     exact test.

- **Experiment J (Closed-Loop Multimodal Contextual Choice Game + Mid-Game Rule Reversal):**
  Runs ``MultimodalContextualChoiceGame`` across the ~19,655-neuron real FlyWire brain combining
  BOTH 2D visual patterns (Graded Optic Lobe) AND human cue words (85 real ALPN glomeruli),
  tracking online acquisition (Phase 1), mid-game rule reversal (Phase 2 re-adaptation), and
  Strict No-DA negative control.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, fisher_exact

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.communication.flyspeak import FlySpeakBrainSession
from digital_drosophila.connectome.central_brain import (
    CentralBrainCircuit,
    extract_bilateral_central_brain_circuit,
    validate_central_brain_circuit,
)
from digital_drosophila.experiments.run_benchmarks import RESULTS_DIR
from digital_drosophila.games.central_brain_games import (
    MultimodalContextualChoiceGame,
    default_multimodal_deck,
)
from digital_drosophila.memory.persistence import DEFAULT_CHECKPOINT_DIR
from digital_drosophila.sensory_encoding.visual_encoder import make_benchmark_patterns

POSITIVE_WORDS = ("honey", "nectar", "berry", "safe")
NEGATIVE_WORDS = ("fire", "poison", "spider", "danger")

ZERO_SHOT_POS_PHRASES = (
    "safe berry",
    "honey nectar",
    "is safe honey?",
    "berry nectar",
    "is nectar safe?",
    "honey berry",
)
ZERO_SHOT_NEG_PHRASES = (
    "poison spider",
    "fire danger",
    "is spider danger?",
    "fire poison",
    "poison danger",
    "fire spider",
)
CONFLICTING_PHRASES = (
    "fire honey",
    "poison berry",
)
NOVEL_UNTAUGHT_WORDS = ("granite", "compass", "velvet", "quartz")


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _binary_stats(n_correct: int, n_total: int, chance: float = 0.5) -> dict[str, Any]:
    acc = n_correct / max(1, n_total)
    p_val = float(binomtest(n_correct, max(1, n_total), p=chance, alternative="greater").pvalue)
    return {
        "n_correct": int(n_correct),
        "n_total": int(n_total),
        "accuracy": round(acc, 4),
        "wilson_95_ci": _wilson_ci(n_correct, n_total),
        "binomial_p_vs_chance": p_val,
    }


def _make_session(
    circuit: CentralBrainCircuit,
    enable_graded_optic: bool,
    seed: int = 42,
) -> FlySpeakBrainSession:
    return FlySpeakBrainSession(
        circuit=circuit,
        enable_graded_optic=enable_graded_optic,
        seed=seed,
    )


def run_experiment_k_propagation(circuit: CentralBrainCircuit) -> dict[str, Any]:
    """Experiment K: 5-Layer Real FlyWire v783 Propagation & Causal MBON->Central-Brain Proof."""
    val_report = validate_central_brain_circuit(circuit)
    sess = _make_session(circuit, enable_graded_optic=True, seed=42)
    base = sess.calibrate_baseline()

    # Probe 1: Pure FlySpeak text propagation across all 5 brain layers
    text_turn = sess.ask_text("honey")
    # Probe 2: Simultaneous Multimodal (Graded Optic Lobe + FlySpeak ALPNs) propagation
    mm_turn = sess.ask_multimodal(
        text="honey",
        image=make_benchmark_patterns(size=16)["top_bright"],
        visual_label="top_bright",
    )

    # Causal plasticity check: teach "honey" (PAM reward) vs "fire" (PPL1 punishment)
    pre_honey = sess.ask_text("honey").response
    pre_fire = sess.ask_text("fire").response
    for _ in range(4):
        sess.teach_text("honey", valence="reward", backward_prime_ms=30.0)
        sess.teach_text("fire", valence="punishment", backward_prime_ms=30.0)
    post_honey = sess.ask_text("honey").response
    post_fire = sess.ask_text("fire").response

    pre_gap_cb = pre_honey.cb_valence_index - pre_fire.cb_valence_index
    post_gap_cb = post_honey.cb_valence_index - post_fire.cb_valence_index
    post_gap_mb = post_honey.mbon_valence_index - post_fire.mbon_valence_index

    return {
        "validation": val_report,
        "total_unique_real_flywire_neurons": sess.total_unique_neurons,
        "graded_optic_neurons": int(sess.visual_encoder.optic_graph.n_neurons) if sess.visual_encoder else 0,
        "spiking_central_brain_neurons": int(circuit.graph.n_neurons),
        "baseline_hz": {
            "cb_approach": round(base.cb_approach_hz, 3),
            "cb_avoidance": round(base.cb_avoidance_hz, 3),
            "mbon_approach": round(base.mbon_approach_hz, 3),
            "mbon_avoidance": round(base.mbon_avoidance_hz, 3),
        },
        "text_5layer_spikes": text_turn.response.region_spikes,
        "text_5layer_active": text_turn.response.region_active_neurons,
        "multimodal_5layer_spikes": mm_turn.response.region_spikes,
        "multimodal_5layer_active": mm_turn.response.region_active_neurons,
        "causal_plasticity_proof": {
            "pre_honey_cb_v": round(pre_honey.cb_valence_index, 4),
            "pre_fire_cb_v": round(pre_fire.cb_valence_index, 4),
            "pre_cb_gap": round(pre_gap_cb, 4),
            "post_honey_cb_v": round(post_honey.cb_valence_index, 4),
            "post_fire_cb_v": round(post_fire.cb_valence_index, 4),
            "post_cb_gap": round(post_gap_cb, 4),
            "post_mbon_gap": round(post_gap_mb, 4),
            "downstream_causal_gain": round(post_gap_cb - pre_gap_cb, 4),
            "post_honey_reply": post_honey.brain_reply,
            "post_fire_reply": post_fire.brain_reply,
        },
    }


def _evaluate_word_set(
    sess: FlySpeakBrainSession,
    pos_items: tuple[str, ...],
    neg_items: tuple[str, ...],
    repeats: int = 2,
) -> dict[str, Any]:
    records = []
    cb_correct = 0
    mb_correct = 0
    cb_vals_all, mb_vals_all = [], []
    pos_cb_vals, neg_cb_vals = [], []

    for label, items, expected in (("positive", pos_items, "approach"), ("negative", neg_items, "avoid")):
        for phrase in items:
            phrase_cb, phrase_mb = [], []
            last_resp = None
            for _ in range(repeats):
                t = sess.ask_text(phrase)
                r = t.response
                last_resp = r
                phrase_cb.append(r.cb_valence_index)
                phrase_mb.append(r.mbon_valence_index)
                cb_vals_all.append(r.cb_valence_index)
                mb_vals_all.append(r.mbon_valence_index)
                if expected == "approach":
                    pos_cb_vals.append(r.cb_valence_index)
                    if r.cb_valence_index > 0.0:
                        cb_correct += 1
                    if r.mbon_valence_index > 0.0:
                        mb_correct += 1
                else:
                    neg_cb_vals.append(r.cb_valence_index)
                    if r.cb_valence_index < 0.0:
                        cb_correct += 1
                    if r.mbon_valence_index < 0.0:
                        mb_correct += 1

            records.append(
                {
                    "text": phrase,
                    "expected": label,
                    "mean_cb_valence": round(float(np.mean(phrase_cb)), 4),
                    "mean_mbon_valence": round(float(np.mean(phrase_mb)), 4),
                    "decision": last_resp.decision if last_resp else "UNCERTAIN / NOVEL",
                    "familiarity_state": last_resp.familiarity_state if last_resp else "NOVEL",
                    "confidence": round(last_resp.confidence, 3) if last_resp else 0.0,
                    "brain_reply": last_resp.brain_reply if last_resp else "",
                }
            )

    n_total = (len(pos_items) + len(neg_items)) * repeats
    r_corr = (
        float(np.corrcoef(cb_vals_all, mb_vals_all)[0, 1])
        if len(cb_vals_all) >= 2 and np.std(cb_vals_all) > 1e-9 and np.std(mb_vals_all) > 1e-9
        else 0.0
    )
    return {
        "cb_stats": _binary_stats(cb_correct, n_total, chance=0.5),
        "mbon_stats": _binary_stats(mb_correct, n_total, chance=0.5),
        "mean_pos_cb_valence": round(float(np.mean(pos_cb_vals)), 4),
        "mean_neg_cb_valence": round(float(np.mean(neg_cb_vals)), 4),
        "cb_valence_separation": round(float(np.mean(pos_cb_vals) - np.mean(neg_cb_vals)), 4),
        "mbon_to_cb_pearson_r": round(r_corr, 4),
        "per_item": records,
    }


def run_experiment_i_flyspeak(circuit: CentralBrainCircuit) -> dict[str, Any]:
    """Experiment I: FlySpeak Human Concept Learning, Zero-Shot Phrases, Reversal, Reload & No-DA Control."""
    # 1. Trained Biological Brain
    sess = _make_session(circuit, enable_graded_optic=False, seed=42)
    sess.calibrate_baseline()

    naive_words = _evaluate_word_set(sess, POSITIVE_WORDS, NEGATIVE_WORDS, repeats=1)

    # Teach 8 human concepts (4 interleaved epochs via real PAM / PPL1 + Handler 2019 Dop1R1/Dop1R2)
    for epoch in range(4):
        pairs = list(zip(POSITIVE_WORDS, NEGATIVE_WORDS))
        if epoch % 2 == 1:
            pairs = list(reversed(pairs))
        for pw, nw in pairs:
            sess.teach_text(pw, valence="reward", backward_prime_ms=30.0)
            sess.teach_text(nw, valence="punishment", backward_prime_ms=30.0)

    trained_words = _evaluate_word_set(sess, POSITIVE_WORDS, NEGATIVE_WORDS, repeats=2)
    zero_shot_phrases = _evaluate_word_set(sess, ZERO_SHOT_POS_PHRASES, ZERO_SHOT_NEG_PHRASES, repeats=1)

    # Conflicting / ambivalent unseen phrases
    conflict_records = []
    for ph in CONFLICTING_PHRASES:
        r = sess.ask_text(ph).response
        conflict_records.append(
            {
                "text": ph,
                "cb_valence": round(r.cb_valence_index, 4),
                "mbon_valence": round(r.mbon_valence_index, 4),
                "decision": r.decision,
                "brain_reply": r.brain_reply,
            }
        )

    # Novelty vs Familiarity detection on 4 completely untaught novel words
    novel_records = []
    for nw in NOVEL_UNTAUGHT_WORDS:
        r = sess.ask_text(nw).response
        novel_records.append(
            {
                "text": nw,
                "cb_valence": round(r.cb_valence_index, 4),
                "abs_cb_valence": round(abs(r.cb_valence_index), 4),
                "familiarity_state": r.familiarity_state,
                "familiarity_score": round(r.familiarity_score, 4),
            }
        )
    mean_taught_abs_v = float(np.mean([abs(it["mean_cb_valence"]) for it in trained_words["per_item"]]))
    mean_novel_abs_v = float(np.mean([it["abs_cb_valence"] for it in novel_records]))

    # SHA-256 Checkpoint Persistence & Fresh-Seed (777) Reload Verification
    ckpt_name = "milestone5_flyspeak_concepts"
    sess.save_memory(ckpt_name, checkpoint_dir=DEFAULT_CHECKPOINT_DIR, metadata={"experiment": "Exp_I_FlySpeak"})
    reloaded = _make_session(circuit, enable_graded_optic=False, seed=777)
    reloaded.load_memory(ckpt_name, checkpoint_dir=DEFAULT_CHECKPOINT_DIR)
    reloaded_words = _evaluate_word_set(reloaded, POSITIVE_WORDS, NEGATIVE_WORDS, repeats=2)
    reloaded_phrases = _evaluate_word_set(reloaded, ZERO_SHOT_POS_PHRASES, ZERO_SHOT_NEG_PHRASES, repeats=1)

    # Selective Mid-Session Semantic Reversal: flip "berry" from Positive -> Negative
    # while checking that unrelated concepts ("honey", "safe", "fire", "poison") stay intact!
    pre_rev_berry = sess.ask_text("berry").response.cb_valence_index
    pre_rev_honey = sess.ask_text("honey").response.cb_valence_index
    pre_rev_fire = sess.ask_text("fire").response.cb_valence_index

    for _ in range(5):
        sess.teach_text("berry", valence="punishment", backward_prime_ms=60.0)
        # Brief reminder of one positive anchor to mirror natural interactive teaching
        sess.teach_text("honey", valence="reward")

    post_rev_berry = sess.ask_text("berry").response.cb_valence_index
    post_rev_honey = sess.ask_text("honey").response.cb_valence_index
    post_rev_safe = sess.ask_text("safe").response.cb_valence_index
    post_rev_fire = sess.ask_text("fire").response.cb_valence_index
    post_rev_poison = sess.ask_text("poison").response.cb_valence_index

    # 2. Strict No-DA Negative Control (identical 4-epoch exposures, zero dopamine)
    ctrl = _make_session(circuit, enable_graded_optic=False, seed=42)
    ctrl.calibrate_baseline()
    for epoch in range(4):
        pairs = list(zip(POSITIVE_WORDS, NEGATIVE_WORDS))
        if epoch % 2 == 1:
            pairs = list(reversed(pairs))
        for pw, nw in pairs:
            ctrl.teach_text(pw, valence="reward", deliver_dopamine=False)
            ctrl.teach_text(nw, valence="punishment", deliver_dopamine=False)

    noda_words = _evaluate_word_set(ctrl, POSITIVE_WORDS, NEGATIVE_WORDS, repeats=2)
    noda_phrases = _evaluate_word_set(ctrl, ZERO_SHOT_POS_PHRASES, ZERO_SHOT_NEG_PHRASES, repeats=1)

    # Fisher's exact tests: Trained vs. Strict No-DA Control (both Central-Brain and MBON)
    tw = trained_words["cb_stats"]
    nw_s = noda_words["cb_stats"]
    _, p_fisher_words = fisher_exact(
        [[tw["n_correct"], tw["n_total"] - tw["n_correct"]], [nw_s["n_correct"], nw_s["n_total"] - nw_s["n_correct"]]],
        alternative="greater",
    )
    tp = zero_shot_phrases["cb_stats"]
    np_s = noda_phrases["cb_stats"]
    _, p_fisher_phrases = fisher_exact(
        [[tp["n_correct"], tp["n_total"] - tp["n_correct"]], [np_s["n_correct"], np_s["n_total"] - np_s["n_correct"]]],
        alternative="greater",
    )
    tw_m = trained_words["mbon_stats"]
    nw_m = noda_words["mbon_stats"]
    _, p_fisher_words_mbon = fisher_exact(
        [[tw_m["n_correct"], tw_m["n_total"] - tw_m["n_correct"]], [nw_m["n_correct"], nw_m["n_total"] - nw_m["n_correct"]]],
        alternative="greater",
    )
    tp_m = zero_shot_phrases["mbon_stats"]
    np_m = noda_phrases["mbon_stats"]
    _, p_fisher_phrases_mbon = fisher_exact(
        [[tp_m["n_correct"], tp_m["n_total"] - tp_m["n_correct"]], [np_m["n_correct"], np_m["n_total"] - np_m["n_correct"]]],
        alternative="greater",
    )

    return {
        "vocabulary": {"positive": list(POSITIVE_WORDS), "negative": list(NEGATIVE_WORDS)},
        "naive_before_training": naive_words,
        "trained_vocabulary_recall": trained_words,
        "zero_shot_unseen_phrases": zero_shot_phrases,
        "conflicting_phrases": conflict_records,
        "novelty_detection": {
            "mean_taught_abs_cb_valence": round(mean_taught_abs_v, 4),
            "mean_novel_abs_cb_valence": round(mean_novel_abs_v, 4),
            "familiarity_contrast_ratio": round(mean_taught_abs_v / max(1e-4, mean_novel_abs_v), 3),
            "novel_words": novel_records,
        },
        "checkpoint_reload_fresh_seed_777": {
            "checkpoint_name": ckpt_name,
            "vocabulary_recall": reloaded_words["cb_stats"],
            "vocabulary_recall_mbon": reloaded_words["mbon_stats"],
            "zero_shot_phrases": reloaded_phrases["cb_stats"],
            "zero_shot_phrases_mbon": reloaded_phrases["mbon_stats"],
        },
        "selective_semantic_reversal": {
            "target_word": "berry",
            "pre_berry_cb_v": round(pre_rev_berry, 4),
            "post_berry_cb_v": round(post_rev_berry, 4),
            "berry_valence_shift": round(post_rev_berry - pre_rev_berry, 4),
            "berry_flipped_sign": bool(pre_rev_berry > 0.0 and post_rev_berry < 0.0),
            "preserved_honey_cb_v": round(post_rev_honey, 4),
            "preserved_safe_cb_v": round(post_rev_safe, 4),
            "preserved_fire_cb_v": round(post_rev_fire, 4),
            "preserved_poison_cb_v": round(post_rev_poison, 4),
            "pre_honey_cb_v": round(pre_rev_honey, 4),
            "pre_fire_cb_v": round(pre_rev_fire, 4),
        },
        "strict_no_da_control": {
            "vocabulary_recall": noda_words,
            "zero_shot_phrases": noda_phrases,
        },
        "fisher_exact_trained_vs_noda": {
            "vocabulary_recall_p": float(p_fisher_words),
            "zero_shot_phrases_p": float(p_fisher_phrases),
            "vocabulary_recall_mbon_p": float(p_fisher_words_mbon),
            "zero_shot_phrases_mbon_p": float(p_fisher_phrases_mbon),
        },
    }


def _run_game_protocol(
    circuit: CentralBrainCircuit,
    deliver_dopamine: bool,
    n_phase1: int = 20,
    n_phase2: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    sess = _make_session(circuit, enable_graded_optic=True, seed=seed)
    sess.calibrate_baseline()
    game = MultimodalContextualChoiceGame(
        session=sess,
        deck=default_multimodal_deck(size=16),
        deliver_dopamine=deliver_dopamine,
        seed=101,
        use_visual=True,
        backward_prime_on_error_ms=60.0,
    )

    for _ in range(n_phase1):
        game.play_round(stimulus_ms=180.0, reinforcement_ms=140.0, learn_from_outcome=True)

    game.flip_rules()

    for _ in range(n_phase2):
        game.play_round(stimulus_ms=180.0, reinforcement_ms=140.0, learn_from_outcome=True)

    hist = game.history
    p1 = hist[:n_phase1]
    p2 = hist[n_phase1:]
    p1_early = p1[: n_phase1 // 2]
    p1_late = p1[n_phase1 // 2 :]
    p2_early = p2[: min(6, len(p2))]
    p2_late = p2[min(6, len(p2)) :]

    # Compute 5-round rolling accuracy trajectory for clean visualization
    correct_arr = [1 if r.correct else 0 for r in hist]
    block_size = 5
    blocks = []
    for b_start in range(0, len(correct_arr), block_size):
        chunk = correct_arr[b_start : b_start + block_size]
        blocks.append(
            {
                "block": f"R{b_start+1}-{b_start+len(chunk)}",
                "rules_flipped": bool(hist[b_start].rules_flipped),
                "n_correct": int(sum(chunk)),
                "n_total": int(len(chunk)),
                "accuracy": round(sum(chunk) / max(1, len(chunk)), 4),
            }
        )

    return {
        "total_unique_neurons": sess.total_unique_neurons,
        "deliver_dopamine": deliver_dopamine,
        "overall": _binary_stats(sum(correct_arr), len(correct_arr), chance=0.5),
        "phase1_initial": _binary_stats(sum(r.correct for r in p1), len(p1), chance=0.5),
        "phase1_early": _binary_stats(sum(r.correct for r in p1_early), len(p1_early), chance=0.5),
        "phase1_late": _binary_stats(sum(r.correct for r in p1_late), len(p1_late), chance=0.5),
        "phase2_reversed": _binary_stats(sum(r.correct for r in p2), len(p2), chance=0.5),
        "phase2_immediate_post_flip": _binary_stats(sum(r.correct for r in p2_early), len(p2_early), chance=0.5),
        "phase2_adapted": _binary_stats(sum(r.correct for r in p2_late), len(p2_late), chance=0.5),
        "blocks_5round": blocks,
        "rounds": [r.to_dict() for r in hist],
    }


def run_experiment_j_multimodal_game(circuit: CentralBrainCircuit) -> dict[str, Any]:
    """Experiment J: Closed-Loop Multimodal Choice Game + Rule Reversal vs Strict No-DA Control."""
    trained = _run_game_protocol(circuit, deliver_dopamine=True, n_phase1=20, n_phase2=20, seed=42)
    noda = _run_game_protocol(circuit, deliver_dopamine=False, n_phase1=20, n_phase2=20, seed=42)

    t_all = trained["overall"]
    n_all = noda["overall"]
    _, p_overall = fisher_exact(
        [[t_all["n_correct"], t_all["n_total"] - t_all["n_correct"]], [n_all["n_correct"], n_all["n_total"] - n_all["n_correct"]]],
        alternative="greater",
    )

    # Compare late Phase 1 + adapted Phase 2 combined (post-acquisition skill) vs No-DA
    t_skill_k = trained["phase1_late"]["n_correct"] + trained["phase2_adapted"]["n_correct"]
    t_skill_n = trained["phase1_late"]["n_total"] + trained["phase2_adapted"]["n_total"]
    n_skill_k = noda["phase1_late"]["n_correct"] + noda["phase2_adapted"]["n_correct"]
    n_skill_n = noda["phase1_late"]["n_total"] + noda["phase2_adapted"]["n_total"]
    _, p_skill = fisher_exact(
        [[t_skill_k, t_skill_n - t_skill_k], [n_skill_k, n_skill_n - n_skill_k]],
        alternative="greater",
    )

    return {
        "trained_multimodal_game": trained,
        "strict_no_da_control": noda,
        "post_acquisition_skill_trained": _binary_stats(t_skill_k, t_skill_n, chance=0.5),
        "post_acquisition_skill_noda": _binary_stats(n_skill_k, n_skill_n, chance=0.5),
        "fisher_exact_overall_p": float(p_overall),
        "fisher_exact_post_acquisition_p": float(p_skill),
    }


def run_milestone5(output_path: Path | None = None) -> dict[str, Any]:
    """Execute complete Milestone 5 benchmark suite and persist JSON results."""
    t0 = time.perf_counter()
    print("[Milestone 5] Extracting real FlyWire v783 Bilateral Optic-MB + Downstream Central-Brain Circuit...")
    circuit = extract_bilateral_central_brain_circuit(min_mbon_synapses=35, use_cache=True)

    print("[Milestone 5] Running Experiment K (5-Layer Propagation & Causal MBON->Central-Brain Proof)...")
    exp_k = run_experiment_k_propagation(circuit)
    print(
        f"  Exp K: {exp_k['total_unique_real_flywire_neurons']:,} unique real FlyWire neurons | "
        f"Causal CB gap={exp_k['causal_plasticity_proof']['post_cb_gap']:+.3f} "
        f"(MBON gap={exp_k['causal_plasticity_proof']['post_mbon_gap']:+.3f})"
    )

    print("[Milestone 5] Running Experiment I (FlySpeak Human-Language Concepts, Zero-Shot Phrases, Reversal & No-DA)...")
    exp_i = run_experiment_i_flyspeak(circuit)
    print(
        f"  Exp I: Recall={exp_i['trained_vocabulary_recall']['cb_stats']['accuracy']*100:.1f}% "
        f"(No-DA={exp_i['strict_no_da_control']['vocabulary_recall']['cb_stats']['accuracy']*100:.1f}%) | "
        f"Zero-Shot Phrases={exp_i['zero_shot_unseen_phrases']['cb_stats']['accuracy']*100:.1f}% "
        f"(No-DA={exp_i['strict_no_da_control']['zero_shot_phrases']['cb_stats']['accuracy']*100:.1f}%) | "
        f"Reload Seed 777={exp_i['checkpoint_reload_fresh_seed_777']['vocabulary_recall']['accuracy']*100:.1f}% | "
        f"Berry Reversal Flipped={exp_i['selective_semantic_reversal']['berry_flipped_sign']}"
    )

    print("[Milestone 5] Running Experiment J (Closed-Loop Multimodal Contextual Choice Game + Rule Flip)...")
    exp_j = run_experiment_j_multimodal_game(circuit)
    print(
        f"  Exp J: Overall={exp_j['trained_multimodal_game']['overall']['accuracy']*100:.1f}% "
        f"(No-DA={exp_j['strict_no_da_control']['overall']['accuracy']*100:.1f}%) | "
        f"Phase1 Late={exp_j['trained_multimodal_game']['phase1_late']['accuracy']*100:.1f}% -> "
        f"Phase2 Adapted={exp_j['trained_multimodal_game']['phase2_adapted']['accuracy']*100:.1f}% | "
        f"Post-Acq Skill={exp_j['post_acquisition_skill_trained']['accuracy']*100:.1f}% "
        f"(Fisher p={exp_j['fisher_exact_post_acquisition_p']:.4g})"
    )

    wall_s = round(time.perf_counter() - t0, 2)
    payload = {
        "milestone": "Milestone 5 — Downstream Central-Brain Circuit, FlySpeak & Closed-Loop Multimodal Game",
        "wall_time_s": wall_s,
        "central_brain_validation_passed": bool(exp_k["validation"]["valid"]),
        "experiment_k_propagation": exp_k,
        "experiment_i_flyspeak": exp_i,
        "experiment_j_multimodal_game": exp_j,
    }

    out = Path(output_path) if output_path is not None else RESULTS_DIR / "milestone5_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Milestone 5] Complete in {wall_s:.2f}s -> {out}")
    return payload


if __name__ == "__main__":
    run_milestone5()

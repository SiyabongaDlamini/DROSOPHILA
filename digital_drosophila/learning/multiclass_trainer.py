"""Multi-class biological visual pattern trainer across parallel real FlyWire MB compartments.

Uses strictly local three-factor dopamine-gated LTD driven by real FlyWire DAN subtypes
innervating anatomically disjoint Mushroom Body compartments (no backprop, no learned
external decoder weights).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from digital_drosophila.connectome.compartments import MBCompartment
from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.output_decoding.multiclass_decoder import MultiCompartmentMBONDecoder
from digital_drosophila.reinforcement.compartmental_dopamine import (
    CompartmentalReinforcementController,
)
from digital_drosophila.sensory_encoding.visual_encoder import RetinotopicVisualEncoder
from digital_drosophila.simulation.sparse_engine import SparseLIFEngine


def calibrate_compartment_baselines(
    engine: SparseLIFEngine,
    encoder: RetinotopicVisualEncoder,
    decoder: MultiCompartmentMBONDecoder,
    class_patterns: dict[str, np.ndarray],
    n_repeats: int = 2,
    duration_ms: float = 180.0,
) -> dict[str, float]:
    """Measure naive untrained mean firing rate per biological MB compartment across all stimuli."""
    accum: dict[str, list[float]] = {k: [] for k in decoder.class_to_compartment}
    for label, img in class_patterns.items():
        encoded = encoder.encode(img, label=label)
        for _ in range(n_repeats):
            engine.reset_fast_dynamics(clear_traces=True)
            res = engine.run(
                duration_ms=duration_ms,
                poisson_rates_hz=encoded.poisson_rate_map,
                enable_plasticity=False,
            )
            rates = decoder.measure_compartment_rates(res)
            for cls_name, r in rates.items():
                accum[cls_name].append(r)

    mean_rates = {k: float(np.mean(v)) if v else 1.0 for k, v in accum.items()}
    decoder.set_baseline_from_rates(mean_rates)
    return mean_rates


def evaluate_multiclass_visual(
    engine: SparseLIFEngine,
    encoder: RetinotopicVisualEncoder,
    decoder: MultiCompartmentMBONDecoder,
    class_patterns: dict[str, np.ndarray],
    n_repeats: int = 4,
    duration_ms: float = 180.0,
    n_fixations: int = 1,
) -> dict[str, Any]:
    """Evaluate multi-class biological visual recognition WITHOUT dopamine or plasticity.

    When ``n_fixations > 1``, raw biological MBON firing rates are averaged across
    ``n_fixations`` consecutive visual fixations (matching Drosophila visual decision
    integration windows of 300–600 ms) before strictly read-only compartment decoding.
    """
    classes = list(class_patterns.keys())
    cls_to_i = {c: i for i, c in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    per_class_correct: dict[str, list[bool]] = {c: [] for c in classes}
    mean_scores: dict[str, dict[str, float]] = {}

    for true_cls, img in class_patterns.items():
        encoded = encoder.encode(img, label=true_cls)
        score_accum: dict[str, list[float]] = {c: [] for c in classes}
        for _ in range(n_repeats):
            agg_rates = {c: 0.0 for c in decoder.class_to_compartment}
            for _fix in range(max(1, n_fixations)):
                engine.reset_fast_dynamics(clear_traces=True)
                res = engine.run(
                    duration_ms=duration_ms,
                    poisson_rates_hz=encoded.poisson_rate_map,
                    enable_plasticity=False,
                )
                r_c = decoder.measure_compartment_rates(res)
                for c in agg_rates:
                    agg_rates[c] += r_c[c] / max(1, n_fixations)
            pred = decoder.decode_from_rates(agg_rates)
            confusion[cls_to_i[true_cls], cls_to_i[pred.predicted_class]] += 1
            per_class_correct[true_cls].append(pred.predicted_class == true_cls)
            for c, s in pred.normalized_scores.items():
                if c in score_accum:
                    score_accum[c].append(s)
        mean_scores[true_cls] = {c: round(float(np.mean(v)), 4) for c, v in score_accum.items()}

    total_correct = int(np.trace(confusion))
    total_trials = int(np.sum(confusion))
    return {
        "classes": classes,
        "accuracy": round(total_correct / max(1, total_trials), 4),
        "total_correct": total_correct,
        "total_trials": total_trials,
        "per_class_accuracy": {
            c: round(float(np.mean(v)), 4) for c, v in per_class_correct.items()
        },
        "confusion_matrix": confusion.tolist(),
        "mean_normalized_compartment_scores": mean_scores,
    }


def evaluate_multiclass_dataset(
    engine: SparseLIFEngine,
    encoder: RetinotopicVisualEncoder,
    decoder: MultiCompartmentMBONDecoder,
    dataset_by_class: dict[str, list[np.ndarray]],
    duration_ms: float = 250.0,
    n_fixations: int = 2,
) -> dict[str, Any]:
    """Evaluate on distinct held-out multi-exemplar test images (e.g., unseen handwritten digits)."""
    classes = list(dataset_by_class.keys())
    cls_to_i = {c: i for i, c in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    per_class_correct: dict[str, list[bool]] = {c: [] for c in classes}

    for true_cls, imgs in dataset_by_class.items():
        for idx, img in enumerate(imgs):
            encoded = encoder.encode(img, label=f"{true_cls}_{idx}")
            agg_rates = {c: 0.0 for c in decoder.class_to_compartment}
            for _fix in range(max(1, n_fixations)):
                engine.reset_fast_dynamics(clear_traces=True)
                res = engine.run(
                    duration_ms=duration_ms,
                    poisson_rates_hz=encoded.poisson_rate_map,
                    enable_plasticity=False,
                )
                r_c = decoder.measure_compartment_rates(res)
                for c in agg_rates:
                    agg_rates[c] += r_c[c] / max(1, n_fixations)
            pred = decoder.decode_from_rates(agg_rates)
            confusion[cls_to_i[true_cls], cls_to_i[pred.predicted_class]] += 1
            per_class_correct[true_cls].append(pred.predicted_class == true_cls)

    total_correct = int(np.trace(confusion))
    total_trials = int(np.sum(confusion))
    return {
        "classes": classes,
        "accuracy": round(total_correct / max(1, total_trials), 4),
        "total_correct": total_correct,
        "total_trials": total_trials,
        "per_class_accuracy": {
            c: round(float(np.mean(v)), 4) for c, v in per_class_correct.items()
        },
        "confusion_matrix": confusion.tolist(),
    }


def train_multiclass_visual(
    engine: SparseLIFEngine,
    encoder: RetinotopicVisualEncoder,
    reinforcement: CompartmentalReinforcementController,
    class_patterns: dict[str, np.ndarray],
    n_epochs: int = 5,
    stimulus_ms: float = 180.0,
    reinforcement_ms: float = 150.0,
    deliver_dopamine: bool = True,
    mode: str = "familiarity",
) -> list[dict[str, Any]]:
    """Train K-class visual discrimination via real compartmental DAN bursts."""
    classes = list(class_patterns.keys())
    encoded_cache = {c: encoder.encode(img, label=c) for c, img in class_patterns.items()}
    history: list[dict[str, Any]] = []

    for epoch in range(1, n_epochs + 1):
        order = list(classes)
        if epoch % 2 == 0:
            order.reverse()
        epoch_delta = 0.0
        for cls_name in order:
            enc = encoded_cache[cls_name]
            engine.reset_fast_dynamics(clear_traces=True)
            # Phase 1: Present visual image -> activates sparse KCs -> builds eligibility traces
            engine.run(
                duration_ms=stimulus_ms,
                poisson_rates_hz=enc.poisson_rate_map,
                enable_plasticity=True,
            )
            # Phase 2: Deliver targeted dopaminergic signal to real DAN subtype(s)
            if deliver_dopamine:
                sig = (
                    reinforcement.create_familiarity_signal(target_class=cls_name, duration_ms=reinforcement_ms)
                    if mode == "familiarity"
                    else reinforcement.create_competitive_signal(target_class=cls_name, duration_ms=reinforcement_ms)
                )
                combined = dict(sig.poisson_rate_map)
                for k, v in enc.poisson_rate_map.items():
                    combined[k] = max(combined.get(k, 0.0), v)
                reinf_res = engine.run(
                    duration_ms=sig.duration_ms,
                    poisson_rates_hz=combined,
                    enable_plasticity=True,
                )
            else:
                reinf_res = engine.run(
                    duration_ms=reinforcement_ms,
                    poisson_rates_hz=enc.poisson_rate_map,
                    enable_plasticity=True,
                )
            epoch_delta += reinf_res.mean_efficacy_delta

        history.append({"epoch": epoch, "cumulative_mean_efficacy_delta": round(epoch_delta, 6)})
    return history


def train_multiclass_dataset(
    engine: SparseLIFEngine,
    encoder: RetinotopicVisualEncoder,
    reinforcement: CompartmentalReinforcementController,
    train_by_class: dict[str, list[np.ndarray]],
    n_epochs: int = 2,
    stimulus_ms: float = 160.0,
    reinforcement_ms: float = 140.0,
    deliver_dopamine: bool = True,
    mode: str = "familiarity",
) -> list[dict[str, Any]]:
    """Train K-class compartmental familiarity LTD over multi-exemplar real-world training sets."""
    classes = list(train_by_class.keys())
    encoded_by_cls = {
        c: [encoder.encode(img, label=f"{c}_tr{i}") for i, img in enumerate(imgs)]
        for c, imgs in train_by_class.items()
    }
    n_per_cls = min(len(v) for v in encoded_by_cls.values())
    history: list[dict[str, Any]] = []

    for epoch in range(1, n_epochs + 1):
        epoch_delta = 0.0
        for item_idx in range(n_per_cls):
            order = list(classes)
            if (epoch + item_idx) % 2 == 0:
                order.reverse()
            for cls_name in order:
                enc = encoded_by_cls[cls_name][item_idx]
                engine.reset_fast_dynamics(clear_traces=True)
                engine.run(
                    duration_ms=stimulus_ms,
                    poisson_rates_hz=enc.poisson_rate_map,
                    enable_plasticity=True,
                )
                if deliver_dopamine:
                    sig = (
                        reinforcement.create_familiarity_signal(target_class=cls_name, duration_ms=reinforcement_ms)
                        if mode == "familiarity"
                        else reinforcement.create_competitive_signal(target_class=cls_name, duration_ms=reinforcement_ms)
                    )
                    combined = dict(sig.poisson_rate_map)
                    for k, v in enc.poisson_rate_map.items():
                        combined[k] = max(combined.get(k, 0.0), v)
                    reinf_res = engine.run(
                        duration_ms=sig.duration_ms,
                        poisson_rates_hz=combined,
                        enable_plasticity=True,
                    )
                else:
                    reinf_res = engine.run(
                        duration_ms=reinforcement_ms,
                        poisson_rates_hz=enc.poisson_rate_map,
                        enable_plasticity=True,
                    )
                epoch_delta += reinf_res.mean_efficacy_delta
        history.append({"epoch": epoch, "cumulative_mean_efficacy_delta": round(epoch_delta, 6)})
    return history

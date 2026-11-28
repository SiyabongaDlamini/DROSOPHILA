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


def train_multiclass_dataset_bidirectional(
    engine: SparseLIFEngine,
    encoder: RetinotopicVisualEncoder,
    reinforcement: CompartmentalReinforcementController,
    train_by_class: dict[str, list[np.ndarray]],
    n_epochs: int = 3,
    pre_da_ms: float = 60.0,
    stimulus_ms: float = 160.0,
    reinforcement_ms: float = 120.0,
    deliver_dopamine: bool = True,
) -> list[dict[str, Any]]:
    """Train K-class compartmental discrimination using Handler et al. (Cell 2019) bidirectional timing:

    1. Backward US -> CS priming (``pre_da_ms``, zero visual input): non-target DANs (j != k)
       raise compartment dopamine before KC spikes arrive.
    2. Visual CS presentation (``stimulus_ms``, zero DAN drive): active KC(k) spikes arriving onto
       primed non-target compartments drive **Dop1R2 LTP** (potentiation of non-target MBONs) while
       building presynaptic KC eligibility traces.
    3. Forward CS -> US reinforcement (``reinforcement_ms``): target DAN (k) fires onto eligible
       KC(k) synapses to drive **Dop1R1 LTD** (familiarity depression of the target MBON).
    4. Cell-autonomous MBON synaptic homeostasis prevents single-compartment collapse under high KC overlap.
    """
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

                # Phase 1: Backward US->CS priming on non-target compartments (Dop1R2 LTP preparation)
                if deliver_dopamine and pre_da_ms > 0.0:
                    pre_sig = reinforcement.create_competitive_signal(
                        target_class=cls_name, duration_ms=pre_da_ms, intensity=0.85
                    )
                    engine.run(
                        duration_ms=pre_sig.duration_ms,
                        poisson_rates_hz=pre_sig.poisson_rate_map,
                        enable_plasticity=True,
                    )

                # Phase 2: Present CS visual stimulus (triggers Dop1R2 LTP on primed non-target MBONs
                # and builds presynaptic KC eligibility for forward Dop1R1 LTD)
                r_cs = engine.run(
                    duration_ms=stimulus_ms,
                    poisson_rates_hz=enc.poisson_rate_map,
                    enable_plasticity=True,
                )
                epoch_delta += r_cs.mean_efficacy_delta

                # Phase 3: Forward CS->US target DAN burst (triggers Dop1R1 LTD on target compartment)
                if deliver_dopamine:
                    fwd_sig = reinforcement.create_familiarity_signal(
                        target_class=cls_name, duration_ms=reinforcement_ms, intensity=1.0
                    )
                    combined = dict(fwd_sig.poisson_rate_map)
                    for k_id, v_hz in enc.poisson_rate_map.items():
                        combined[k_id] = max(combined.get(k_id, 0.0), v_hz)
                    r_fwd = engine.run(
                        duration_ms=fwd_sig.duration_ms,
                        poisson_rates_hz=combined,
                        enable_plasticity=True,
                    )
                else:
                    r_fwd = engine.run(
                        duration_ms=reinforcement_ms,
                        poisson_rates_hz=enc.poisson_rate_map,
                        enable_plasticity=True,
                    )
                epoch_delta += r_fwd.mean_efficacy_delta

        history.append({"epoch": epoch, "cumulative_mean_efficacy_delta": round(epoch_delta, 6)})
    return history


def train_multiclass_dataset_error_gated_bidirectional(
    engine: SparseLIFEngine,
    encoder: RetinotopicVisualEncoder,
    decoder: MultiCompartmentMBONDecoder,
    reinforcement: CompartmentalReinforcementController,
    train_by_class: dict[str, list[np.ndarray]],
    n_epochs: int = 4,
    probe_ms: float = 160.0,
    pre_da_ms: float = 60.0,
    stimulus_ms: float = 160.0,
    reinforcement_ms: float = 120.0,
    margin_target: float = 0.12,
    deliver_dopamine: bool = True,
    lr_decay: float = 0.0,
    epoch_homeostasis_rate: float = 0.0,
) -> list[dict[str, Any]]:
    """Closed-loop prediction-error-gated bidirectional Dop1R1/Dop1R2 training (Eschbach et al.,
    Nature Neurosci 2020; Handler et al., Cell 2019).

    For each training exemplar ``(x, k)``:
    1. **Biological Probe (no plasticity):** Present ``x`` and read current MBON compartment prediction ``y_hat``.
    2. **Zero Prediction Error:** If ``y_hat == k`` with margin >= ``margin_target``, skip DAN burst
       (prevents high-purity compartments like PPL103->MBON32 from over-depressing to 0 Hz).
    3. **Error-Triggered Single-Compartment Bidirectional Teaching (zero multi-DAN spillover):**
       - Backward US->CS timing -> **Dop1R2 LTP** selectively potentiates the target (approach) or
         mistaken (familiarity) compartment.
       - Forward CS->US timing -> **Dop1R1 LTD** selectively depresses the mistaken (approach) or
         target (familiarity) compartment.
    """
    classes = list(train_by_class.keys())
    encoded_by_cls = {
        c: [encoder.encode(img, label=f"{c}_tr{i}") for i, img in enumerate(imgs)]
        for c, imgs in train_by_class.items()
    }
    n_per_cls = min(len(v) for v in encoded_by_cls.values())
    history: list[dict[str, Any]] = []

    for epoch in range(1, n_epochs + 1):
        lr_scale = 1.0 / (1.0 + max(0.0, float(lr_decay)) * (epoch - 1))
        epoch_delta = 0.0
        n_correct_tr = 0
        n_total_tr = 0
        n_updates = 0

        for item_idx in range(n_per_cls):
            order = list(classes)
            if (epoch + item_idx) % 2 == 0:
                order.reverse()
            for cls_name in order:
                enc = encoded_by_cls[cls_name][item_idx]
                n_total_tr += 1

                # Step 1: Read biological prediction (no plasticity)
                engine.reset_fast_dynamics(clear_traces=True)
                probe_res = engine.run(
                    duration_ms=probe_ms,
                    poisson_rates_hz=enc.poisson_rate_map,
                    enable_plasticity=False,
                )
                pred = decoder.decode(probe_res)
                is_correct = pred.predicted_class == cls_name
                if is_correct:
                    n_correct_tr += 1

                # Step 2: Prediction-error gating (skip if already confident & correct)
                if is_correct and pred.margin >= margin_target:
                    continue

                n_updates += 1
                ranked_cls = sorted(pred.normalized_scores.items(), key=lambda kv: kv[1], reverse=True)
                if decoder.mode == "familiarity":
                    ltp_cls = pred.predicted_class if not is_correct else None
                    ltd_cls = cls_name
                else:
                    # Excitatory / approach action-selection mode (Aso et al. 2014b; Handler et al. 2019):
                    # Target compartment k gets Backward US->CS Dop1R2 LTP (raises target MBON cleanly above threshold),
                    # while highest competing non-target compartment gets Forward CS->US Dop1R1 LTD (suppresses false positive
                    # toward the 0 Hz LIF noise gate — eliminating low-rate floor collapse!).
                    ltp_cls = cls_name
                    if not is_correct:
                        ltd_cls = pred.predicted_class
                    else:
                        # Widen margin against strongest competing non-target compartment
                        ltd_cls = next((c for c, _ in ranked_cls if c != cls_name), None)

                # Step 3A: Single-compartment Backward US->CS Dop1R2 LTP
                cs_already_presented = False
                if deliver_dopamine and ltp_cls is not None and pre_da_ms > 0.0:
                    engine.reset_fast_dynamics(clear_traces=True)
                    back_sig = reinforcement.create_familiarity_signal(
                        target_class=ltp_cls, duration_ms=pre_da_ms, intensity=1.0
                    )
                    engine.run(
                        duration_ms=back_sig.duration_ms,
                        poisson_rates_hz=back_sig.poisson_rate_map,
                        enable_plasticity=True,
                        learning_rate_scale=lr_scale,
                    )
                    # Present CS onto primed compartment -> pure Dop1R2 LTP on KC(x) -> MBON_ltp
                    # AND builds presynaptic eligibility trace elig[KC(x)] for immediate Step 3B!
                    r_back = engine.run(
                        duration_ms=stimulus_ms,
                        poisson_rates_hz=enc.poisson_rate_map,
                        enable_plasticity=True,
                        learning_rate_scale=lr_scale,
                    )
                    epoch_delta += r_back.mean_efficacy_delta
                    cs_already_presented = True

                # Step 3B: Single-compartment Forward CS->US Dop1R1 LTD
                if ltd_cls is not None:
                    if cs_already_presented:
                        # Clear fast membrane/dopamine traces while PRESERVING presynaptic KC eligibility
                        engine.reset_fast_dynamics(clear_traces=False)
                        engine.state.dopamine.fill(0.0)
                    else:
                        engine.reset_fast_dynamics(clear_traces=True)
                        engine.run(
                            duration_ms=stimulus_ms,
                            poisson_rates_hz=enc.poisson_rate_map,
                            enable_plasticity=True,
                            learning_rate_scale=lr_scale,
                        )
                    if deliver_dopamine:
                        fwd_sig = reinforcement.create_familiarity_signal(
                            target_class=ltd_cls, duration_ms=reinforcement_ms, intensity=1.0
                        )
                        combined = dict(fwd_sig.poisson_rate_map)
                        for k_id, v_hz in enc.poisson_rate_map.items():
                            combined[k_id] = max(combined.get(k_id, 0.0), v_hz)
                        r_fwd = engine.run(
                            duration_ms=fwd_sig.duration_ms,
                            poisson_rates_hz=combined,
                            enable_plasticity=True,
                            learning_rate_scale=lr_scale,
                        )
                    else:
                        r_fwd = engine.run(
                            duration_ms=reinforcement_ms,
                            poisson_rates_hz=enc.poisson_rate_map,
                            enable_plasticity=True,
                            learning_rate_scale=lr_scale,
                        )
                    epoch_delta += r_fwd.mean_efficacy_delta

        if deliver_dopamine and epoch_homeostasis_rate > 0.0:
            engine.apply_mbon_synaptic_homeostasis(rate=epoch_homeostasis_rate, target_mean=1.0, norm="l2")

        ep_rec = {
            "epoch": epoch,
            "train_probe_accuracy": round(n_correct_tr / max(1, n_total_tr), 4),
            "n_error_updates": n_updates,
            "cumulative_mean_efficacy_delta": round(epoch_delta, 6),
        }
        history.append(ep_rec)
        print(
            f"    [RPE Epoch {epoch}/{n_epochs}] train_acc={ep_rec['train_probe_accuracy']*100:.1f}%, "
            f"updates={n_updates}/{n_total_tr}, eff_delta={ep_rec['cumulative_mean_efficacy_delta']:.5f}"
        )
    return history



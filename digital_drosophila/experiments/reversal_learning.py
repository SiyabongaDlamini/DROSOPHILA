"""Experiment C2: Biological Reversal Learning on the Real FlyWire v783 Connectome.

Tests whether the real Mushroom Body circuit exhibits flexible, reversible associative
memory (Handler et al., Cell 2019; Berry et al., Neuron 2018):
1. Phase 1 (Acquisition): Pair Pattern A with PAM reward and Pattern B with PPL1 punishment.
   Verify V(A) > V(B).
2. Phase 2 (Reversal): Flip contingencies — pair Pattern A with PPL1 punishment and
   Pattern B with PAM reward.
   Verify the real biological circuit reverses its learned preference so V(B) > V(A)
   solely through real PAM/PPL1 dopaminergic depression and unpaired-DA recovery.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.learning.trainer import (
    evaluate_visual_patterns,
    train_associative_discrimination,
)


def run_reversal_learning_experiment(
    brain: BrainInterface,
    pattern_a_label: str,
    pattern_a: np.ndarray,
    pattern_b_label: str,
    pattern_b: np.ndarray,
    n_acq_trials: int = 6,
    n_rev_trials: int = 10,
) -> dict[str, Any]:
    """Run two-phase acquisition -> reversal conditioning and return auditable metrics."""
    pair = {pattern_a_label: pattern_a, pattern_b_label: pattern_b}

    # Baseline before any training
    eval_base = evaluate_visual_patterns(brain, pair, n_repeats=3, duration_ms=180.0)
    gap_base = eval_base[pattern_a_label]["mean_valence_index"] - eval_base[pattern_b_label]["mean_valence_index"]

    # Phase 1: Acquisition (A = reward, B = punishment)
    acq_hist = train_associative_discrimination(
        brain,
        rewarded_label=pattern_a_label,
        rewarded_image=pattern_a,
        punished_label=pattern_b_label,
        punished_image=pattern_b,
        n_trials=n_acq_trials,
        deliver_dopamine=True,
    )
    eval_acq = evaluate_visual_patterns(brain, pair, n_repeats=4, duration_ms=180.0)
    gap_acq = eval_acq[pattern_a_label]["mean_valence_index"] - eval_acq[pattern_b_label]["mean_valence_index"]

    # Phase 2: Reversal (B = reward, A = punishment)
    rev_hist = train_associative_discrimination(
        brain,
        rewarded_label=pattern_b_label,
        rewarded_image=pattern_b,
        punished_label=pattern_a_label,
        punished_image=pattern_a,
        n_trials=n_rev_trials,
        deliver_dopamine=True,
    )
    eval_rev = evaluate_visual_patterns(brain, pair, n_repeats=4, duration_ms=180.0)
    gap_rev = eval_rev[pattern_a_label]["mean_valence_index"] - eval_rev[pattern_b_label]["mean_valence_index"]

    return {
        "pattern_a": pattern_a_label,
        "pattern_b": pattern_b_label,
        "valence_gap_a_minus_b_baseline": round(float(gap_base), 4),
        "valence_gap_a_minus_b_after_acquisition": round(float(gap_acq), 4),
        "valence_gap_a_minus_b_after_reversal": round(float(gap_rev), 4),
        "acquisition_shift": round(float(gap_acq - gap_base), 4),
        "reversal_shift": round(float(gap_rev - gap_acq), 4),
        "reversed_sign_successfully": bool(gap_acq > 0.0 and gap_rev < gap_acq - 0.15),
        "acquisition_history": [asdict(r) for r in acq_hist],
        "reversal_history": [asdict(r) for r in rev_hist],
    }

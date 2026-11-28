"""Biological associative training protocol implementing the 8-step teaching loop.

1. Present stimulus / task
2. Allow real FlyWire biological circuit to process it
3. Decode raw MBON response
4. Evaluate response against desired association
5. Deliver biological PAM (reward) or PPL1 (punishment) teaching signal
6. Record synaptic efficacy changes on real KC -> MBON synapses
7. Repeat across conditioning trials
8. Test learned performance without dopamine (and against untrained/no-dopamine controls)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.reinforcement.dopamine_signal import ValenceSignal


@dataclass
class ConditioningTrialRecord:
    trial: int
    stimulus_label: str
    target_valence: ValenceSignal
    pre_feedback_valence_index: float
    approach_rate_hz: float
    avoidance_rate_hz: float
    kc_active_fraction: float
    visual_kc_active_fraction: float
    apl_spikes: int
    dan_spikes_delivered: int
    mean_efficacy_delta: float


def evaluate_visual_patterns(
    brain: BrainInterface,
    patterns: dict[str, np.ndarray],
    n_repeats: int = 3,
    duration_ms: float = 200.0,
) -> dict[str, dict[str, Any]]:
    """Probe the biological brain on a set of visual patterns WITHOUT plasticity or dopamine."""
    results: dict[str, dict[str, Any]] = {}
    for label, img in patterns.items():
        valences = []
        app_rates = []
        avd_rates = []
        kc_fracs = []
        vis_kc_fracs = []
        decisions = []
        kc_spike_vectors = []

        for _ in range(n_repeats):
            turn = brain.present_image(
                img,
                label=label,
                duration_ms=duration_ms,
                allow_plasticity=False,
                reset_before=True,
            )
            r = turn.response
            valences.append(r.valence_index)
            app_rates.append(r.approach_rate_hz)
            avd_rates.append(r.avoidance_rate_hz)
            kc_fracs.append(r.kc_active_fraction)
            vis_kc_fracs.append(r.visual_kc_active_fraction)
            decisions.append(r.decision)
            kc_spike_vectors.append(
                turn.sim_result.spike_counts[brain.graph.populations.visual_kcs].copy()
            )

        mean_kc_vec = np.mean(kc_spike_vectors, axis=0) if kc_spike_vectors else np.empty(0)
        results[label] = {
            "mean_valence_index": float(np.mean(valences)),
            "std_valence_index": float(np.std(valences)),
            "mean_approach_rate_hz": float(np.mean(app_rates)),
            "mean_avoidance_rate_hz": float(np.mean(avd_rates)),
            "mean_kc_active_fraction": float(np.mean(kc_fracs)),
            "mean_visual_kc_active_fraction": float(np.mean(vis_kc_fracs)),
            "decisions": decisions,
            "mean_visual_kc_vector": mean_kc_vec.tolist(),
        }
    return results


def train_associative_discrimination(
    brain: BrainInterface,
    rewarded_label: str,
    rewarded_image: np.ndarray,
    punished_label: str,
    punished_image: np.ndarray,
    n_trials: int = 8,
    stimulus_ms: float = 200.0,
    reinforcement_ms: float = 150.0,
    deliver_dopamine: bool = True,
) -> list[ConditioningTrialRecord]:
    """Condition the biological brain on two visual patterns using real PAM (reward) and PPL1 (punishment).

    Setting ``deliver_dopamine=False`` provides a strict negative control (identical sensory
    exposures without dopaminergic reinforcement).
    """
    history: list[ConditioningTrialRecord] = []

    for trial in range(1, n_trials + 1):
        # Alternate presentation order across trials to avoid recency artifacts
        pair = [
            (rewarded_label, rewarded_image, "reward" if deliver_dopamine else "neutral"),
            (punished_label, punished_image, "punishment" if deliver_dopamine else "neutral"),
        ]
        if trial % 2 == 0:
            pair.reverse()

        for label, img, valence in pair:
            turn = brain.teach_image(
                image=img,
                valence=valence,  # type: ignore[arg-type]
                label=label,
                stimulus_ms=stimulus_ms,
                reinforcement_ms=reinforcement_ms,
            )
            dan_spikes = 0
            if turn.reinforcement_result is not None:
                dan_spikes = (
                    turn.reinforcement_result.pam_spike_count
                    + turn.reinforcement_result.ppl1_spike_count
                )
            history.append(
                ConditioningTrialRecord(
                    trial=trial,
                    stimulus_label=label,
                    target_valence=valence,  # type: ignore[arg-type]
                    pre_feedback_valence_index=turn.response.valence_index,
                    approach_rate_hz=turn.response.approach_rate_hz,
                    avoidance_rate_hz=turn.response.avoidance_rate_hz,
                    kc_active_fraction=turn.response.kc_active_fraction,
                    visual_kc_active_fraction=turn.response.visual_kc_active_fraction,
                    apl_spikes=turn.response.apl_spike_count,
                    dan_spikes_delivered=dan_spikes,
                    mean_efficacy_delta=turn.mean_efficacy_delta,
                )
            )
    return history

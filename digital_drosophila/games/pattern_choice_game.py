"""Experiment E: Interactive Visual Pattern Choice Game driven by the real FlyWire brain.

Rules
-----
On each round, the environment presents one of two visual patterns:
- A "safe / rewarding" pattern (correct biological response: ``approach``)
- A "hazardous / aversive" pattern (correct biological response: ``avoid``)

The real FlyWire v783 Mushroom Body circuit processes the visual pattern, produces a
biological MBON valence decision (approach vs. avoid), and receives biologically grounded
reinforcement ONLY via PAM (reward) or PPL1 (punishment) dopaminergic neurons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.reinforcement.dopamine_signal import ValenceSignal


@dataclass
class GameRoundResult:
    round_num: int
    cue_label: str
    optimal_action: str         # "approach" or "avoid"
    brain_action: str           # decoded from real MBON valence
    valence_index: float
    correct: bool
    feedback_delivered: ValenceSignal
    mean_efficacy_delta: float


class PatternChoiceGame:
    """Closed-loop reinforcement game testing biological decision-making and skill acquisition."""

    def __init__(
        self,
        brain: BrainInterface,
        good_label: str,
        good_pattern: np.ndarray,
        bad_label: str,
        bad_pattern: np.ndarray,
        seed: int = 123,
    ) -> None:
        self.brain = brain
        self.good_label = good_label
        self.good_pattern = good_pattern
        self.bad_label = bad_label
        self.bad_pattern = bad_pattern
        self.rng = np.random.default_rng(seed)

    def play_rounds(
        self,
        n_rounds: int = 16,
        teach: bool = True,
        stimulus_ms: float = 200.0,
        reinforcement_ms: float = 150.0,
    ) -> list[GameRoundResult]:
        """Run ``n_rounds`` of closed-loop perception -> MBON action -> dopaminergic feedback."""
        rounds: list[GameRoundResult] = []
        # Balanced randomized schedule of good/bad cues
        schedule = [True, False] * (n_rounds // 2) + ([True] if n_rounds % 2 else [])
        self.rng.shuffle(schedule)

        for idx, is_good in enumerate(schedule, start=1):
            label = self.good_label if is_good else self.bad_label
            pattern = self.good_pattern if is_good else self.bad_pattern
            optimal = "approach" if is_good else "avoid"

            # Present cue and obtain biological decision from MBON valence
            turn = self.brain.present_image(
                pattern,
                label=label,
                duration_ms=stimulus_ms,
                allow_plasticity=teach,
                reset_before=True,
            )
            valence_idx = turn.response.valence_index
            brain_action = "approach" if valence_idx >= 0.0 else "avoid"
            correct = brain_action == optimal

            feedback: ValenceSignal = "neutral"
            eff_delta = 0.0
            if teach:
                # Biological reinforcement reflects real outcome of the cue:
                # good cue -> PAM reward, bad cue -> PPL1 punishment
                feedback = "reward" if is_good else "punishment"
                encoded = self.brain.visual_encoder.encode(pattern, label=label)
                reinf_res = self.brain.deliver_feedback(
                    valence=feedback,
                    duration_ms=reinforcement_ms,
                    co_stimulate_rates=encoded.poisson_rate_map,
                )
                eff_delta = reinf_res.mean_efficacy_delta

            rounds.append(
                GameRoundResult(
                    round_num=idx,
                    cue_label=label,
                    optimal_action=optimal,
                    brain_action=brain_action,
                    valence_index=valence_idx,
                    correct=correct,
                    feedback_delivered=feedback,
                    mean_efficacy_delta=eff_delta,
                )
            )
        return rounds

    @staticmethod
    def summarize_rounds(rounds: list[GameRoundResult]) -> dict[str, Any]:
        if not rounds:
            return {"n_rounds": 0, "accuracy": 0.0}
        half = max(1, len(rounds) // 2)
        first_half = rounds[:half]
        second_half = rounds[half:]
        return {
            "n_rounds": len(rounds),
            "overall_accuracy": float(np.mean([r.correct for r in rounds])),
            "first_half_accuracy": float(np.mean([r.correct for r in first_half])),
            "second_half_accuracy": float(np.mean([r.correct for r in second_half])),
            "mean_valence_good": float(
                np.mean([r.valence_index for r in rounds if r.optimal_action == "approach"])
            ),
            "mean_valence_bad": float(
                np.mean([r.valence_index for r in rounds if r.optimal_action == "avoid"])
            ),
        }

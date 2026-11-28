"""Biological dopaminergic reinforcement signaling through real FlyWire PAM and PPL1 DANs.

Scientific Basis
----------------
- Positive reward (e.g. sugar / correct choice) activates **PAM** dopaminergic neurons
  innervating horizontal Mushroom Body lobe compartments (Aso et al. 2014; Liu et al. 2012).
- Negative punishment (e.g. electric shock / incorrect choice) activates **PPL1**
  dopaminergic neurons innervating vertical/heel compartments (Claridge-Chang et al. 2009;
  Aso et al. 2014).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from digital_drosophila.connectome.loader import ConnectomeGraph

ValenceSignal = Literal["reward", "punishment", "neutral"]


@dataclass(frozen=True)
class DopamineStimulus:
    """Targeted firing-rate stimulation plan for real FlyWire dopaminergic neurons."""

    valence: ValenceSignal
    duration_ms: float
    rate_hz: float
    poisson_rate_map: dict[int, float]
    n_target_dans: int


class BiologicalReinforcementController:
    """Converts scalar or categorical teaching feedback into real PAM/PPL1 DAN stimulation."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        reward_rate_hz: float = 120.0,
        punishment_rate_hz: float = 140.0,
        default_duration_ms: float = 150.0,
    ) -> None:
        self.graph = graph
        self.reward_rate_hz = float(reward_rate_hz)
        self.punishment_rate_hz = float(punishment_rate_hz)
        self.default_duration_ms = float(default_duration_ms)

    def create_signal(
        self,
        valence: ValenceSignal,
        intensity: float = 1.0,
        duration_ms: float | None = None,
    ) -> DopamineStimulus:
        """Build a Poisson stimulation dictionary targeting real PAM or PPL1 DANs."""
        dur = self.default_duration_ms if duration_ms is None else float(duration_ms)
        intensity = max(0.0, min(2.0, float(intensity)))

        if valence == "reward":
            targets = self.graph.populations.pam_dans
            rate = self.reward_rate_hz * intensity
        elif valence == "punishment":
            targets = self.graph.populations.ppl1_dans
            rate = self.punishment_rate_hz * intensity
        elif valence == "neutral":
            return DopamineStimulus(
                valence="neutral",
                duration_ms=dur,
                rate_hz=0.0,
                poisson_rate_map={},
                n_target_dans=0,
            )
        else:
            raise ValueError(f"Unknown reinforcement valence {valence!r}")

        rate_map = {int(idx): rate for idx in targets} if rate > 0.0 else {}
        return DopamineStimulus(
            valence=valence,
            duration_ms=dur,
            rate_hz=rate,
            poisson_rate_map=rate_map,
            n_target_dans=len(targets),
        )

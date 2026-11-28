"""Strictly read-only multi-class biological decoder across real FlyWire MB compartments.

Scientific Integrity Boundary
-----------------------------
This decoder has ZERO trainable weights and NEVER runs an external ML classifier.
Each class ``k`` is bound to one real FlyWire v783 Mushroom Body compartment ``C_k``
(real MBON cell type(s) selectively innervated by a specific real DAN subtype).
Before training, we optionally record each compartment's untrained naive firing rate
for baseline normalization so differences in innate compartment excitability do not mask
learned synaptic depression. At inference time (with zero dopamine), the biological
class prediction is simply the compartment retaining the highest normalized firing rate:
    ``score_k = R_k / (R_k_baseline + eps)`` -> ``argmax_k score_k``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from digital_drosophila.connectome.compartments import MBCompartment
from digital_drosophila.simulation.sparse_engine import SimulationResult


@dataclass(frozen=True)
class MultiClassMBONPrediction:
    predicted_class: str
    compartment_rates_hz: dict[str, float]
    normalized_scores: dict[str, float]
    margin: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "compartment_rates_hz": {k: round(v, 3) for k, v in self.compartment_rates_hz.items()},
            "normalized_scores": {k: round(v, 4) for k, v in self.normalized_scores.items()},
            "margin": round(float(self.margin), 4),
        }


class MultiCompartmentMBONDecoder:
    """Decodes firing rates across K anatomically distinct real MBON compartments."""

    def __init__(
        self,
        class_to_compartment: dict[str, MBCompartment],
        baseline_rates_hz: Optional[dict[str, float]] = None,
        mode: str = "familiarity",
    ) -> None:
        self.class_to_compartment = dict(class_to_compartment)
        self.mode = mode
        self.baseline_rates_hz: dict[str, float] = (
            dict(baseline_rates_hz)
            if baseline_rates_hz is not None
            else {k: 1.0 for k in class_to_compartment}
        )

    def set_baseline_from_rates(self, mean_rates_by_class: dict[str, float]) -> None:
        """Store naive pre-training mean firing rates per compartment for fixed scaling."""
        for cls_name in self.class_to_compartment:
            self.baseline_rates_hz[cls_name] = max(0.5, float(mean_rates_by_class.get(cls_name, 1.0)))

    def measure_compartment_rates(self, sim_result: SimulationResult) -> dict[str, float]:
        rates = sim_result.firing_rates_hz
        return {
            cls_name: float(np.mean(rates[comp.mbon_indices])) if len(comp.mbon_indices) else 0.0
            for cls_name, comp in self.class_to_compartment.items()
        }

    def decode_from_rates(self, comp_rates: dict[str, float]) -> MultiClassMBONPrediction:
        """Decode pre-measured (or multi-fixation averaged) compartment firing rates."""
        if self.mode == "familiarity":
            # Hattori et al. (Cell 2017): familiarity = strongest synaptic depression below baseline
            scores = {
                cls_name: 1.0 - (comp_rates[cls_name] / (self.baseline_rates_hz.get(cls_name, 1.0) + 1e-6))
                for cls_name in self.class_to_compartment
            }
        else:
            scores = {
                cls_name: comp_rates[cls_name] / (self.baseline_rates_hz.get(cls_name, 1.0) + 1e-6)
                for cls_name in self.class_to_compartment
            }
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        winner = ranked[0][0]
        margin = float(ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else float(ranked[0][1])
        return MultiClassMBONPrediction(
            predicted_class=winner,
            compartment_rates_hz=comp_rates,
            normalized_scores=scores,
            margin=margin,
        )

    def decode(self, sim_result: SimulationResult) -> MultiClassMBONPrediction:
        comp_rates = self.measure_compartment_rates(sim_result)
        return self.decode_from_rates(comp_rates)

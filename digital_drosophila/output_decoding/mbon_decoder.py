"""Transparent, strictly read-only biological MBON neural activity decoder.

Scientific Integrity Boundary
-----------------------------
This decoder NEVER learns weights, NEVER stores labels, and NEVER generates answers
independently of biological neural spikes. It computes an auditable summary of spike
rates emitted by real FlyWire v783 Mushroom Body Output Neurons (MBONs):
- Approach-associated (PPL1-innervated) MBON population mean firing rate ``R_app``
- Avoidance-associated (PAM-innervated) MBON population mean firing rate ``R_avd``
- Biological Valence Index ``V = (R_app - R_avd) / (R_app + R_avd + eps)``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.simulation.sparse_engine import SimulationResult


@dataclass(frozen=True)
class DecodedMBONResponse:
    """Auditable readout distinguishing raw biological spikes from external decision mapping."""

    approach_rate_hz: float
    avoidance_rate_hz: float
    valence_index: float             # (R_app - R_avd) / (R_app + R_avd + eps) in [-1, +1]
    decision: str                    # "approach" | "avoid" | "neutral"
    kc_active_fraction: float
    visual_kc_active_fraction: float
    apl_spike_count: int
    total_mbon_spikes: int
    per_mbon_rates_hz: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "biological_measurement": {
                "approach_mbon_mean_rate_hz": round(self.approach_rate_hz, 4),
                "avoidance_mbon_mean_rate_hz": round(self.avoidance_rate_hz, 4),
                "kc_active_fraction": round(self.kc_active_fraction, 4),
                "visual_kc_active_fraction": round(self.visual_kc_active_fraction, 4),
                "apl_spike_count": int(self.apl_spike_count),
                "total_mbon_spikes": int(self.total_mbon_spikes),
            },
            "external_readout": {
                "valence_index": round(self.valence_index, 4),
                "decision": self.decision,
                "formula": "(R_approach - R_avoidance) / (R_approach + R_avoidance + 1e-6)",
            },
            "per_mbon_rates_hz": {k: round(v, 2) for k, v in self.per_mbon_rates_hz.items()},
        }


class MBONValenceDecoder:
    """Reads real FlyWire v783 MBON firing rates into a biological valence index and binary choice."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        decision_margin: float = 0.02,
    ) -> None:
        self.graph = graph
        self.decision_margin = float(decision_margin)
        self._mbon_labels: list[tuple[int, str]] = [
            (
                int(idx),
                f"{graph.annotations.iloc[idx]['cell_type']}_{int(graph.root_ids[idx])}",
            )
            for idx in graph.populations.mbons
        ]

    def decode(self, sim_result: SimulationResult) -> DecodedMBONResponse:
        """Decode real MBON spike rates into an auditable biological response."""
        p = self.graph.populations
        rates = sim_result.firing_rates_hz

        r_app = float(np.mean(rates[p.approach_mbons])) if len(p.approach_mbons) else 0.0
        r_avd = float(np.mean(rates[p.avoidance_mbons])) if len(p.avoidance_mbons) else 0.0
        valence = (r_app - r_avd) / (r_app + r_avd + 1e-6)

        if valence > self.decision_margin:
            decision = "approach"
        elif valence < -self.decision_margin:
            decision = "avoid"
        else:
            decision = "neutral"

        vis_kc_frac = (
            float(np.mean(sim_result.spike_counts[p.visual_kcs] > 0))
            if len(p.visual_kcs)
            else 0.0
        )
        total_mbon_spikes = int(np.sum(sim_result.spike_counts[p.mbons])) if len(p.mbons) else 0
        per_mbon = {label: float(rates[idx]) for idx, label in self._mbon_labels}

        return DecodedMBONResponse(
            approach_rate_hz=r_app,
            avoidance_rate_hz=r_avd,
            valence_index=float(valence),
            decision=decision,
            kc_active_fraction=sim_result.mean_kc_active_fraction,
            visual_kc_active_fraction=vis_kc_frac,
            apl_spike_count=sim_result.apl_spike_count,
            total_mbon_spikes=total_mbon_spikes,
            per_mbon_rates_hz=per_mbon,
        )

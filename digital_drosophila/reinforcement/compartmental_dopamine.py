"""Compartment-specific dopaminergic reinforcement controller for multi-class biological learning.

Biological Mechanism
--------------------
Because dopaminergic coincidence in the adult Drosophila Mushroom Body induces
long-term depression (LTD) at active KC -> MBON synapses (Hige et al. 2015; Handler et al. 2019),
teaching a multi-class association onto ``K`` anatomically distinct real MB compartments works
via **competitive non-target depression**:
- When presenting an exemplar of class ``k``, phasic dopamine is delivered strictly to the
  real FlyWire DAN subtypes innervating all NON-target compartments ``j != k``.
- This depresses non-target MBON responses to pattern ``k``'s active Kenyon cells while leaving
  target compartment ``k``'s KC -> MBON synapses intact (highest relative firing rate at readout).
"""

from __future__ import annotations

from dataclasses import dataclass

from digital_drosophila.connectome.compartments import MBCompartment


@dataclass(frozen=True)
class CompartmentalDopamineSignal:
    target_class: str
    stimulated_compartments: tuple[str, ...]
    duration_ms: float
    rate_hz: float
    poisson_rate_map: dict[int, float]


class CompartmentalReinforcementController:
    """Delivers targeted phasic stimulation strictly to real FlyWire DAN subtypes per MB compartment."""

    def __init__(
        self,
        class_to_compartment: dict[str, MBCompartment],
        rate_hz: float = 140.0,
        default_duration_ms: float = 150.0,
        balance_by_purity: bool = False,
        max_balanced_rate_hz: float = 340.0,
    ) -> None:
        self.class_to_compartment = dict(class_to_compartment)
        self.rate_hz = float(rate_hz)
        self.default_duration_ms = float(default_duration_ms)
        self.balance_by_purity = bool(balance_by_purity)
        self.max_balanced_rate_hz = float(max_balanced_rate_hz)

    def _effective_rate(self, comp: MBCompartment, intensity: float) -> float:
        base = self.rate_hz * max(0.0, min(2.0, float(intensity)))
        if not self.balance_by_purity or base <= 0.0:
            return base
        pur = max(0.35, float(comp.specificity_ratio))
        return min(self.max_balanced_rate_hz, base / pur)

    def create_competitive_signal(
        self,
        target_class: str,
        intensity: float = 1.0,
        duration_ms: float | None = None,
    ) -> CompartmentalDopamineSignal:
        """Stimulate real DAN subtypes of all non-target compartments (j != target_class)."""
        if target_class not in self.class_to_compartment:
            raise KeyError(f"Unknown target_class {target_class!r}")

        dur = self.default_duration_ms if duration_ms is None else float(duration_ms)
        rate = self.rate_hz * max(0.0, min(2.0, float(intensity)))
        rate_map: dict[int, float] = {}
        stim_ids: list[str] = []

        for cls_name, comp in self.class_to_compartment.items():
            if cls_name == target_class:
                continue
            stim_ids.append(comp.compartment_id)
            c_rate = self._effective_rate(comp, intensity)
            if c_rate > 0.0:
                for dan_idx in comp.dan_indices:
                    rate_map[int(dan_idx)] = c_rate

        return CompartmentalDopamineSignal(
            target_class=target_class,
            stimulated_compartments=tuple(stim_ids),
            duration_ms=dur,
            rate_hz=rate,
            poisson_rate_map=rate_map,
        )

    def create_familiarity_signal(
        self,
        target_class: str,
        intensity: float = 1.0,
        duration_ms: float | None = None,
    ) -> CompartmentalDopamineSignal:
        """Stimulate ONLY target compartment k's real DAN subtype (Hattori et al., Cell 2017 familiarity LTD).

        Stimulating a single DAN subtype avoids cumulative multi-DAN cross-compartment spillover,
        creating a sharp familiarity-suppression trace strictly in compartment ``k``.
        """
        if target_class not in self.class_to_compartment:
            raise KeyError(f"Unknown target_class {target_class!r}")

        dur = self.default_duration_ms if duration_ms is None else float(duration_ms)
        comp = self.class_to_compartment[target_class]
        rate = self._effective_rate(comp, intensity)
        rate_map = {int(dan_idx): rate for dan_idx in comp.dan_indices} if rate > 0.0 else {}
        return CompartmentalDopamineSignal(
            target_class=target_class,
            stimulated_compartments=(comp.compartment_id,),
            duration_ms=dur,
            rate_hz=rate,
            poisson_rate_map=rate_map,
        )

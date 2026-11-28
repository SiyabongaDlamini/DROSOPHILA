"""Strictly read-only downstream Central-Brain & Descending Premotor neural response decoder.

Scientific Integrity Boundary
-----------------------------
This decoder NEVER learns weights, NEVER stores labels, and NEVER generates answers
independently of real biological spikes. It reads spike trains emitted by real FlyWire
v783 downstream central-brain neurons (SMP, CRE, LAL, LH, FB/CX, SIP/SLP, DN) whose
valence assignments (``cb_approach`` vs ``cb_avoidance``) were derived strictly from
the immutable anatomical neurotransmitter signs of real ``MBON -> Central-Brain``
synapses in FlyWire v783.

Optional baseline normalization uses ONLY five global population scalar firing rates
measured once on the naive untrained brain (zero class labels, zero learned parameters),
analogous to standard electrophysiological ΔR/R0 baseline normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from digital_drosophila.connectome.central_brain import CentralBrainCircuit
from digital_drosophila.simulation.sparse_engine import SimulationResult


@dataclass(frozen=True)
class CentralBrainBaseline:
    """Global naive population baseline firing rates (measured before any learning)."""

    cb_approach_hz: float = 1.0
    cb_avoidance_hz: float = 1.0
    mbon_approach_hz: float = 1.0
    mbon_avoidance_hz: float = 1.0
    mbon_total_hz: float = 1.0
    calibrated: bool = False


@dataclass(frozen=True)
class CentralBrainDecodedResponse:
    """Auditable 5-layer biological neural telemetry and brain-to-human semantic readout."""

    # Primary downstream Central-Brain decision measurements
    cb_approach_rate_hz: float
    cb_avoidance_rate_hz: float
    cb_raw_valence_index: float         # Unnormalized (R_cb_app - R_cb_avd) / (R_cb_app + R_cb_avd + eps)
    cb_valence_index: float             # Baseline-normalized downstream Central-Brain valence in [-1, +1]

    # Upstream MBON verification measurements
    mbon_approach_rate_hz: float
    mbon_avoidance_rate_hz: float
    mbon_valence_index: float

    # Brain-to-Human semantic readout (derived deterministically from cb_valence_index)
    decision: str                       # "YES / APPROACH" | "NO / AVOID" | "UNCERTAIN / NOVEL"
    binary_choice: str                  # "approach" | "avoid" | "uncertain"
    confidence: float                   # [0, 1]
    familiarity_state: str              # "FAMILIAR" | "NOVEL"
    familiarity_score: float            # [0, 1]

    # 5-Layer regional neural telemetry (real FlyWire v783 spike counts & active counts)
    kc_active_fraction: float
    olfactory_kc_active_fraction: float
    visual_kc_active_fraction: float
    region_spikes: dict[str, int]
    region_active_neurons: dict[str, int]
    brain_reply: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "binary_choice": self.binary_choice,
            "confidence": round(self.confidence, 4),
            "familiarity_state": self.familiarity_state,
            "familiarity_score": round(self.familiarity_score, 4),
            "brain_reply": self.brain_reply,
            "central_brain_measurement": {
                "cb_approach_rate_hz": round(self.cb_approach_rate_hz, 4),
                "cb_avoidance_rate_hz": round(self.cb_avoidance_rate_hz, 4),
                "cb_raw_valence_index": round(self.cb_raw_valence_index, 4),
                "cb_valence_index": round(self.cb_valence_index, 4),
            },
            "mbon_verification": {
                "mbon_approach_rate_hz": round(self.mbon_approach_rate_hz, 4),
                "mbon_avoidance_rate_hz": round(self.mbon_avoidance_rate_hz, 4),
                "mbon_valence_index": round(self.mbon_valence_index, 4),
            },
            "kc_sparsity": {
                "all_kc_active_fraction": round(self.kc_active_fraction, 4),
                "olfactory_kc_active_fraction": round(self.olfactory_kc_active_fraction, 4),
                "visual_kc_active_fraction": round(self.visual_kc_active_fraction, 4),
            },
            "region_spikes": dict(self.region_spikes),
            "region_active_neurons": dict(self.region_active_neurons),
        }


class CentralBrainResponseDecoder:
    """Zero-weight biological decoder reading real downstream SMP/CRE/LAL/LH/FB/DN spikes."""

    def __init__(
        self,
        circuit: CentralBrainCircuit,
        decision_margin: float = 0.025,
        familiarity_threshold: float = 0.04,
        confidence_scale: float = 0.18,
    ) -> None:
        self.circuit = circuit
        self.decision_margin = float(decision_margin)
        self.familiarity_threshold = float(familiarity_threshold)
        self.confidence_scale = float(confidence_scale)
        self.baseline = CentralBrainBaseline()

    def calibrate_baseline(self, naive_results: Sequence[SimulationResult]) -> CentralBrainBaseline:
        """Record global mean firing rates on the naive untrained brain (zero labels/weights)."""
        if not naive_results:
            return self.baseline
        g = self.circuit.graph
        p = g.populations
        c = self.circuit.cb_pops

        cb_app_vals, cb_avd_vals = [], []
        mb_app_vals, mb_avd_vals, mb_tot_vals = [], [], []
        for res in naive_results:
            rates = res.firing_rates_hz
            cb_app_vals.append(float(np.mean(rates[c.cb_approach])) if len(c.cb_approach) else 0.0)
            cb_avd_vals.append(float(np.mean(rates[c.cb_avoidance])) if len(c.cb_avoidance) else 0.0)
            mb_app_vals.append(float(np.mean(rates[p.approach_mbons])) if len(p.approach_mbons) else 0.0)
            mb_avd_vals.append(float(np.mean(rates[p.avoidance_mbons])) if len(p.avoidance_mbons) else 0.0)
            mb_tot_vals.append(float(np.mean(rates[p.mbons])) if len(p.mbons) else 0.0)

        self.baseline = CentralBrainBaseline(
            cb_approach_hz=max(0.25, float(np.mean(cb_app_vals))),
            cb_avoidance_hz=max(0.25, float(np.mean(cb_avd_vals))),
            mbon_approach_hz=max(0.25, float(np.mean(mb_app_vals))),
            mbon_avoidance_hz=max(0.25, float(np.mean(mb_avd_vals))),
            mbon_total_hz=max(0.25, float(np.mean(mb_tot_vals))),
            calibrated=True,
        )
        return self.baseline

    def decode(self, sim_result: SimulationResult) -> CentralBrainDecodedResponse:
        """Decode real 5-layer FlyWire spike counts into a Brain-to-Human response."""
        g = self.circuit.graph
        p = g.populations
        c = self.circuit.cb_pops
        rates = sim_result.firing_rates_hz
        sc = sim_result.spike_counts

        cb_app = float(np.mean(rates[c.cb_approach])) if len(c.cb_approach) else 0.0
        cb_avd = float(np.mean(rates[c.cb_avoidance])) if len(c.cb_avoidance) else 0.0
        cb_raw_val = (cb_app - cb_avd) / (cb_app + cb_avd + 1e-6)

        mb_app = float(np.mean(rates[p.approach_mbons])) if len(p.approach_mbons) else 0.0
        mb_avd = float(np.mean(rates[p.avoidance_mbons])) if len(p.avoidance_mbons) else 0.0

        if self.baseline.calibrated:
            cb_app_n = cb_app / self.baseline.cb_approach_hz
            cb_avd_n = cb_avd / self.baseline.cb_avoidance_hz
            cb_val = (cb_app_n - cb_avd_n) / (cb_app_n + cb_avd_n + 1e-6)

            mb_app_n = mb_app / self.baseline.mbon_approach_hz
            mb_avd_n = mb_avd / self.baseline.mbon_avoidance_hz
            mb_val = (mb_app_n - mb_avd_n) / (mb_app_n + mb_avd_n + 1e-6)

            mb_tot = float(np.mean(rates[p.mbons])) if len(p.mbons) else 0.0
            # Familiarity reflects both learned MBON depression below naive baseline (Hattori 2017)
            # and clear downstream Central-Brain valence separation from naive equilibrium.
            mbon_dep = max(0.0, (self.baseline.mbon_total_hz - mb_tot) / self.baseline.mbon_total_hz)
            fam_score = float(np.clip(max(abs(cb_val) / max(self.confidence_scale, 1e-6), mbon_dep * 2.5), 0.0, 1.0))
        else:
            cb_val = cb_raw_val
            mb_val = (mb_app - mb_avd) / (mb_app + mb_avd + 1e-6)
            fam_score = float(np.clip(abs(cb_val) / max(self.confidence_scale, 1e-6), 0.0, 1.0))

        # Decision comes strictly from downstream Central-Brain spikes
        cb_total_spikes = int(np.sum(sc[c.all_downstream]))
        if cb_val > self.decision_margin:
            decision = "YES / APPROACH"
            binary_choice = "approach"
        elif cb_val < -self.decision_margin:
            decision = "NO / AVOID"
            binary_choice = "avoid"
        else:
            decision = "UNCERTAIN / NOVEL"
            binary_choice = "uncertain"

        activity_gate = min(1.0, cb_total_spikes / 20.0)
        confidence = float(np.clip((abs(cb_val) / max(self.confidence_scale, 1e-6)) * activity_gate, 0.0, 1.0))
        familiarity_state = "FAMILIAR" if (abs(cb_val) >= self.familiarity_threshold or fam_score >= 0.30) else "NOVEL"

        olf_kc_frac = float(np.mean(sc[c.olfactory_kcs] > 0)) if len(c.olfactory_kcs) else 0.0
        vis_kc_frac = float(np.mean(sc[p.visual_kcs] > 0)) if len(p.visual_kcs) else 0.0

        region_map = {
            "ALPN": p.olfactory_inputs,
            "Visual_PN": p.visual_inputs,
            "Olfactory_KC": c.olfactory_kcs,
            "Visual_KC": p.visual_kcs,
            "APL": p.apl,
            "MBON": p.mbons,
            "SMP": c.smp,
            "CRE": c.cre,
            "LAL": c.lal,
            "LH": c.lh,
            "FB_CX": c.fb_cx,
            "SIP_SLP": c.sip_slp,
            "DN": c.dn,
        }
        region_spikes = {name: int(np.sum(sc[idx])) for name, idx in region_map.items()}
        region_active = {name: int(np.sum(sc[idx] > 0)) for name, idx in region_map.items()}

        brain_reply = (
            f"{decision} (confidence {confidence * 100:.0f}%, {familiarity_state}) | "
            f"Central-Brain V={cb_val:+.3f} [MBON V={mb_val:+.3f}] | "
            f"SMP={region_spikes['SMP']}, CRE={region_spikes['CRE']}, "
            f"LAL={region_spikes['LAL']}, LH={region_spikes['LH']}, "
            f"FB={region_spikes['FB_CX']}, DN={region_spikes['DN']} spikes"
        )

        return CentralBrainDecodedResponse(
            cb_approach_rate_hz=cb_app,
            cb_avoidance_rate_hz=cb_avd,
            cb_raw_valence_index=float(cb_raw_val),
            cb_valence_index=float(cb_val),
            mbon_approach_rate_hz=mb_app,
            mbon_avoidance_rate_hz=mb_avd,
            mbon_valence_index=float(mb_val),
            decision=decision,
            binary_choice=binary_choice,
            confidence=confidence,
            familiarity_state=familiarity_state,
            familiarity_score=fam_score,
            kc_active_fraction=float(sim_result.mean_kc_active_fraction),
            olfactory_kc_active_fraction=olf_kc_frac,
            visual_kc_active_fraction=vis_kc_frac,
            region_spikes=region_spikes,
            region_active_neurons=region_active,
            brain_reply=brain_reply,
        )

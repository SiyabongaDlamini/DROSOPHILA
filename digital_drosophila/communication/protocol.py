"""Two-way human-to-biological-brain communication protocol.

Provides ``BrainInterface``, which cleanly bridges:
1. Human inputs (images, patterns, symbols, teaching feedback)
2. Biological sensory transduction (``RetinotopicVisualEncoder``, ``SymbolicSensoryEncoder``)
3. Real FlyWire v783 spiking neural simulation (``SparseLIFEngine``)
4. Biologically appropriate reinforcement (``BiologicalReinforcementController`` -> PAM/PPL1)
5. Strictly read-only biological output decoding (``MBONValenceDecoder``)
6. Persistent biological memory checkpoints (``memory.persistence``)
7. External experiment audit logging (kept strictly separate from biological memory)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from PIL import Image

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.memory.persistence import (
    DEFAULT_CHECKPOINT_DIR,
    load_biological_state,
    save_biological_state,
)
from digital_drosophila.output_decoding.mbon_decoder import (
    DecodedMBONResponse,
    MBONValenceDecoder,
)
from digital_drosophila.reinforcement.dopamine_signal import (
    BiologicalReinforcementController,
    ValenceSignal,
)
from digital_drosophila.sensory_encoding.symbolic_encoder import SymbolicSensoryEncoder
from digital_drosophila.sensory_encoding.visual_encoder import RetinotopicVisualEncoder
from digital_drosophila.simulation.sparse_engine import SimulationResult, SparseLIFEngine

DEFAULT_LOG_DIR = Path(__file__).resolve().parent.parent / "experiments" / "logs"


@dataclass
class InteractionTurn:
    """Complete auditable record of one human-to-brain stimulus/response/feedback turn."""

    stimulus_label: str
    modality: str
    response: DecodedMBONResponse
    sim_result: SimulationResult
    feedback_valence: Optional[ValenceSignal] = None
    reinforcement_result: Optional[SimulationResult] = None
    mean_efficacy_delta: float = 0.0


class BrainInterface:
    """High-level two-way interface to a simulated real FlyWire v783 biological circuit."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        lif_params: Optional[LIFNeuronParameters] = None,
        plasticity_params: Optional[DopaminePlasticityParameters] = None,
        seed: int = 42,
        log_path: Optional[Path] = None,
        visual_encoder: Optional[Any] = None,
    ) -> None:
        self.graph = graph
        self.engine = SparseLIFEngine(
            graph=graph,
            lif_params=lif_params,
            plasticity_params=plasticity_params,
            seed=seed,
        )
        self.visual_encoder = visual_encoder if visual_encoder is not None else RetinotopicVisualEncoder(graph)
        self.symbolic_encoder = SymbolicSensoryEncoder(graph, pathway="olfactory")
        self.reinforcement = BiologicalReinforcementController(graph)
        self.decoder = MBONValenceDecoder(graph)
        self.log_path = log_path

    def present_image(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        label: str = "image",
        duration_ms: float = 200.0,
        allow_plasticity: bool = True,
        reset_before: bool = True,
    ) -> InteractionTurn:
        """Present a 2D image to real FlyWire visual input neurons and decode real MBON response."""
        if reset_before:
            self.engine.reset_fast_dynamics(clear_traces=True)

        encoded = self.visual_encoder.encode(image, label=label)
        sim_res = self.engine.run(
            duration_ms=duration_ms,
            poisson_rates_hz=encoded.poisson_rate_map,
            enable_plasticity=allow_plasticity,
        )
        decoded = self.decoder.decode(sim_res)
        turn = InteractionTurn(
            stimulus_label=label,
            modality="visual",
            response=decoded,
            sim_result=sim_res,
            mean_efficacy_delta=sim_res.mean_efficacy_delta,
        )
        self._append_log(turn)
        return turn

    def present_symbol(
        self,
        token: str,
        duration_ms: float = 200.0,
        allow_plasticity: bool = True,
        reset_before: bool = True,
    ) -> InteractionTurn:
        """Present a discrete symbol/token via sparse combinatorial activation of projection neurons."""
        if reset_before:
            self.engine.reset_fast_dynamics(clear_traces=True)

        rate_map = self.symbolic_encoder.encode_symbol(token)
        sim_res = self.engine.run(
            duration_ms=duration_ms,
            poisson_rates_hz=rate_map,
            enable_plasticity=allow_plasticity,
        )
        decoded = self.decoder.decode(sim_res)
        turn = InteractionTurn(
            stimulus_label=token,
            modality="symbolic",
            response=decoded,
            sim_result=sim_res,
            mean_efficacy_delta=sim_res.mean_efficacy_delta,
        )
        self._append_log(turn)
        return turn

    def deliver_feedback(
        self,
        valence: ValenceSignal,
        intensity: float = 1.0,
        duration_ms: float = 150.0,
        co_stimulate_rates: Optional[dict[int, float]] = None,
    ) -> SimulationResult:
        """Deliver biological PAM (reward) or PPL1 (punishment) teaching signal while KC eligibility traces are active."""
        da_stim = self.reinforcement.create_signal(
            valence=valence,
            intensity=intensity,
            duration_ms=duration_ms,
        )
        combined = dict(da_stim.poisson_rate_map)
        if co_stimulate_rates:
            for k, v in co_stimulate_rates.items():
                combined[k] = max(combined.get(k, 0.0), v)

        return self.engine.run(
            duration_ms=da_stim.duration_ms,
            poisson_rates_hz=combined,
            enable_plasticity=True,
        )

    def teach_image(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        valence: ValenceSignal,
        label: str = "image",
        stimulus_ms: float = 200.0,
        reinforcement_ms: float = 150.0,
        intensity: float = 1.0,
    ) -> InteractionTurn:
        """Execute a complete biological conditioning trial: present image -> decode -> deliver PAM/PPL1."""
        self.engine.reset_fast_dynamics(clear_traces=True)
        encoded = self.visual_encoder.encode(image, label=label)

        # Phase 1: Present visual stimulus (activates sparse visual KCs -> builds eligibility traces)
        sim_res = self.engine.run(
            duration_ms=stimulus_ms,
            poisson_rates_hz=encoded.poisson_rate_map,
            enable_plasticity=True,
        )
        decoded = self.decoder.decode(sim_res)

        # Phase 2: Deliver biological reinforcement via real PAM or PPL1 DANs while eligibility persists
        reinf_res = self.deliver_feedback(
            valence=valence,
            intensity=intensity,
            duration_ms=reinforcement_ms,
            co_stimulate_rates=encoded.poisson_rate_map,
        )

        turn = InteractionTurn(
            stimulus_label=label,
            modality="visual_teaching",
            response=decoded,
            sim_result=sim_res,
            feedback_valence=valence,
            reinforcement_result=reinf_res,
            mean_efficacy_delta=reinf_res.mean_efficacy_delta,
        )
        self._append_log(turn)
        return turn

    def save_memory(
        self,
        checkpoint_name: str,
        checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
        metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[Path, Path]:
        """Persist internal biological state (synaptic efficacy + neural dynamics) to disk."""
        return save_biological_state(
            state=self.engine.state,
            checkpoint_name=checkpoint_name,
            checkpoint_dir=checkpoint_dir,
            metadata=metadata,
        )

    def load_memory(
        self,
        checkpoint_name: str,
        checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    ) -> dict[str, Any]:
        """Restore previously learned biological state after verifying exact connectome fingerprint."""
        state, meta = load_biological_state(
            checkpoint_name=checkpoint_name,
            expected_connectome_fingerprint=self.graph.fingerprint,
            checkpoint_dir=checkpoint_dir,
        )
        self.engine.state = state
        self.engine.sync_weights_from_state()
        return meta

    def _append_log(self, turn: InteractionTurn) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sim_time_ms": round(self.engine.state.sim_time_ms, 2),
            "stimulus_label": turn.stimulus_label,
            "modality": turn.modality,
            "feedback_valence": turn.feedback_valence,
            "mean_efficacy_delta": round(turn.mean_efficacy_delta, 6),
            "decoded": turn.response.to_dict(),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

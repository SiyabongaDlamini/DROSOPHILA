"""FlySpeak: Two-Way Human-to-Fruit-Fly-Brain Neuro-Semantic Communication Protocol.

Because a real *Drosophila melanogaster* brain cannot parse English syntax or digital
bytes, FlySpeak translates human concepts, words, phrases, questions, and multimodal
visual+text prompts directly into the fly brain's native high-capacity sensory code:

1. **Human -> Brain (Combinatorial Antennal-Lobe Odor-Chord Encoding):**
   - Deterministic, zero-learning tokenization strips pure grammatical filler words
     (``is, the, a, do, you, ...``) while preserving content concepts.
   - Each content word hashes deterministically (SHA-256) to a sparse ``k = 4``
     combinatorial chord across the **80 real FlyWire v783 Antennal Lobe glomerulus
     PN types** (295 real ALPNs -> 4,599 real Olfactory Kenyon cells;
     ``C(80, 4) = 1,581,580`` unique chords).
   - Multi-word phrases (e.g. ``"safe berry"``, ``"poison spider"``) compose via
     biological odor-blend union superposition with Olsen et al. (2010) divisive
     antennal-lobe gain control (``rate / sqrt(n_tokens)``), enabling **zero-shot
     compositional generalization** to unseen phrases purely through overlapping
     real Olfactory Kenyon cell ensembles.
   - Optional 2D visual images pass simultaneously through the **12,965-neuron real
     FlyWire v783 Graded-Potential Optic Lobe** (``452 VPNs -> 578 Visual KCs``),
     converging with the Antennal Lobe semantic chord onto the SAME real MBONs and
     downstream Central-Brain decision neurons (``SMP / CRE / LAL / LH / FB / DN``).

2. **Brain -> Human (Read-Only Downstream Central-Brain Decoding):**
   - Strictly read-only, zero learned decoder weights: reads real downstream
     Central-Brain (``SMP / CRE / LAL / LH / FB / DN``) spike trains via
     ``CentralBrainResponseDecoder`` into a decision (``YES / APPROACH``,
     ``NO / AVOID``, ``UNCERTAIN / NOVEL``), confidence, novelty/familiarity state,
     and full 5-layer neural spike telemetry.

3. **Biological Teaching Loop:**
   - All learning occurs strictly inside real FlyWire v783 ``KC -> MBON`` synapses
     via biological ``PAM`` (reward) and ``PPL1`` (punishment) dopaminergic neurons
     and Handler et al. (Cell 2019) bidirectional ``Dop1R1``/``Dop1R2`` plasticity.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from PIL import Image

from digital_drosophila.biological_models.parameters import (
    DopaminePlasticityParameters,
    LIFNeuronParameters,
)
from digital_drosophila.connectome.central_brain import (
    CentralBrainCircuit,
    extract_bilateral_central_brain_circuit,
)
from digital_drosophila.memory.persistence import (
    DEFAULT_CHECKPOINT_DIR,
    load_biological_state,
    save_biological_state,
)
from digital_drosophila.output_decoding.central_brain_decoder import (
    CentralBrainBaseline,
    CentralBrainDecodedResponse,
    CentralBrainResponseDecoder,
)
from digital_drosophila.reinforcement.dopamine_signal import (
    BiologicalReinforcementController,
    ValenceSignal,
)
from digital_drosophila.sensory_encoding.graded_visual_encoder import GradedOpticVisualEncoder
from digital_drosophila.simulation.graded_optic_engine import GradedOpticParameters
from digital_drosophila.simulation.sparse_engine import SimulationResult, SparseLIFEngine


# Purely grammatical English filler words stripped before combinatorial glomerulus hashing
# (strictly syntactic — carries zero valence or semantic labels).
_GRAMMATICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "can", "could", "would", "should", "will", "shall",
        "you", "your", "i", "me", "my", "we", "our", "it", "its", "this", "that",
        "these", "those", "of", "to", "in", "on", "at", "by", "for", "with",
        "about", "from", "into", "as", "and", "or", "if", "what", "which", "who",
        "how", "please", "tell", "say", "think", "feel", "about", "there", "here",
    }
)


@dataclass(frozen=True)
class EncodedFlySpeakStimulus:
    """Deterministic sensory transduction of human text and/or 2D image into FlyWire PN rates."""

    raw_text: str
    tokens: tuple[str, ...]
    glomeruli_activated: tuple[str, ...]
    has_visual: bool
    visual_label: Optional[str]
    n_olfactory_pns_driven: int
    n_visual_pns_driven: int
    poisson_rate_map: dict[int, float]

    def summary(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "tokens": list(self.tokens),
            "glomeruli_activated": list(self.glomeruli_activated),
            "has_visual": self.has_visual,
            "visual_label": self.visual_label,
            "n_olfactory_pns_driven": self.n_olfactory_pns_driven,
            "n_visual_pns_driven": self.n_visual_pns_driven,
            "total_pns_driven": len(self.poisson_rate_map),
        }


@dataclass
class FlySpeakTurn:
    """Complete auditable record of one Human <-> Fruit-Fly-Brain communication turn."""

    turn_id: int
    mode: str                                 # "ask_text" | "teach_text" | "ask_multimodal" | "teach_multimodal"
    stimulus: EncodedFlySpeakStimulus
    response: CentralBrainDecodedResponse
    sim_result: SimulationResult
    valence_delivered: Optional[ValenceSignal] = None
    reinforcement_result: Optional[SimulationResult] = None
    mean_efficacy_delta: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "mode": self.mode,
            "stimulus": self.stimulus.summary(),
            "response": self.response.to_dict(),
            "valence_delivered": self.valence_delivered,
            "mean_efficacy_delta": round(self.mean_efficacy_delta, 6),
        }


class FlySpeakEncoder:
    """Zero-learning combinatorial encoder mapping human words to real FlyWire ALPN glomeruli."""

    def __init__(
        self,
        circuit: CentralBrainCircuit,
        glomeruli_per_word: int = 4,
        olfactory_rate_hz: float = 115.0,
        visual_encoder: Optional[GradedOpticVisualEncoder] = None,
    ) -> None:
        self.circuit = circuit
        self.glomeruli_per_word = int(glomeruli_per_word)
        self.olfactory_rate_hz = float(olfactory_rate_hz)
        self.visual_encoder = visual_encoder
        # Prefer canonical uniglomerular calyx-projecting ALPNs (Bates et al. 2020) that target
        # Olfactory Kenyon cells rather than non-calyx LH-only bypass neurons (e.g. M_vPNml50).
        calyx = circuit.cb_pops.calyx_glomerulus_names
        self._glomeruli = calyx if len(calyx) >= self.glomeruli_per_word else circuit.cb_pops.glomerulus_names
        if len(self._glomeruli) < self.glomeruli_per_word:
            raise ValueError("Not enough real FlyWire Antennal Lobe glomeruli for chord encoding.")

    @staticmethod
    def tokenize(text: str) -> tuple[str, ...]:
        """Extract deterministic lowercase content tokens, stripping syntactic filler words."""
        raw_tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not raw_tokens:
            return ()
        content = [t for t in raw_tokens if t not in _GRAMMATICAL_STOPWORDS]
        chosen = content if content else raw_tokens
        # Deduplicate while preserving order
        seen: set[str] = set()
        ordered: list[str] = []
        for tok in chosen:
            if tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        return tuple(ordered)

    def word_to_glomeruli(self, word: str) -> tuple[str, ...]:
        """Deterministically map a single token to ``k`` distinct real FlyWire ALPN glomeruli."""
        n_g = len(self._glomeruli)
        digest = hashlib.sha256(f"flyspeak_v1::{word.strip().lower()}".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little", signed=False)
        rng = np.random.default_rng(seed)
        picks = rng.choice(n_g, size=self.glomeruli_per_word, replace=False)
        return tuple(self._glomeruli[int(i)] for i in sorted(picks))

    def encode_text(
        self,
        text: str,
        active_rate_hz: Optional[float] = None,
    ) -> EncodedFlySpeakStimulus:
        """Encode a human word, phrase, or question as a real Antennal Lobe glomerulus chord."""
        tokens = self.tokenize(text)
        base_rate = float(self.olfactory_rate_hz if active_rate_hz is None else active_rate_hz)
        rate_map: dict[int, float] = {}
        active_gloms: set[str] = set()

        if tokens:
            # Olsen et al. (2010) antennal-lobe divisive gain control for multi-word odor blends:
            # prevents KC saturation when composing 2-4 words into a phrase while keeping each
            # word's constituent glomeruli strongly suprathreshold.
            gain_rate = base_rate / float(np.sqrt(len(tokens)))
            glom_to_pns = self.circuit.cb_pops.glomerulus_to_pn_indices
            for tok in tokens:
                for g_name in self.word_to_glomeruli(tok):
                    active_gloms.add(g_name)
                    for pn_idx in glom_to_pns[g_name]:
                        idx_i = int(pn_idx)
                        # Bounded blend superposition (overlapping glomeruli sum up to base_rate * 1.25)
                        rate_map[idx_i] = min(base_rate * 1.25, rate_map.get(idx_i, 0.0) + gain_rate)

        return EncodedFlySpeakStimulus(
            raw_text=text,
            tokens=tokens,
            glomeruli_activated=tuple(sorted(active_gloms)),
            has_visual=False,
            visual_label=None,
            n_olfactory_pns_driven=len(rate_map),
            n_visual_pns_driven=0,
            poisson_rate_map=rate_map,
        )

    def encode_multimodal(
        self,
        text: Optional[str] = None,
        image: Optional[Union[np.ndarray, Image.Image, Path, str]] = None,
        visual_label: str = "visual_input",
        active_rate_hz: Optional[float] = None,
        visual_rate_scale: float = 1.0,
    ) -> EncodedFlySpeakStimulus:
        """Simultaneously encode human text (ALPNs) + 2D image (Graded Optic Lobe VPNs)."""
        rate_map: dict[int, float] = {}
        tokens: tuple[str, ...] = ()
        gloms: tuple[str, ...] = ()
        n_olf = 0
        n_vis = 0
        raw_text = text or ""

        if text and text.strip():
            txt_stim = self.encode_text(text, active_rate_hz=active_rate_hz)
            tokens = txt_stim.tokens
            gloms = txt_stim.glomeruli_activated
            n_olf = txt_stim.n_olfactory_pns_driven
            rate_map.update(txt_stim.poisson_rate_map)

        has_vis = image is not None
        if image is not None:
            if self.visual_encoder is None:
                raise RuntimeError(
                    "Visual encoder not attached to FlySpeakEncoder. "
                    "Initialize FlySpeakBrainSession(enable_graded_optic=True)."
                )
            vis_stim = self.visual_encoder.encode(image, label=visual_label)
            n_vis = len(vis_stim.poisson_rate_map)
            for idx, r in vis_stim.poisson_rate_map.items():
                idx_i = int(idx)
                rate_map[idx_i] = rate_map.get(idx_i, 0.0) + float(r) * float(visual_rate_scale)

        return EncodedFlySpeakStimulus(
            raw_text=raw_text,
            tokens=tokens,
            glomeruli_activated=gloms,
            has_visual=has_vis,
            visual_label=visual_label if has_vis else None,
            n_olfactory_pns_driven=n_olf,
            n_visual_pns_driven=n_vis,
            poisson_rate_map=rate_map,
        )


class FlySpeakBrainSession:
    """High-level Two-Way Human <-> ~20,000-Neuron Real FlyWire Brain Communication Session.

    Combines verbatim:
    - Real FlyWire v783 Bilateral Optic-MB + Downstream Central-Brain & Descending Circuit
      (8,882 spiking neurons across ALPN, VPN, Optic, KC, APL, DAN, MBON, SMP, CRE, LAL, LH, FB, SIP, DN)
    - Optional 12,965-neuron real FlyWire v783 Graded-Potential Optic Lobe front-end
      (~19,655 unique real FlyWire v783 neurons total!)
    - Strictly biological dopaminergic PAM/PPL1 reinforcement & Handler (2019) Dop1R1/Dop1R2 plasticity
    - Strictly read-only downstream Central-Brain spike decoding
    """

    def __init__(
        self,
        circuit: Optional[CentralBrainCircuit] = None,
        lif_params: Optional[LIFNeuronParameters] = None,
        plasticity_params: Optional[DopaminePlasticityParameters] = None,
        enable_graded_optic: bool = True,
        optic_params: Optional[GradedOpticParameters] = None,
        glomeruli_per_word: int = 5,
        olfactory_rate_hz: float = 185.0,
        seed: int = 42,
        decision_margin: float = 0.02,
    ) -> None:
        self.circuit = circuit if circuit is not None else extract_bilateral_central_brain_circuit(use_cache=True)
        self.graph = self.circuit.graph

        # Physiological baseline depolarization matching Hige et al. (Neuron 2015: ~5-15 Hz
        # spontaneous MBON baseline) + subthreshold non-LH MB-downstream bias (SMP/CRE/LAL/FB/DN)
        # while keeping innate Lateral Horn (LH) neurons at resting potential -52.0 mV.
        self.lif_params = lif_params or LIFNeuronParameters(
            mbon_tonic_drive_mv=7.8,
            central_tonic_drive_mv=4.8,
        )
        self.plasticity_params = plasticity_params or DopaminePlasticityParameters(
            enabled=True,
            eta_ltd=0.26,
            eta_ltp_backward=0.10,
            dopamine_threshold=0.35,
            efficacy_max=1.75,
        )

        self.engine = SparseLIFEngine(
            graph=self.graph,
            lif_params=self.lif_params,
            plasticity_params=self.plasticity_params,
            seed=seed,
            central_tonic_indices=self.circuit.cb_pops.non_lh_downstream,
        )

        self.visual_encoder: Optional[GradedOpticVisualEncoder] = None
        if enable_graded_optic:
            self.visual_encoder = GradedOpticVisualEncoder(
                mb_graph=self.graph,
                params=optic_params or GradedOpticParameters(),
            )

        self.encoder = FlySpeakEncoder(
            circuit=self.circuit,
            glomeruli_per_word=glomeruli_per_word,
            olfactory_rate_hz=olfactory_rate_hz,
            visual_encoder=self.visual_encoder,
        )
        self.decoder = CentralBrainResponseDecoder(
            circuit=self.circuit,
            decision_margin=decision_margin,
        )
        # Balanced PAM (274 DANs) vs PPL1 (24 DANs) stimulation rates
        self.reinforcement = BiologicalReinforcementController(
            self.graph,
            reward_rate_hz=145.0,
            punishment_rate_hz=135.0,
        )
        self.turn_log: list[FlySpeakTurn] = []
        self._turn_counter = 0

    @property
    def total_unique_neurons(self) -> int:
        """Total unique real FlyWire v783 neurons active across Graded Optic + Spiking MB + Central Brain."""
        if self.visual_encoder is None:
            return self.graph.n_neurons
        return int(len(np.union1d(self.graph.root_ids, self.visual_encoder.optic_graph.root_ids)))

    def calibrate_baseline(
        self,
        probe_words: tuple[str, ...] = ("alpha_probe", "beta_probe", "gamma_probe delta_probe", "epsilon_probe zeta_probe"),
        duration_ms: float = 200.0,
    ) -> CentralBrainBaseline:
        """Measure global naive Central-Brain & MBON baseline rates before any teaching (zero labels)."""
        naive_sims: list[SimulationResult] = []
        for w in probe_words:
            stim = self.encoder.encode_text(w)
            self.engine.reset_fast_dynamics(clear_traces=True)
            res = self.engine.run(
                duration_ms=duration_ms,
                poisson_rates_hz=stim.poisson_rate_map,
                enable_plasticity=False,
            )
            naive_sims.append(res)
        self.engine.reset_fast_dynamics(clear_traces=True)
        return self.decoder.calibrate_baseline(naive_sims)

    def _run_probe(
        self,
        stim: EncodedFlySpeakStimulus,
        mode: str,
        duration_ms: float = 200.0,
        allow_plasticity: bool = False,
        reset_before: bool = True,
    ) -> FlySpeakTurn:
        if reset_before:
            self.engine.reset_fast_dynamics(clear_traces=True)
        sim = self.engine.run(
            duration_ms=duration_ms,
            poisson_rates_hz=stim.poisson_rate_map,
            enable_plasticity=allow_plasticity,
        )
        resp = self.decoder.decode(sim)
        self._turn_counter += 1
        turn = FlySpeakTurn(
            turn_id=self._turn_counter,
            mode=mode,
            stimulus=stim,
            response=resp,
            sim_result=sim,
            mean_efficacy_delta=sim.mean_efficacy_delta,
        )
        self.turn_log.append(turn)
        return turn

    def _run_teach(
        self,
        stim: EncodedFlySpeakStimulus,
        mode: str,
        valence: ValenceSignal,
        stimulus_ms: float = 200.0,
        reinforcement_ms: float = 150.0,
        dan_intensity: float = 1.0,
        deliver_dopamine: bool = True,
        backward_prime_ms: float = 0.0,
    ) -> FlySpeakTurn:
        """Present stimulus -> prime KC eligibility -> deliver real PAM/PPL1 dopamine burst."""
        eff_valence: ValenceSignal = valence if deliver_dopamine else "neutral"
        self.engine.reset_fast_dynamics(clear_traces=True)

        # Optional Handler (2019) backward Dop1R2 priming (US -> CS) on the OPPOSITE compartment
        # when reversal or strong bidirectional plasticity is desired.
        if backward_prime_ms > 0.0 and eff_valence in ("reward", "punishment") and self.plasticity_params.eta_ltp_backward > 0.0:
            opp_valence: ValenceSignal = "punishment" if eff_valence == "reward" else "reward"
            opp_sig = self.reinforcement.create_signal(
                opp_valence, intensity=dan_intensity * 0.75, duration_ms=backward_prime_ms
            )
            self.engine.run(
                duration_ms=backward_prime_ms,
                poisson_rates_hz=opp_sig.poisson_rate_map,
                enable_plasticity=True,
            )

        # Phase 1: Present stimulus (KCs spike & accumulate biological Ca2+ eligibility trace)
        sim_stim = self.engine.run(
            duration_ms=stimulus_ms,
            poisson_rates_hz=stim.poisson_rate_map,
            enable_plasticity=True,
        )
        resp = self.decoder.decode(sim_stim)

        # Phase 2: Deliver biological PAM (reward) or PPL1 (punishment) dopaminergic burst
        reinf_sim: Optional[SimulationResult] = None
        eff_delta = sim_stim.mean_efficacy_delta
        if eff_valence in ("reward", "punishment"):
            sig = self.reinforcement.create_signal(
                eff_valence, intensity=dan_intensity, duration_ms=reinforcement_ms
            )
            # Combine faint stimulus tail with phasic DAN burst (forward CS -> US overlap)
            combined_map = dict(sig.poisson_rate_map)
            for idx, r in stim.poisson_rate_map.items():
                combined_map[idx] = combined_map.get(idx, 0.0) + 0.35 * r
            reinf_sim = self.engine.run(
                duration_ms=reinforcement_ms,
                poisson_rates_hz=combined_map,
                enable_plasticity=True,
            )
            eff_delta += reinf_sim.mean_efficacy_delta
        else:
            # Strict No-DA control: identical elapsed simulation duration without dopamine
            reinf_sim = self.engine.run(
                duration_ms=reinforcement_ms,
                poisson_rates_hz={idx: 0.35 * r for idx, r in stim.poisson_rate_map.items()},
                enable_plasticity=True,
            )
            eff_delta += reinf_sim.mean_efficacy_delta

        self._turn_counter += 1
        turn = FlySpeakTurn(
            turn_id=self._turn_counter,
            mode=mode,
            stimulus=stim,
            response=resp,
            sim_result=sim_stim,
            valence_delivered=eff_valence,
            reinforcement_result=reinf_sim,
            mean_efficacy_delta=eff_delta,
        )
        self.turn_log.append(turn)
        return turn

    def ask_text(self, text: str, duration_ms: float = 200.0) -> FlySpeakTurn:
        """Ask the fruit fly brain a human word, phrase, or question (pure read-only inference)."""
        stim = self.encoder.encode_text(text)
        return self._run_probe(stim, mode="ask_text", duration_ms=duration_ms, allow_plasticity=False)

    def teach_text(
        self,
        text: str,
        valence: ValenceSignal,
        stimulus_ms: float = 200.0,
        reinforcement_ms: float = 150.0,
        dan_intensity: float = 1.0,
        deliver_dopamine: bool = True,
        backward_prime_ms: float = 0.0,
    ) -> FlySpeakTurn:
        """Teach a human word or concept using real biological PAM (reward) or PPL1 (punishment)."""
        stim = self.encoder.encode_text(text)
        return self._run_teach(
            stim=stim,
            mode="teach_text",
            valence=valence,
            stimulus_ms=stimulus_ms,
            reinforcement_ms=reinforcement_ms,
            dan_intensity=dan_intensity,
            deliver_dopamine=deliver_dopamine,
            backward_prime_ms=backward_prime_ms,
        )

    def ask_multimodal(
        self,
        text: Optional[str] = None,
        image: Optional[Union[np.ndarray, Image.Image, Path, str]] = None,
        visual_label: str = "visual_input",
        duration_ms: float = 200.0,
        visual_rate_scale: float = 1.0,
    ) -> FlySpeakTurn:
        """Query the brain simultaneously with human text (ALPN) and a 2D image (Graded Optic Lobe)."""
        stim = self.encoder.encode_multimodal(
            text=text,
            image=image,
            visual_label=visual_label,
            visual_rate_scale=visual_rate_scale,
        )
        return self._run_probe(stim, mode="ask_multimodal", duration_ms=duration_ms, allow_plasticity=False)

    def teach_multimodal(
        self,
        valence: ValenceSignal,
        text: Optional[str] = None,
        image: Optional[Union[np.ndarray, Image.Image, Path, str]] = None,
        visual_label: str = "visual_input",
        stimulus_ms: float = 200.0,
        reinforcement_ms: float = 150.0,
        dan_intensity: float = 1.0,
        deliver_dopamine: bool = True,
        visual_rate_scale: float = 1.0,
        backward_prime_ms: float = 0.0,
    ) -> FlySpeakTurn:
        """Teach a multimodal (text + visual) experience via real PAM/PPL1 dopamine."""
        stim = self.encoder.encode_multimodal(
            text=text,
            image=image,
            visual_label=visual_label,
            visual_rate_scale=visual_rate_scale,
        )
        return self._run_teach(
            stim=stim,
            mode="teach_multimodal",
            valence=valence,
            stimulus_ms=stimulus_ms,
            reinforcement_ms=reinforcement_ms,
            dan_intensity=dan_intensity,
            deliver_dopamine=deliver_dopamine,
            backward_prime_ms=backward_prime_ms,
        )

    def save_memory(
        self,
        checkpoint_name: str,
        checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
        metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[Path, Path]:
        """Persist strictly internal biological synaptic efficacy + neural state with SHA-256 verification."""
        extra = dict(metadata or {})
        extra["baseline"] = {
            "cb_approach_hz": self.decoder.baseline.cb_approach_hz,
            "cb_avoidance_hz": self.decoder.baseline.cb_avoidance_hz,
            "mbon_approach_hz": self.decoder.baseline.mbon_approach_hz,
            "mbon_avoidance_hz": self.decoder.baseline.mbon_avoidance_hz,
            "mbon_total_hz": self.decoder.baseline.mbon_total_hz,
            "calibrated": self.decoder.baseline.calibrated,
        }
        return save_biological_state(
            self.engine.state,
            checkpoint_name=checkpoint_name,
            checkpoint_dir=checkpoint_dir,
            metadata=extra,
        )

    def load_memory(
        self,
        checkpoint_name: str,
        checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    ) -> dict[str, Any]:
        """Reload biological memory state and verify immutable FlyWire connectome fingerprint."""
        loaded_state, meta = load_biological_state(
            checkpoint_name=checkpoint_name,
            expected_connectome_fingerprint=self.graph.fingerprint,
            checkpoint_dir=checkpoint_dir,
        )
        self.engine.state = loaded_state
        self.engine.sync_weights_from_state()
        um = meta.get("user_metadata", {}) if isinstance(meta, dict) else {}
        if isinstance(um.get("baseline"), dict):
            b = um["baseline"]
            self.decoder.baseline = CentralBrainBaseline(
                cb_approach_hz=float(b.get("cb_approach_hz", 1.0)),
                cb_avoidance_hz=float(b.get("cb_avoidance_hz", 1.0)),
                mbon_approach_hz=float(b.get("mbon_approach_hz", 1.0)),
                mbon_avoidance_hz=float(b.get("mbon_avoidance_hz", 1.0)),
                mbon_total_hz=float(b.get("mbon_total_hz", 1.0)),
                calibrated=bool(b.get("calibrated", False)),
            )
        return meta

    def status_summary(self) -> dict[str, Any]:
        st = self.engine.state
        pl = st.synaptic_efficacy[self.graph.plastic_edge_mask]
        return {
            "circuit": self.circuit.summary(),
            "total_unique_real_flywire_neurons": self.total_unique_neurons,
            "graded_optic_enabled": self.visual_encoder is not None,
            "graded_optic_neurons": (
                int(self.visual_encoder.optic_graph.n_neurons) if self.visual_encoder is not None else 0
            ),
            "sim_time_ms": round(st.sim_time_ms, 2),
            "turns_completed": self._turn_counter,
            "baseline_calibrated": self.decoder.baseline.calibrated,
            "plastic_efficacy_mean": round(float(np.mean(pl)), 5) if len(pl) else 1.0,
            "plastic_efficacy_min": round(float(np.min(pl)), 5) if len(pl) else 1.0,
            "plastic_efficacy_max": round(float(np.max(pl)), 5) if len(pl) else 1.0,
            "plastic_edges_modified": int(np.sum(np.abs(pl - 1.0) > 0.01)),
        }

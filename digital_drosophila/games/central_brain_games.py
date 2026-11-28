"""Closed-Loop Multimodal Contextual Choice Game driven by the Real FlyWire Central Brain.

Design
------
Each round presents two multimodal cards (Option A vs. Option B) where EVERY card combines:
- A 2D visual pattern processed through the 12,965-neuron real FlyWire v783 Graded Optic Lobe
  (-> 452 VPNs -> 578 Visual KCs)
- A human semantic word cue processed through FlySpeak's 80-glomerulus Antennal Lobe PN
  combinatorial code (-> 295 ALPNs -> 4,599 Olfactory KCs)

Both modalities converge simultaneously onto the SAME real FlyWire v783 MBONs and downstream
Central-Brain decision circuits (SMP, CRE, LAL, LH, FB/CX, SIP/SLP, DN).

Decision & Learning Rule (Zero Backprop, Zero Learned Decoder Weights)
----------------------------------------------------------------------
1. The brain evaluates Option A and Option B independently (``enable_plasticity=False``).
2. The chosen card is strictly ``argmax`` of the read-only **downstream Central-Brain**
   ``cb_valence_index`` (decoded from real SMP/CRE/LAL/LH/FB/DN spike trains).
3. Strictly biological reinforcement is delivered ONLY for the brain's chosen outcome:
   - Correct choice -> real **PAM** dopaminergic reward burst paired with the chosen card.
   - Incorrect choice -> real **PPL1** dopaminergic punishment burst paired with the chosen card
     (with optional Handler 2019 backward Dop1R2 priming during rule-reversal recovery).
4. Mid-game ``flip_rules()`` inverts the rewarding vs. punishing contingencies to test
   online cognitive flexibility and reversal adaptation against a Strict No-DA control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from digital_drosophila.communication.flyspeak import FlySpeakBrainSession, FlySpeakTurn
from digital_drosophila.sensory_encoding.visual_encoder import make_benchmark_patterns


@dataclass(frozen=True)
class MultimodalCard:
    """One game option combining a 2D visual pattern and a human semantic cue word."""

    card_id: str
    word: str
    visual_name: str
    image: np.ndarray
    initial_is_rewarding: bool


@dataclass
class GameRoundRecord:
    """Auditable record of one closed-loop multimodal game round."""

    round_idx: int
    rules_flipped: bool
    option_a_id: str
    option_b_id: str
    option_a_word: str
    option_b_word: str
    option_a_cb_valence: float
    option_b_cb_valence: float
    option_a_mbon_valence: float
    option_b_mbon_valence: float
    chosen_slot: str                  # "A" | "B"
    chosen_card_id: str
    chosen_word: str
    correct: bool
    valence_delivered: str            # "reward" | "punishment" | "neutral"
    cb_margin: float                  # |V_A - V_B|
    mean_efficacy_delta: float
    chosen_region_spikes: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "rules_flipped": self.rules_flipped,
            "option_a": {
                "card_id": self.option_a_id,
                "word": self.option_a_word,
                "cb_valence": round(self.option_a_cb_valence, 4),
                "mbon_valence": round(self.option_a_mbon_valence, 4),
            },
            "option_b": {
                "card_id": self.option_b_id,
                "word": self.option_b_word,
                "cb_valence": round(self.option_b_cb_valence, 4),
                "mbon_valence": round(self.option_b_mbon_valence, 4),
            },
            "chosen_slot": self.chosen_slot,
            "chosen_card_id": self.chosen_card_id,
            "chosen_word": self.chosen_word,
            "correct": self.correct,
            "valence_delivered": self.valence_delivered,
            "cb_margin": round(self.cb_margin, 4),
            "mean_efficacy_delta": round(self.mean_efficacy_delta, 6),
            "chosen_region_spikes": dict(self.chosen_region_spikes),
        }


def default_multimodal_deck(size: int = 16) -> list[MultimodalCard]:
    """Four distinct multimodal cards combining high-contrast 2D shapes + human words."""
    pats = make_benchmark_patterns(size=size)
    return [
        MultimodalCard(
            card_id="card_nectar",
            word="nectar",
            visual_name="top_bright",
            image=pats["top_bright"],
            initial_is_rewarding=True,
        ),
        MultimodalCard(
            card_id="card_bloom",
            word="bloom",
            visual_name="left_bright",
            image=pats["left_bright"],
            initial_is_rewarding=True,
        ),
        MultimodalCard(
            card_id="card_toxin",
            word="toxin",
            visual_name="bottom_bright",
            image=pats["bottom_bright"],
            initial_is_rewarding=False,
        ),
        MultimodalCard(
            card_id="card_spark",
            word="spark",
            visual_name="right_bright",
            image=pats["right_bright"],
            initial_is_rewarding=False,
        ),
    ]


class MultimodalContextualChoiceGame:
    """Closed-loop 2AFC multimodal choice game with mid-game rule reversal."""

    def __init__(
        self,
        session: FlySpeakBrainSession,
        deck: Optional[list[MultimodalCard]] = None,
        deliver_dopamine: bool = True,
        seed: int = 101,
        use_visual: bool = True,
        backward_prime_on_error_ms: float = 50.0,
    ) -> None:
        self.session = session
        self.deck = deck if deck is not None else default_multimodal_deck()
        self.deliver_dopamine = bool(deliver_dopamine)
        self.rng = np.random.default_rng(seed)
        self.use_visual = bool(use_visual and session.visual_encoder is not None)
        self.backward_prime_on_error_ms = float(backward_prime_on_error_ms)
        self.rules_flipped: bool = False
        self.history: list[GameRoundRecord] = []

    def is_rewarding(self, card: MultimodalCard) -> bool:
        return (not card.initial_is_rewarding) if self.rules_flipped else card.initial_is_rewarding

    def flip_rules(self) -> bool:
        """Invert rewarding vs. punishing contingencies mid-game."""
        self.rules_flipped = not self.rules_flipped
        return self.rules_flipped

    def _eval_card(self, card: MultimodalCard, duration_ms: float = 180.0) -> FlySpeakTurn:
        if self.use_visual:
            return self.session.ask_multimodal(
                text=card.word,
                image=card.image,
                visual_label=card.visual_name,
                duration_ms=duration_ms,
            )
        return self.session.ask_text(card.word, duration_ms=duration_ms)

    def _teach_card(
        self,
        card: MultimodalCard,
        valence: str,
        stimulus_ms: float = 180.0,
        reinforcement_ms: float = 140.0,
        backward_prime_ms: float = 0.0,
    ) -> FlySpeakTurn:
        if self.use_visual:
            return self.session.teach_multimodal(
                valence=valence,  # type: ignore[arg-type]
                text=card.word,
                image=card.image,
                visual_label=card.visual_name,
                stimulus_ms=stimulus_ms,
                reinforcement_ms=reinforcement_ms,
                deliver_dopamine=self.deliver_dopamine,
                backward_prime_ms=backward_prime_ms,
            )
        return self.session.teach_text(
            text=card.word,
            valence=valence,  # type: ignore[arg-type]
            stimulus_ms=stimulus_ms,
            reinforcement_ms=reinforcement_ms,
            deliver_dopamine=self.deliver_dopamine,
            backward_prime_ms=backward_prime_ms,
        )

    def play_round(
        self,
        stimulus_ms: float = 180.0,
        reinforcement_ms: float = 140.0,
        learn_from_outcome: bool = True,
    ) -> GameRoundRecord:
        """Run one closed-loop round: present 2 cards -> Central-Brain choice -> biological DA."""
        good_cards = [c for c in self.deck if self.is_rewarding(c)]
        bad_cards = [c for c in self.deck if not self.is_rewarding(c)]
        good_c = good_cards[int(self.rng.integers(0, len(good_cards)))]
        bad_c = bad_cards[int(self.rng.integers(0, len(bad_cards)))]

        # Randomize Left (A) vs Right (B) slot so positional bias is strictly zero
        if bool(self.rng.integers(0, 2)):
            opt_a, opt_b = good_c, bad_c
        else:
            opt_a, opt_b = bad_c, good_c

        turn_a = self._eval_card(opt_a, duration_ms=stimulus_ms)
        turn_b = self._eval_card(opt_b, duration_ms=stimulus_ms)

        va = turn_a.response.cb_valence_index
        vb = turn_b.response.cb_valence_index
        margin = abs(va - vb)

        # Strictly biological argmax on downstream Central-Brain valence (tie-break randomly)
        if abs(va - vb) < 1e-6:
            choose_a = bool(self.rng.integers(0, 2))
        else:
            choose_a = va > vb

        chosen_slot = "A" if choose_a else "B"
        chosen_card = opt_a if choose_a else opt_b
        chosen_turn = turn_a if choose_a else turn_b
        correct = self.is_rewarding(chosen_card)

        eff_delta = 0.0
        delivered = "neutral"
        if learn_from_outcome:
            target_val = "reward" if correct else "punishment"
            delivered = target_val if self.deliver_dopamine else "neutral"
            # On an incorrect choice (especially right after rule reversal), mild backward Dop1R2
            # priming models biological RPE-driven extinction of the obsolete association!
            bp_ms = self.backward_prime_on_error_ms if (not correct and self.deliver_dopamine) else 0.0
            t_teach = self._teach_card(
                chosen_card,
                valence=target_val,
                stimulus_ms=stimulus_ms,
                reinforcement_ms=reinforcement_ms,
                backward_prime_ms=bp_ms,
            )
            eff_delta = t_teach.mean_efficacy_delta

        rec = GameRoundRecord(
            round_idx=len(self.history) + 1,
            rules_flipped=self.rules_flipped,
            option_a_id=opt_a.card_id,
            option_b_id=opt_b.card_id,
            option_a_word=opt_a.word,
            option_b_word=opt_b.word,
            option_a_cb_valence=va,
            option_b_cb_valence=vb,
            option_a_mbon_valence=turn_a.response.mbon_valence_index,
            option_b_mbon_valence=turn_b.response.mbon_valence_index,
            chosen_slot=chosen_slot,
            chosen_card_id=chosen_card.card_id,
            chosen_word=chosen_card.word,
            correct=correct,
            valence_delivered=delivered,
            cb_margin=margin,
            mean_efficacy_delta=eff_delta,
            chosen_region_spikes=dict(chosen_turn.response.region_spikes),
        )
        self.history.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        n = len(self.history)
        n_correct = sum(1 for r in self.history if r.correct)
        pre_flip = [r for r in self.history if not r.rules_flipped]
        post_flip = [r for r in self.history if r.rules_flipped]
        return {
            "total_rounds": n,
            "total_correct": n_correct,
            "overall_accuracy": round(n_correct / max(1, n), 4),
            "rules_flipped": self.rules_flipped,
            "pre_flip_rounds": len(pre_flip),
            "pre_flip_accuracy": round(sum(1 for r in pre_flip if r.correct) / max(1, len(pre_flip)), 4),
            "post_flip_rounds": len(post_flip),
            "post_flip_accuracy": round(sum(1 for r in post_flip if r.correct) / max(1, len(post_flip)), 4),
            "deliver_dopamine": self.deliver_dopamine,
            "use_visual": self.use_visual,
        }

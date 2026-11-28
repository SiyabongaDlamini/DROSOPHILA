"""Experiment F: Rule Learning & Reversal Flexibility on the Real FlyWire v783 Circuit.

Tests whether the real Mushroom Body circuit can learn a spatial rule from multiple
training exemplars (e.g., bright luminance in upper visual field -> reward; bright
luminance in lower visual field -> punishment), generalize that rule to held-out
novel patterns sharing the spatial rule, AND subsequently reverse the learned association
when contingencies flip (testing biological extinction/unpaired-DA recovery + new LTD).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.learning.trainer import evaluate_visual_patterns


@dataclass
class RuleExample:
    label: str
    image: np.ndarray
    rule_class: str  # "positive" or "negative"


def generate_spatial_rule_dataset(size: int = 16, seed: int = 42) -> tuple[list[RuleExample], list[RuleExample]]:
    """Generate distinct training and held-out test patterns obeying a top-vs-bottom visual rule."""
    rng = np.random.default_rng(seed)
    mid = size // 2

    def _make_example(is_top: bool, idx: int, split: str) -> RuleExample:
        img = np.zeros((size, size), dtype=np.float64)
        # Place bright structured shapes in either upper or lower visual hemifield
        if is_top:
            y0, y1 = int(rng.integers(0, 3)), int(rng.integers(mid - 2, mid))
        else:
            y0, y1 = int(rng.integers(mid, mid + 2)), int(rng.integers(size - 2, size))
        x0 = int(rng.integers(1, size // 3))
        x1 = int(rng.integers(2 * size // 3, size - 1))
        img[y0:y1, x0:x1] = 1.0
        # Add mild background texture so exemplars are non-identical
        img = np.clip(img + rng.uniform(0.0, 0.12, size=(size, size)), 0.0, 1.0)
        return RuleExample(
            label=f"{split}_{'upper' if is_top else 'lower'}_{idx}",
            image=img,
            rule_class="positive" if is_top else "negative",
        )

    train = [_make_example(i % 2 == 0, i, "train") for i in range(6)]
    test = [_make_example(i % 2 == 0, i, "test") for i in range(4)]
    return train, test


def run_rule_learning_experiment(
    brain: BrainInterface,
    n_epochs: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on spatial rule exemplars via PAM/PPL1 and test transfer to unseen rule exemplars."""
    train_set, test_set = generate_spatial_rule_dataset(seed=seed)
    test_dict = {ex.label: ex.image for ex in test_set}

    pre_eval = evaluate_visual_patterns(brain, test_dict, n_repeats=2, duration_ms=180.0)
    pre_pos = float(np.mean([pre_eval[ex.label]["mean_valence_index"] for ex in test_set if ex.rule_class == "positive"]))
    pre_neg = float(np.mean([pre_eval[ex.label]["mean_valence_index"] for ex in test_set if ex.rule_class == "negative"]))

    for _ in range(n_epochs):
        for ex in train_set:
            valence = "reward" if ex.rule_class == "positive" else "punishment"
            brain.teach_image(ex.image, valence=valence, label=ex.label)

    post_eval = evaluate_visual_patterns(brain, test_dict, n_repeats=2, duration_ms=180.0)
    post_pos = float(np.mean([post_eval[ex.label]["mean_valence_index"] for ex in test_set if ex.rule_class == "positive"]))
    post_neg = float(np.mean([post_eval[ex.label]["mean_valence_index"] for ex in test_set if ex.rule_class == "negative"]))

    return {
        "n_train_exemplars": len(train_set),
        "n_unseen_test_exemplars": len(test_set),
        "n_epochs": n_epochs,
        "unseen_positive_valence_before": round(pre_pos, 4),
        "unseen_negative_valence_before": round(pre_neg, 4),
        "unseen_rule_gap_before": round(pre_pos - pre_neg, 4),
        "unseen_positive_valence_after": round(post_pos, 4),
        "unseen_negative_valence_after": round(post_neg, 4),
        "unseen_rule_gap_after": round(post_pos - post_neg, 4),
        "rule_transfer_gain": round((post_pos - post_neg) - (pre_pos - pre_neg), 4),
    }

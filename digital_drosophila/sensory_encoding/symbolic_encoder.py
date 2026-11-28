"""Fixed deterministic symbolic/text-to-sensory transducer for real FlyWire projection neurons.

Strictly an external sensory transducer: deterministically hashes text tokens or discrete
symbols into sparse combinatorial activation of real projection neurons (analogous to
odorant-receptor activation across antennal lobe projection neurons). Contains ZERO
learning, ZERO answer memory, and ZERO task logic.
"""

from __future__ import annotations

import hashlib
import numpy as np

from digital_drosophila.connectome.loader import ConnectomeGraph


class SymbolicSensoryEncoder:
    """Deterministic sparse combinatorial encoder onto real FlyWire sensory projection pathways."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        pathway: str = "olfactory",
        active_fraction: float = 0.20,
        rate_hz: float = 110.0,
    ) -> None:
        self.graph = graph
        self.pathway = pathway
        self.active_fraction = float(active_fraction)
        self.rate_hz = float(rate_hz)

        if pathway == "olfactory" and len(graph.populations.olfactory_inputs) > 0:
            self.channel_indices = graph.populations.olfactory_inputs
        elif pathway == "visual" and len(graph.populations.visual_inputs) > 0:
            self.channel_indices = graph.populations.visual_inputs
        else:
            self.channel_indices = graph.populations.all_kc_inputs

    def encode_symbol(self, token: str) -> dict[int, float]:
        """Map an arbitrary symbol or text string deterministically to a sparse firing rate map."""
        digest = hashlib.sha256(token.strip().lower().encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)

        n_channels = len(self.channel_indices)
        k = max(5, int(round(n_channels * self.active_fraction)))
        chosen = rng.choice(self.channel_indices, size=min(k, n_channels), replace=False)
        return {int(idx): self.rate_hz for idx in chosen}

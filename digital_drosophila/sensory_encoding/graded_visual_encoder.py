"""Drop-in sensory encoder adapter using the real FlyWire v783 3-hop Graded-Potential Optic Lobe.

Exposes the exact same ``.encode(image, label)`` interface as ``RetinotopicVisualEncoder``
so ``BrainInterface``, ``train_associative_discrimination``, ``train_multiclass_visual``,
``PatternChoiceGame``, and the FastAPI platform can run end-to-end through the real
Lappalainen et al. (Nature 2024) graded-potential optic lobe front-end without code duplication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from digital_drosophila.connectome.loader import ConnectomeGraph
from digital_drosophila.connectome.optic_lobe import (
    GradedOpticLobeGraph,
    extract_graded_optic_lobe_circuit,
)
from digital_drosophila.sensory_encoding.visual_encoder import EncodedVisualStimulus
from digital_drosophila.simulation.graded_optic_engine import (
    GradedOpticLobeEngine,
    GradedOpticParameters,
    GradedOpticResponse,
)


class GradedOpticVisualEncoder:
    """Translates 2D images via real FlyWire v783 3-hop graded optic lobe dynamics into VPN Poisson rates."""

    def __init__(
        self,
        mb_graph: ConnectomeGraph,
        optic_graph: GradedOpticLobeGraph | None = None,
        params: GradedOpticParameters | None = None,
    ) -> None:
        self.mb_graph = mb_graph
        self.optic_graph = (
            optic_graph
            if optic_graph is not None
            else extract_graded_optic_lobe_circuit(mb_graph, use_cache=True)
        )
        self.params = params or GradedOpticParameters()
        self.optic_engine = GradedOpticLobeEngine(
            optic_graph=self.optic_graph,
            target_mb_graph=mb_graph,
            params=self.params,
        )
        self.last_response: GradedOpticResponse | None = None

    def encode(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        label: str = "unnamed_image",
    ) -> EncodedVisualStimulus:
        """Process image through 3-hop graded FlyWire optic lobe and return VPN spike-rate stimulus."""
        resp = self.optic_engine.process_image(image, label=label)
        self.last_response = resp

        indices = np.array(sorted(resp.vpn_poisson_rate_map.keys()), dtype=np.int32)
        rates = np.array([resp.vpn_poisson_rate_map[int(i)] for i in indices], dtype=np.float64)
        return EncodedVisualStimulus(
            label=label,
            image_shape=tuple(np.asarray(image).shape[:2]) if isinstance(image, np.ndarray) else self.params.grid_size,
            grid_shape=self.params.grid_size,
            neuron_indices=indices,
            rates_hz=rates,
            poisson_rate_map=resp.vpn_poisson_rate_map,
        )

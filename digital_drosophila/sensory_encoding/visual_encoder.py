"""Biologically grounded visual sensory encoding onto real FlyWire v783 visual input neurons.

Translates 2D grayscale images into Poisson firing-rate vectors injected strictly into
real FlyWire visual projection / visual-to-KC neurons ordered by their actual 3D
anatomical coordinates (``pos_x, pos_y, pos_z``).

Engineering vs. Biology Distinction
-----------------------------------
Because our subcircuit begins at visual projection / visual-to-KC neurons rather than
all 77,541 optic lobe photoreceptors + lamina/medulla interneurons, this encoder acts
as a fixed, deterministic retinotopic ON/OFF contrast front-end (analogous to lamina/medulla
spatial filtering) and NEVER performs learned classification or feature training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from digital_drosophila.connectome.loader import ConnectomeGraph


@dataclass(frozen=True)
class EncodedVisualStimulus:
    """Result of encoding a 2D image into biological visual-neuron Poisson firing rates."""

    label: str
    image_shape: tuple[int, int]
    grid_shape: tuple[int, int]
    neuron_indices: np.ndarray      # Global graph neuron indices receiving stimulation
    rates_hz: np.ndarray            # Firing rates (Hz) aligned with neuron_indices
    poisson_rate_map: dict[int, float]


class RetinotopicVisualEncoder:
    """Maps 2D images onto spatially ordered real FlyWire visual input neurons (ON/OFF channels)."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        max_rate_hz: float = 120.0,
        baseline_rate_hz: float = 0.0,
        grid_size: tuple[int, int] = (8, 8),
        use_on_off_channels: bool = True,
        pathway: str = "visual",
    ) -> None:
        self.graph = graph
        self.max_rate_hz = float(max_rate_hz)
        self.baseline_rate_hz = float(baseline_rate_hz)
        self.grid_size = grid_size
        self.use_on_off_channels = use_on_off_channels
        self.pathway = pathway

        if pathway == "optic" and graph.populations.optic_inputs is not None and len(graph.populations.optic_inputs) > 0:
            vis_idx = graph.populations.optic_inputs
        else:
            vis_idx = graph.populations.visual_inputs
        if len(vis_idx) == 0:
            raise ValueError("ConnectomeGraph contains no visual/optic input neurons.")
        # Prefer excitatory (cholinergic) visual/optic channels so bright visual features
        # uniformly excite downstream pathways rather than co-activating inhibitory interneurons.
        if "effective_nt" in graph.annotations.columns:
            exc_vis = np.array(
                [i for i in vis_idx if str(graph.annotations.iloc[i]["effective_nt"]).lower() == "acetylcholine"],
                dtype=np.int32,
            )
            if len(exc_vis) >= 32:
                vis_idx = exc_vis
        self.visual_indices = vis_idx

        # Map each real visual input neuron's 3D FlyWire position (pos_x, pos_y) onto an
        # evenly tiled 2D retinotopic plane via rank/quantile normalization. This strictly
        # preserves real anatomical spatial ordering while preventing dense optic-tract
        # bundles from leaving parts of the visual field unsampled.
        coords = graph.annotations.iloc[vis_idx][["pos_x", "pos_y"]].fillna(0.0).to_numpy(dtype=np.float64)
        n_vis = len(vis_idx)
        rank_x = np.argsort(np.argsort(coords[:, 0])).astype(np.float64) / max(1, n_vis)
        rank_y = np.argsort(np.argsort(coords[:, 1])).astype(np.float64) / max(1, n_vis)

        h, w = grid_size
        gy = np.clip((rank_y * h).astype(int), 0, h - 1)
        gx = np.clip((rank_x * w).astype(int), 0, w - 1)
        self._rf_flat_idx = gy * w + gx

        # Alternate real neurons within each spatial neighborhood into ON (bright-preferring)
        # and OFF (dark-preferring) channels, analogous to Drosophila L1 (ON) / L2 (OFF) pathways.
        self._is_on_channel = (np.arange(len(vis_idx)) % 2) == 0

    def preprocess_image(self, image: Union[np.ndarray, Image.Image, Path, str]) -> np.ndarray:
        """Convert an image array, PIL Image, or file path into a normalized [0, 1] 2D float grid."""
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("L")
            arr = np.asarray(img, dtype=np.float64)
        elif isinstance(image, Image.Image):
            arr = np.asarray(image.convert("L"), dtype=np.float64)
        else:
            arr = np.asarray(image, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr.mean(axis=-1)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}")

        if arr.max() > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)

        # Resize cleanly to receptive-field grid via PIL Lanczos/bilinear resampling
        pil_resized = Image.fromarray((arr * 255.0).astype(np.uint8)).resize(
            (self.grid_size[1], self.grid_size[0]), resample=Image.Resampling.BILINEAR
        )
        return np.asarray(pil_resized, dtype=np.float64) / 255.0

    def encode(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        label: str = "unnamed_image",
    ) -> EncodedVisualStimulus:
        """Encode a 2D image into biological firing rates on real FlyWire visual input neurons."""
        grid = self.preprocess_image(image)
        flat = grid.ravel()
        sampled = flat[self._rf_flat_idx]

        if self.use_on_off_channels:
            # ON neurons fire strongly for bright pixels (>0.5); OFF neurons fire for dark pixels (<0.5)
            on_act = np.clip((sampled - 0.5) * 2.0, 0.0, 1.0)
            off_act = np.clip((0.5 - sampled) * 2.0, 0.0, 1.0)
            activations = np.where(self._is_on_channel, on_act, off_act)
        else:
            activations = sampled

        rates = self.baseline_rate_hz + activations * (self.max_rate_hz - self.baseline_rate_hz)
        rate_map = {
            int(idx): float(r)
            for idx, r in zip(self.visual_indices, rates)
            if r > 0.0
        }
        return EncodedVisualStimulus(
            label=label,
            image_shape=tuple(np.asarray(image).shape[:2]) if isinstance(image, np.ndarray) else self.grid_size,
            grid_shape=self.grid_size,
            neuron_indices=self.visual_indices.copy(),
            rates_hz=rates,
            poisson_rate_map=rate_map,
        )


def make_benchmark_patterns(size: int = 16) -> dict[str, np.ndarray]:
    """Generate canonical high-contrast 2D visual patterns for Experiments A–G."""
    yy, xx = np.mgrid[0:size, 0:size]
    mid = size / 2.0

    horizontal = ((yy // (size // 4)) % 2 == 0).astype(np.float64)
    vertical = ((xx // (size // 4)) % 2 == 0).astype(np.float64)
    checker = (((yy // (size // 4)) + (xx // (size // 4))) % 2 == 0).astype(np.float64)
    diagonal = (((xx + yy) // (size // 4)) % 2 == 0).astype(np.float64)
    top_bright = (yy < mid).astype(np.float64)
    bottom_bright = (yy >= mid).astype(np.float64)
    left_bright = (xx < mid).astype(np.float64)
    right_bright = (xx >= mid).astype(np.float64)
    ring = ((np.hypot(xx - mid + 0.5, yy - mid + 0.5) >= size * 0.22)
            & (np.hypot(xx - mid + 0.5, yy - mid + 0.5) <= size * 0.44)).astype(np.float64)
    cross = ((np.abs(xx - mid + 0.5) < size * 0.16) | (np.abs(yy - mid + 0.5) < size * 0.16)).astype(np.float64)

    return {
        "horizontal_bars": horizontal,
        "vertical_bars": vertical,
        "checkerboard": checker,
        "diagonal_stripes": diagonal,
        "top_bright": top_bright,
        "bottom_bright": bottom_bright,
        "left_bright": left_bright,
        "right_bright": right_bright,
        "ring": ring,
        "cross": cross,
    }

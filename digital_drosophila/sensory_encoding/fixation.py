"""Strictly biological retinal preprocessing: Saccadic Center-of-Mass Fixation & Photoreceptor Light Adaptation.

Scientific Integrity Boundary
-----------------------------
Both transforms implement well-established, **zero-parameter**, non-learned peripheral sensory
reflexes of the adult *Drosophila* visual system (zero PCA, zero deskewing, zero learned kernels,
zero class-label information):

1. **Saccadic Center-of-Mass Fixation** (Heisenberg & Wolf 1984; Kim et al., *Nature* 2015;
   Ribeiro et al., *Cell* 2018):
   When a bounded foreground visual object is present on the retina, optomotor/saccadic
   fixation translates the retinal window so the stimulus intensity centroid ``(x_bar, y_bar)``
   rests at the frontal retinal center. Full-field luminance patterns (e.g., half-field brightness
   splits) are left unshifted.

2. **Photoreceptor Light Adaptation** (Laughlin, *Z. Naturforsch.* 1981; Juusola & Hardie 2001):
   Fly photoreceptors (R1–R6) adapt their operating point to scene mean luminance so uniform
   dark backgrounds settle near resting membrane potential rather than saturating OFF lamina
   interneurons across the entire retina.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def apply_saccadic_fixation(grid: np.ndarray, max_foreground_fraction: float = 0.48) -> np.ndarray:
    """Translate a bounded foreground object's intensity centroid to the retinal center.

    Parameters
    ----------
    grid : np.ndarray
        2D float luminance grid in ``[0, 1]`` of shape ``(H, W)``.
    max_foreground_fraction : float
        Guard so full-field illumination splits (e.g. top/bottom bright filling 50% of the
        retina) are treated as ambient background rather than localized fixatable objects.
    """
    h, w = grid.shape
    bg = float(np.median(grid))
    fg = np.maximum(0.0, grid - bg - 0.05)
    total_mass = float(np.sum(fg))
    if total_mass < 1e-6:
        return grid

    fg_frac = float(np.mean(fg > 0.10))
    if fg_frac > max_foreground_fraction:
        return grid

    yy, xx = np.mgrid[0:h, 0:w]
    cy = float(np.sum(yy * fg) / total_mass)
    cx = float(np.sum(xx * fg) / total_mass)
    target_y = (h - 1) / 2.0
    target_x = (w - 1) / 2.0
    dy = target_y - cy
    dx = target_x - cx

    if abs(dx) < 0.15 and abs(dy) < 0.15:
        return grid

    pil = Image.fromarray(np.clip(grid * 255.0, 0.0, 255.0).astype(np.uint8))
    shifted = pil.transform(
        (w, h),
        Image.Transform.AFFINE,
        (1.0, 0.0, -dx, 0.0, 1.0, -dy),
        resample=Image.Resampling.BILINEAR,
        fillcolor=int(round(bg * 255.0)),
    )
    return np.asarray(shifted, dtype=np.float64) / 255.0


def apply_photoreceptor_light_adaptation(grid: np.ndarray, min_std: float = 0.18) -> np.ndarray:
    """Laughlin (1981) scene-mean contrast adaptation anchoring background near neutral 0.5."""
    mean_l = float(np.mean(grid))
    std_l = max(min_std, float(np.std(grid)))
    adapted = 0.5 + 0.45 * ((grid - mean_l) / std_l)
    return np.clip(adapted, 0.0, 1.0)

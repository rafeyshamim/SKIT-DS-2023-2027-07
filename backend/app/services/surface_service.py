"""Triangle surfaces of a CT volume for the 3D viewer.

Simple thresholds, no trained model: everything above -500 HU is tissue, and air that is
enclosed by the body is shown as lungs. It is a picture, not a measured segmentation.
"""

import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import ndimage

TISSUE_HU = -500.0
MAX_CELLS = 80  # per axis, keeps the answer small
MIN_LUNG_ML = 50.0


def _mesh(mask: np.ndarray, spacing: Sequence[float]) -> Dict[str, Any]:
    from skimage.measure import marching_cubes

    smooth = ndimage.gaussian_filter(np.pad(mask, 2).astype(np.float32), 0.7)
    vertices, faces, _, _ = marching_cubes(smooth, level=0.5, spacing=tuple(spacing))
    z, y, x = vertices.T
    # Viewer axes: x to the patient's left, y to the head, z to the front
    return {
        "vertices": np.round(np.stack([x, z, -y], axis=1), 1).tolist(),
        "faces": faces.tolist(),
    }


def build_surfaces(volume_hu: np.ndarray, spacing_mm: Sequence[float]) -> List[Dict[str, Any]]:
    """Returns the layers [{name, color, hidden, vertices, faces}], sizes in mm."""
    if min(volume_hu.shape) < 2:
        return []  # one slice has no surface
    steps = [math.ceil(n / MAX_CELLS) for n in volume_hu.shape]
    small = volume_hu[:: steps[0], :: steps[1], :: steps[2]]
    spacing = [s * step for s, step in zip(spacing_mm, steps)]

    labels, count = ndimage.label(small > TISSUE_HU)
    if count == 0:
        return []
    body = labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
    filled = np.stack([ndimage.binary_fill_holes(plane) for plane in body])

    labels, _ = ndimage.label(filled & ~body)
    sizes_ml = np.bincount(labels.ravel()) * float(np.prod(spacing)) / 1000.0
    sizes_ml[0] = 0.0
    lungs = (sizes_ml >= MIN_LUNG_ML)[labels]

    parts = []
    if lungs.any():
        parts.append({"name": "Lungs", "color": "#e0928c", "hidden": False, **_mesh(lungs, spacing)})
    parts.append({"name": "Body surface", "color": "#c9b8a8", "hidden": bool(parts), **_mesh(filled, spacing)})
    return parts

"""Preprocessing shared by training (`scripts/train_nodule_model.py`) and the backend.

The model was trained on NoduleMNIST3D: cubes of 28 x 28 x 28 voxels with 1 mm spacing,
a nodule in the middle, grey values 0-255. Everything the backend sends to the
model has to look the same, so both sides use the functions in this file.
"""

from typing import Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

CROP_SIZE = 28
CROP_SPACING_MM = 1.0

# Hounsfield range that is mapped to grey values 0-255 for CT volumes. MedMNIST does not
# document the range used for NoduleMNIST3D, so this is an ASSUMPTION. It fits the data: the
# two main peaks of the training images (grey 23 and 189) become -896 HU and +31 HU, which are
# usual values for lung and soft tissue. The range has no effect on 28x28x28 crops with grey
# values 0-255, because those are converted to HU and back with the same formula.
HU_MIN = -1024.0
HU_MAX = 400.0


def grey_to_unit(grey: np.ndarray) -> np.ndarray:
    """Grey values 0-255 -> float32 values 0-1 (the input of the model)."""
    return np.asarray(grey, dtype=np.float32) / 255.0


def grey_to_hu(grey: np.ndarray) -> np.ndarray:
    return grey_to_unit(grey) * (HU_MAX - HU_MIN) + HU_MIN


def hu_to_unit(volume_hu: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(volume_hu, dtype=np.float32), HU_MIN, HU_MAX)
    return ((clipped - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32)


def is_nodule_crop(volume: np.ndarray) -> bool:
    """True for an array in the format of the training data (28x28x28, grey values 0-255)."""
    return volume.shape == (CROP_SIZE,) * 3 and float(volume.min()) >= 0.0 and float(volume.max()) <= 255.0


def volume_centre(shape: Sequence[int]) -> Tuple[float, float, float]:
    return tuple((n - 1) / 2.0 for n in shape)


def extract_crop(
    volume_hu: np.ndarray,
    centre_voxel: Sequence[float],
    spacing_mm: Sequence[float],
) -> np.ndarray:
    """Cuts a 28 mm cube around `centre_voxel` (z, y, x), resampled to 1 mm voxels.

    Voxels outside the volume are filled with air. Returns values 0-1.
    """
    offsets = (np.arange(CROP_SIZE) - (CROP_SIZE - 1) / 2.0) * CROP_SPACING_MM
    axes = [c + offsets / s for c, s in zip(centre_voxel, spacing_mm)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"))
    crop_hu = map_coordinates(volume_hu.astype(np.float32), coords, order=1, mode="constant", cval=HU_MIN)
    return hu_to_unit(crop_hu)


def project_map_to_grid(
    crop_map: np.ndarray,
    centre_voxel: Sequence[float],
    spacing_mm: Sequence[float],
    volume_shape: Sequence[int],
    grid_shape: Sequence[int],
) -> np.ndarray:
    """Places a map of the crop into a grid that covers the whole volume (0 outside the crop)."""
    full = CROP_SIZE * CROP_SPACING_MM
    axes = []
    for axis in range(3):
        voxel = np.linspace(0, volume_shape[axis] - 1, grid_shape[axis])
        mm = (voxel - centre_voxel[axis]) * spacing_mm[axis]
        cells = crop_map.shape[axis]
        position = (mm / full + 0.5) * cells - 0.5
        inside = np.abs(mm) <= full / 2.0
        axes.append(np.where(inside, np.clip(position, 0, cells - 1), -10.0))
    coords = np.stack(np.meshgrid(*axes, indexing="ij"))
    return map_coordinates(crop_map.astype(np.float32), coords, order=1, mode="constant", cval=0.0)

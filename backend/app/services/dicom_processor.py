"""Reads uploaded CT scans and prepares them for the viewer and the model.

An uploaded file is either read completely or refused with `UnreadableScanError`.
Uploaded files are never replaced by made-up image data. The only computer-made volume is the
demo scan of `POST /scans/sample`; its scan ID starts with `DEMO_`.
"""

import os
import zlib
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

from app.core.config import settings
from app.core.logging import logger
from app.ml.nodule_preprocessing import grey_to_hu, is_nodule_crop

DEMO_PREFIX = "DEMO_"
DEFAULT_SPACING_MM = (1.25, 0.703125, 0.703125)  # z, y, x; only used if the file gives no spacing
NIFTI_ENDINGS = (".nii", ".nii.gz")


class UnreadableScanError(ValueError):
    """The uploaded file holds no CT volume that this software can read."""


def _metadata(scan_uid: str, shape: Tuple[int, ...], spacing_mm=None, **extra: Any) -> Dict[str, Any]:
    """Facts about a volume. What the file does not say stays None."""
    z, y, x = spacing_mm or DEFAULT_SPACING_MM
    return {
        "scan_uid": scan_uid,
        "series_instance_uid": None,
        "study_instance_uid": None,
        "scanner_manufacturer": None,
        "slice_count": int(shape[0]),
        "rows": int(shape[1]),
        "columns": int(shape[2]),
        "slice_thickness_mm": float(z),
        "pixel_spacing": [float(y), float(x)],
        "spacing_from_file": spacing_mm is not None,
        "window_center": -600.0,  # lung window of the viewer
        "window_width": 1500.0,
        **extra,
    }


def _positive(value: Any) -> bool:
    return value is not None and np.isfinite(float(value)) and float(value) > 0


def _slice_position(ds: Any) -> float:
    """Position of a slice along the axis of the scan, in mm."""
    position, orientation = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient")
    if position is not None and len(position) == 3:
        if orientation is not None and len(orientation) == 6:
            row, column = np.array(orientation[:3], float), np.array(orientation[3:], float)
            return float(np.dot(np.cross(row, column), np.array(position, float)))
        return float(position[2])
    for tag in ("SliceLocation", "InstanceNumber"):
        if ds.get(tag) is not None:
            return float(ds.get(tag))
    return 0.0


def _read_dicom(paths: List[str], scan_uid: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reads the DICOM images among `paths`. With several series, the one with most slices is used."""
    import pydicom
    from pydicom.errors import InvalidDicomError

    series: Dict[Any, List[Any]] = defaultdict(list)
    other_modality = None
    for path in paths:
        try:
            ds = pydicom.dcmread(path)
        except (InvalidDicomError, OSError, EOFError):
            continue
        if "PixelData" not in ds:
            continue
        if ds.get("Modality") not in (None, "", "CT"):
            other_modality = ds.Modality
            continue
        series[(ds.get("SeriesInstanceUID"), ds.get("Rows"), ds.get("Columns"))].append(ds)
    if not series:
        if other_modality:
            raise UnreadableScanError(f"This is a DICOM file of type {other_modality}. Only CT scans can be used.")
        raise UnreadableScanError("No CT images were found in the file.")

    slices = sorted(max(series.values(), key=len), key=_slice_position)
    first = slices[0]
    planes = []
    for ds in slices:
        try:
            pixels = ds.pixel_array.astype(np.float32)
        except Exception as exc:
            raise UnreadableScanError(f"The image data of the DICOM file cannot be decoded: {exc}") from exc
        if int(ds.get("SamplesPerPixel", 1)) != 1:
            raise UnreadableScanError("The DICOM file holds a colour image, not a CT scan.")
        planes.append(pixels * float(ds.get("RescaleSlope", 1.0)) + float(ds.get("RescaleIntercept", 0.0)))
    # A DICOM file holds one slice, or all slices of a scan (multi-frame)
    volume = planes[0] if planes[0].ndim == 3 and len(planes) == 1 else None
    if volume is None:
        if any(plane.ndim != 2 for plane in planes):
            raise UnreadableScanError("Several multi-frame DICOM files in one upload are not supported.")
        volume = np.stack(planes)

    # The distance between slices comes from their positions; SliceThickness can differ from it
    gap = None
    if len(slices) > 1 and all(ds.get("ImagePositionPatient") is not None for ds in slices):
        gap = float(np.median(np.diff([_slice_position(ds) for ds in slices])))
    if not _positive(gap):
        gap = first.get("SpacingBetweenSlices") or first.get("SliceThickness")
    in_plane = first.get("PixelSpacing")
    spacing = None
    if _positive(gap) and in_plane is not None and all(_positive(v) for v in in_plane):
        spacing = (float(gap), float(in_plane[0]), float(in_plane[1]))

    scanner = " ".join(str(first.get(tag)) for tag in ("Manufacturer", "ManufacturerModelName") if first.get(tag))
    return volume, _metadata(
        scan_uid, volume.shape, spacing,
        series_instance_uid=str(first.get("SeriesInstanceUID") or "") or None,
        study_instance_uid=str(first.get("StudyInstanceUID") or "") or None,
        scanner_manufacturer=scanner or None,
        rescale_slope=float(first.get("RescaleSlope", 1.0)),
        rescale_intercept=float(first.get("RescaleIntercept", 0.0)),
    )


def _read_nifti(path: str, scan_uid: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reads a NIfTI volume and turns it into the DICOM axis order: z to the head, y to the back, x to the left."""
    import nibabel as nib

    try:
        image = nib.load(path)
        if len(image.shape) == 4 and image.shape[3] == 1:
            image = image.slicer[..., 0]
        if len(image.shape) != 3:
            raise UnreadableScanError(f"The NIfTI file must hold one 3D volume, but its shape is {image.shape}.")
        image = nib.as_closest_canonical(image)  # x to the right, y to the front, z to the head
        data = np.asanyarray(image.dataobj, dtype=np.float32)
        x, y, z = (float(v) for v in image.header.get_zooms()[:3])
    except UnreadableScanError:
        raise
    except Exception as exc:
        raise UnreadableScanError(f"The NIfTI file cannot be read: {exc}") from exc
    volume = np.ascontiguousarray(data[::-1, ::-1, :].transpose(2, 1, 0))
    spacing = (z, y, x) if all(_positive(v) for v in (z, y, x)) else None
    return volume, _metadata(scan_uid, volume.shape, spacing)


def _read_npy(path: str, scan_uid: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    try:
        volume = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise UnreadableScanError(f"The .npy file cannot be read: {exc}") from exc
    if volume.ndim != 3 or not np.issubdtype(volume.dtype, np.number):
        raise UnreadableScanError(f"The .npy file must hold a 3D array of numbers, but its shape is {volume.shape}.")
    if is_nodule_crop(volume):
        # Same format as the training data (MedMNIST): 1 mm voxels, grey values 0-255
        return grey_to_hu(volume), _metadata(scan_uid, volume.shape, (1.0, 1.0, 1.0), is_nodule_crop=True)
    return volume.astype(np.float32), _metadata(scan_uid, volume.shape)


def _demo_volume(scan_uid: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Computer-made chest volume for the demo button. Every result made from it says so.

    The noise depends only on the scan ID, so the same scan always gives the same volume.
    """
    rng = np.random.default_rng(zlib.crc32(scan_uid.encode()))
    # Air = -1000 HU, Lung Parenchyma = -800 to -600 HU, Soft Tissue = +40 HU, Bone/Ribs = +700 HU
    z_dim, y_dim, x_dim = 32, 128, 128
    volume_hu = np.full((z_dim, y_dim, x_dim), -1000.0, dtype=np.float32)  # Background air

    # Create elliptical body contour (Soft tissue, +40 HU)
    zz, yy, xx = np.meshgrid(
        np.linspace(0, 1, z_dim),
        np.linspace(-1, 1, y_dim),
        np.linspace(-1, 1, x_dim),
        indexing="ij"
    )
    body_mask = (yy / 0.85) ** 2 + (xx / 0.90) ** 2 <= 1.0
    volume_hu[body_mask] = 40.0

    # Create ribs / spine bone (+700 HU)
    rib_ring = ((yy / 0.83) ** 2 + (xx / 0.88) ** 2 >= 0.90) & body_mask
    volume_hu[rib_ring] = 700.0

    # Spine (posterior oval)
    spine_mask = ((yy - 0.65) ** 2 + (xx / 0.35) ** 2 <= 0.04) & body_mask
    volume_hu[spine_mask] = 850.0

    # Left and Right Lungs (-700 HU)
    right_lung = (((yy + 0.05) / 0.55) ** 2 + ((xx + 0.45) / 0.35) ** 2 <= 1.0) & body_mask
    left_lung = (((yy + 0.05) / 0.55) ** 2 + ((xx - 0.45) / 0.35) ** 2 <= 1.0) & body_mask
    volume_hu[right_lung] = -720.0 + rng.normal(0, 15, size=volume_hu[right_lung].shape)
    volume_hu[left_lung] = -720.0 + rng.normal(0, 15, size=volume_hu[left_lung].shape)

    # Inject a realistic solid pulmonary nodule in right upper/mid lobe (+80 HU soft tissue density)
    # Centered at relative voxel coords: z ~ 0.55, y ~ 0.05, x ~ -0.40
    nodule_z_center = int(z_dim * 0.55)
    nodule_y_center = int(y_dim * 0.52)
    nodule_x_center = int(x_dim * 0.30)
    nodule_radius = 4

    for dz in range(-nodule_radius, nodule_radius + 1):
        for dy in range(-nodule_radius, nodule_radius + 1):
            for dx in range(-nodule_radius, nodule_radius + 1):
                if dz*dz + dy*dy + dx*dx <= nodule_radius*nodule_radius:
                    nz, ny, nx = nodule_z_center + dz, nodule_y_center + dy, nodule_x_center + dx
                    if 0 <= nz < z_dim and 0 <= ny < y_dim and 0 <= nx < x_dim:
                        volume_hu[nz, ny, nx] = 85.0 + rng.normal(0, 5)

    return volume_hu, _metadata(
        scan_uid, volume_hu.shape, DEFAULT_SPACING_MM,
        scanner_manufacturer="None (computer-made demo volume)",
        is_synthetic=True,
        injected_lesion_voxel=[nodule_z_center, nodule_y_center, nodule_x_center],
    )


class DicomProcessor:
    """
    Handles 3D CT scan volumetric reconstruction, Hounsfield Unit (HU) calibration,
    tissue windowing, resampling, and preprocessing for 3D CNN inference.
    """

    @staticmethod
    def load_and_reconstruct_volume(file_path: str, scan_uid: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reads a 3D volume from a folder (extracted ZIP, subfolders included), a DICOM file,
        a NIfTI file or a .npy array.
        Returns:
            volume_hu: 3D float32 numpy array in Hounsfield Units [Depth, Height, Width]
            metadata: facts about the scan, see `_metadata`
        Raises:
            UnreadableScanError: the file holds no CT volume
        """
        logger.info(f"Reconstructing 3D volume for scan {scan_uid} from {file_path}")
        if scan_uid.startswith(DEMO_PREFIX):
            return _demo_volume(scan_uid)

        if os.path.isdir(file_path):
            files = sorted(
                os.path.join(folder, name)
                for folder, _, names in os.walk(file_path) if "__MACOSX" not in folder
                for name in names if not name.startswith(".")
            )
            nifti = [name for name in files if name.lower().endswith(NIFTI_ENDINGS)]
            if len(nifti) > 1:
                raise UnreadableScanError("The ZIP holds more than one NIfTI file. Please upload one scan at a time.")
            volume, metadata = _read_nifti(nifti[0], scan_uid) if nifti else _read_dicom(files, scan_uid)
        elif not os.path.isfile(file_path):
            raise UnreadableScanError("The uploaded file is no longer on the server. Please upload it again.")
        elif file_path.lower().endswith(NIFTI_ENDINGS):
            volume, metadata = _read_nifti(file_path, scan_uid)
        elif file_path.lower().endswith(".npy"):
            volume, metadata = _read_npy(file_path, scan_uid)
        else:
            volume, metadata = _read_dicom([file_path], scan_uid)

        if volume.size == 0 or not np.isfinite(volume).all():
            raise UnreadableScanError("The file holds empty or invalid image values.")
        return volume, metadata

    @staticmethod
    def apply_windowing(volume_hu: np.ndarray, window_center: float = -600.0, window_width: float = 1500.0) -> np.ndarray:
        """
        Applies clinical windowing to convert Hounsfield Units into [0.0, 1.0] normalized range.
        Default: Lung window (WL = -600, WW = 1500) -> range [-1350, +150]
        """
        lower = window_center - (window_width / 2.0)
        upper = window_center + (window_width / 2.0)
        windowed = np.clip(volume_hu, lower, upper)
        normalized = (windowed - lower) / (upper - lower)
        return normalized.astype(np.float32)

    @staticmethod
    def resize_volume_3d(volume: np.ndarray, target_shape: Tuple[int, int, int] = (32, 64, 64)) -> np.ndarray:
        """
        Resizes 3D volume [D, H, W] to target input shape using trilinear interpolation.
        """
        orig_d, orig_h, orig_w = volume.shape
        target_d, target_h, target_w = target_shape

        if (orig_d, orig_h, orig_w) == (target_d, target_h, target_w):
            return volume

        # Fast coordinate grid mapping for trilinear sampling
        d_indices = np.linspace(0, orig_d - 1, target_d).astype(np.int32)
        h_indices = np.linspace(0, orig_h - 1, target_h).astype(np.int32)
        w_indices = np.linspace(0, orig_w - 1, target_w).astype(np.int32)

        resized = volume[np.ix_(d_indices, h_indices, w_indices)]
        return resized.astype(np.float32)

    @classmethod
    def process_and_save_pipeline(cls, file_path: str, scan_uid: str) -> Tuple[str, Dict[str, Any], Tuple[int, ...]]:
        """
        Full end-to-end preprocessing pipeline:
        1. Load & reconstruct 3D volume in HU
        2. Apply lung windowing and normalization
        3. Standardize dimensions to (32, 64, 64)
        4. Save to processed_volume_path (.npy)
        """
        volume_hu, metadata = cls.load_and_reconstruct_volume(file_path, scan_uid)
        windowed_norm = cls.apply_windowing(
            volume_hu,
            window_center=metadata.get("window_center", -600.0),
            window_width=metadata.get("window_width", 1500.0)
        )
        
        target_shape = settings.TARGET_VOLUME_SHAPE[1:]  # (32, 64, 64)
        standardized_volume = cls.resize_volume_3d(windowed_norm, target_shape=target_shape)
        
        # Add channel dimension: (1, 32, 64, 64)
        model_input_tensor = np.expand_dims(standardized_volume, axis=0)

        processed_path = os.path.join(settings.PROCESSED_DIR, f"{scan_uid}_volume.npy")
        np.save(processed_path, model_input_tensor)
        logger.info(f"Saved standardized 3D volume to {processed_path} with shape {model_input_tensor.shape}")

        return processed_path, metadata, standardized_volume.shape


dicom_processor = DicomProcessor()

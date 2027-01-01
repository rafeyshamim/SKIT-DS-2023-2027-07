"""Nodule classification service (3D CNN, ONNX Runtime).

The model answers one question: does this 28 x 28 x 28 mm crop around a lung nodule look
benign or malignant? It was trained on NoduleMNIST3D with `scripts/train_nodule_model.py`;
the measured results are in `app/model_files/nodule_cnn_metrics.json`.

The model is a crop classifier, NOT a detector: it cannot find nodules in a full CT scan.
For a full scan the caller should give the position of the nodule. If the model files are
missing, `ModelNotAvailableError` is raised. There is no fallback result.
"""

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.config import settings
from app.core.logging import logger
from app.models.nosql.inference_payload import InferencePayloadDocument
from app.models.sql.inference import RiskLevelEnum
from app.ml.nodule_preprocessing import (
    CROP_SIZE,
    CROP_SPACING_MM,
    extract_crop,
    project_map_to_grid,
    volume_centre,
)

# Runs stored with this version were made before a trained model existed (fixed rules).
PLACEHOLDER_MODEL_VERSION = "v1.2.0"

MODEL_SCOPE = (
    "Classifies one 28x28x28 mm crop around a lung nodule as benign or malignant. "
    "It is not a detector and does not search the scan for nodules. Not for medical use."
)

HEATMAP_GRID = 16


class ModelNotAvailableError(RuntimeError):
    """The trained model files are missing or cannot be loaded."""


class NoduleClassifier:
    """Loads the ONNX file and its metrics file, and runs the network."""

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir or settings.MODEL_DIR
        self.weights_path = os.path.join(self.model_dir, "nodule_cnn.onnx")
        self.info_path = os.path.join(self.model_dir, "nodule_cnn_metrics.json")
        self.session = None
        self.info: Dict[str, Any] = {}
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        self.load()

    @property
    def is_loaded(self) -> bool:
        return self.session is not None

    def load(self) -> bool:
        with self._lock:
            if self.session is not None:
                return True
            try:
                for path in (self.weights_path, self.info_path):
                    if not os.path.isfile(path):
                        raise FileNotFoundError(f"Model file not found: {os.path.basename(path)}")
                import onnxruntime as ort

                with open(self.info_path, encoding="utf-8") as handle:
                    info = json.load(handle)
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                session = ort.InferenceSession(self.weights_path, options, providers=["CPUExecutionProvider"])
                self.info, self.session, self.load_error = info, session, None
                logger.info(f"Loaded {self.name} {self.version} from {self.weights_path}")
            except Exception as exc:
                self.load_error = str(exc)
                logger.error(f"Nodule model is not available: {exc}")
        return self.is_loaded

    @property
    def name(self) -> Optional[str]:
        return self.info.get("model_name")

    @property
    def version(self) -> Optional[str]:
        return self.info.get("model_version")

    @property
    def classes(self) -> List[str]:
        return list(self.info.get("classes", []))

    @property
    def threshold(self) -> float:
        return float(self.info["decision_threshold"])

    def predict(self, crops: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """crops: (batch, 28, 28, 28), values 0-1. Returns malignant scores and activation maps."""
        if not self.is_loaded and not self.load():
            raise ModelNotAvailableError(f"The trained nodule model is not available. {self.load_error}")
        crops = np.asarray(crops, dtype=np.float32)
        if crops.ndim != 4 or crops.shape[1:] != (CROP_SIZE,) * 3:
            raise ValueError(f"Expected crops of shape (batch, 28, 28, 28), got {crops.shape}")
        logits, maps = self.session.run(["malignant_logit", "activation_map"], {"crop": crops[:, None]})
        return 1.0 / (1.0 + np.exp(-logits)), maps


class ModelService:
    """Keeps one loaded model for the whole process."""

    def __init__(self):
        self.model = NoduleClassifier()
        self.is_warmed_up = False
        self.warmup_duration_ms: Optional[float] = None

    @property
    def is_loaded(self) -> bool:
        return self.model.is_loaded

    def ensure_available(self) -> None:
        if not self.model.is_loaded and not self.model.load():
            raise ModelNotAvailableError(f"The trained nodule model is not available. {self.model.load_error}")

    def warmup(self) -> float:
        start = time.time()
        self.model.predict(np.zeros((1, CROP_SIZE, CROP_SIZE, CROP_SIZE), dtype=np.float32))
        self.warmup_duration_ms = round((time.time() - start) * 1000.0, 2)
        self.is_warmed_up = True
        return self.warmup_duration_ms

    def run_inference(
        self,
        volume_hu: np.ndarray,
        metadata: Dict[str, Any],
        scan_id: int,
        inference_run_id: int,
        nodule_centre_voxel: Optional[Sequence[float]] = None,
    ) -> Tuple[str, float, RiskLevelEnum, float, InferencePayloadDocument]:
        """Classifies one crop of the volume.

        Returns prediction, score of the predicted class, risk level, time in ms and the
        document for MongoDB.
        """
        start = time.time()
        self.ensure_available()
        warnings: List[str] = []

        spacing = [float(metadata["slice_thickness_mm"]), *[float(v) for v in metadata["pixel_spacing"]]]
        if metadata.get("is_nodule_crop"):
            spacing = [CROP_SPACING_MM] * 3
        elif not metadata.get("spacing_from_file"):
            warnings.append(
                "The file gave no voxel spacing. A default spacing was assumed, so the size of the crop may be wrong."
            )

        if metadata.get("is_synthetic"):
            warnings.insert(0,
                "The input is a computer-made demo volume, not a patient scan. The result has no meaning for a patient.")

        depth_mm = volume_hu.shape[0] * spacing[0]
        if volume_hu.shape[0] == 1:
            raise ValueError("The scan has only one slice. The model needs a 3D scan: upload the full series as a ZIP.")
        if depth_mm < CROP_SIZE * CROP_SPACING_MM:
            warnings.append(
                f"The scan covers only {depth_mm:g} mm from top to bottom. The model needs 28 mm, so the rest was "
                "filled with air. The result is not reliable."
            )

        if nodule_centre_voxel is not None:
            centre, source = tuple(float(v) for v in nodule_centre_voxel), "given_position"
            if any(not 0 <= c <= n - 1 for c, n in zip(centre, volume_hu.shape)):
                raise ValueError(f"nodule_center_voxel {list(centre)} is outside the volume {list(volume_hu.shape)}")
        elif metadata.get("is_nodule_crop"):
            centre, source = volume_centre(volume_hu.shape), "whole_nodule_crop"
        elif metadata.get("injected_lesion_voxel"):
            centre, source = tuple(float(v) for v in metadata["injected_lesion_voxel"]), "demo_nodule_position"
        else:
            centre, source = volume_centre(volume_hu.shape), "volume_centre"
            warnings.append(
                "No nodule position was given, so the centre of the volume was classified. The model does not search "
                "for nodules. Send nodule_center_voxel (z, y, x) to classify a real nodule."
            )

        crop = extract_crop(volume_hu, centre, spacing)
        scores, maps = self.model.predict(crop[None])
        malignant = float(scores[0])

        benign_name, malignant_name = self.model.classes
        is_malignant = malignant >= self.model.threshold
        prediction = malignant_name if is_malignant else benign_name
        malignant = round(malignant, 4)
        probabilities = {benign_name: round(1.0 - malignant, 4), malignant_name: malignant}
        # Direct translation of the class for the user interface. It is not a clinical risk score.
        risk_level = RiskLevelEnum.HIGH if is_malignant else RiskLevelEnum.LOW

        # Class activation map: where the network saw evidence for "malignant", relative
        # to the strongest place in this crop. Shown on the display volume (32 x 64 x 64).
        positive = np.maximum(maps[0], 0.0)
        if positive.max() > 0:
            positive = positive / positive.max()
        display_depth = settings.TARGET_VOLUME_SHAPE[1]
        grid = project_map_to_grid(
            positive, centre, spacing, volume_hu.shape, (display_depth, HEATMAP_GRID, HEATMAP_GRID)
        )
        grid = np.clip(grid, 0.0, 1.0)

        duration_ms = round((time.time() - start) * 1000.0, 2)
        document = InferencePayloadDocument(
            inference_run_id=inference_run_id,
            scan_id=scan_id,
            model_name=self.model.name,
            model_version=self.model.version,
            class_probabilities=probabilities,
            slice_abnormality_scores=[round(float(v), 4) for v in grid.max(axis=(1, 2))],
            heatmap_grids=np.round(grid, 3).astype(float).tolist(),
            decision_threshold=self.model.threshold,
            analysed_region={
                "source": source,
                "center_voxel": {"z": centre[0], "y": centre[1], "x": centre[2]},
                "size_mm": [CROP_SIZE * CROP_SPACING_MM] * 3,
                "spacing_mm": spacing,
                "volume_shape": list(volume_hu.shape),
            },
            is_synthetic_input=bool(metadata.get("is_synthetic")),
            warnings=warnings,
            metadata={"processing_time_ms": duration_ms, "input_tensor_shape": [1, 1, *crop.shape]},
        )
        logger.info(f"Scan {scan_id}: {prediction} (malignant score {malignant:.3f}, region {source}, {duration_ms} ms)")
        return prediction, probabilities[prediction], risk_level, duration_ms, document


model_service = ModelService()

"""Pydantic NoSQL document models for rich 3D volumetric inference payloads.

Defines the structured MongoDB document schema stored in the `inference_payloads`
collection, including 3D spatial bounding boxes, voxel/millimeter centroids,
detected pulmonary nodules, per-slice axial abnormality scores, and volumetric
lung quantification metrics.
"""

import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BoundingBox3D(BaseModel):
    """3D bounding box bounds in discrete voxel coordinate space."""

    z_min: int = Field(..., ge=0, description="Minimum axial slice index (depth).")
    z_max: int = Field(..., ge=0, description="Maximum axial slice index (depth).")
    y_min: int = Field(..., ge=0, description="Minimum coronal height index.")
    y_max: int = Field(..., ge=0, description="Maximum coronal height index.")
    x_min: int = Field(..., ge=0, description="Minimum sagittal width index.")
    x_max: int = Field(..., ge=0, description="Maximum sagittal width index.")

    @model_validator(mode="after")
    def validate_bounds_order(self) -> "BoundingBox3D":
        """Ensure each axis upper bound is greater than or equal to its lower bound."""
        if self.z_max < self.z_min:
            raise ValueError(f"z_max ({self.z_max}) must be >= z_min ({self.z_min})")
        if self.y_max < self.y_min:
            raise ValueError(f"y_max ({self.y_max}) must be >= y_min ({self.y_min})")
        if self.x_max < self.x_min:
            raise ValueError(f"x_max ({self.x_max}) must be >= x_min ({self.x_min})")
        return self


class Centroid(BaseModel):
    """3D coordinate centroid in voxel or physical millimeter space."""

    z: float = Field(..., description="Z-axis coordinate (depth / axial slice).")
    y: float = Field(..., description="Y-axis coordinate (height / coronal).")
    x: float = Field(..., description="X-axis coordinate (width / sagittal).")

    @field_validator("z", "y", "x")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        """Reject NaN or infinite coordinate values."""
        if not math.isfinite(value):
            raise ValueError("Centroid coordinates must be finite numbers.")
        return value


class LesionDetection(BaseModel):
    """Detected focal pulmonary nodule or lesion with 3D spatial metrics."""

    lesion_id: str = Field(..., min_length=1, description="Unique lesion identifier within the run.")
    nodule_type: str = Field(
        "Not classified",
        min_length=1,
        description="Morphological nodule classification.",
    )
    centroid_voxel: Centroid = Field(..., description="3D center in voxel index coordinates.")
    centroid_mm: Centroid = Field(..., description="3D center in physical millimeter space.")
    bounding_box_3d: BoundingBox3D = Field(..., description="3D enclosing voxel bounding box.")
    volume_mm3: float = Field(..., ge=0.0, description="Estimated 3D lesion volume in mm³.")
    malignancy_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Predicted malignancy probability (0.0 to 1.0).",
    )
    calcification_pattern: Optional[str] = Field(
        None,
        description="Radiographic calcification pattern descriptor. None = not measured.",
    )
    spiculation_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Margin spiculation index (0.0 to 1.0). None = not measured.",
    )
    lobulation_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Contour lobulation index (0.0 to 1.0). None = not measured.",
    )


class InferencePayloadDocument(BaseModel):
    """Full MongoDB document schema for the `inference_payloads` collection."""

    id: Optional[str] = Field(None, alias="_id", description="MongoDB ObjectId string.")
    inference_run_id: int = Field(..., ge=0, description="Foreign reference to SQL inference_runs.id.")
    scan_id: int = Field(..., ge=0, description="Foreign reference to SQL ct_scans.id.")
    model_name: str = Field(..., min_length=1, description="3D CNN model identifier.")
    model_version: str = Field(..., min_length=1, description="Model version from the metrics file.")

    # Model scores for the two classes (Benign, Malignant)
    class_probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Mapping of diagnostic class labels to normalized probabilities (0.0 to 1.0).",
    )

    # Detected 3D lesions with spatial coordinates
    lesion_detections: List[LesionDetection] = Field(
        default_factory=list,
        description="Detected nodules. Empty: the current model is a classifier, not a detector.",
    )

    # Per-slice abnormality heatmap scores (for axial slice scrolling)
    slice_abnormality_scores: List[float] = Field(
        default_factory=list,
        description="Highest activation map value per slice of the display volume (relative, 0.0 to 1.0).",
    )
    heatmap_grids: List[List[List[float]]] = Field(
        default_factory=list,
        description="Activation map on the display volume: one 16x16 grid per slice (0.0 to 1.0).",
    )
    decision_threshold: Optional[float] = Field(
        None, description="Malignant score from which the prediction is 'Malignant'."
    )
    analysed_region: Optional[Dict[str, Any]] = Field(
        None, description="Which part of the volume was given to the model."
    )
    is_synthetic_input: bool = Field(False, description="True if the volume is a computer-made demo volume.")
    warnings: List[str] = Field(default_factory=list, description="Limits of this result, in plain words.")

    # Volumetric quantification
    total_lung_volume_cm3: Optional[float] = Field(
        None,
        ge=0.0,
        description="Total segmented lung parenchymal volume in cm³. None = not measured.",
    )
    total_lesion_volume_mm3: Optional[float] = Field(
        None,
        ge=0.0,
        description="Total combined volume of detected lesions in mm³. None = not measured.",
    )
    lung_involvement_percentage: Optional[float] = Field(
        None,
        ge=0.0,
        le=100.0,
        description="Percentage of total lung volume occupied by detected lesions. None = not measured.",
    )

    # 3D Grad-CAM / Attention saliency peaks
    saliency_peak_voxels: List[List[int]] = Field(
        default_factory=list,
        description="Top [z, y, x] voxel coordinates of 3D Grad-CAM peak activation.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Execution diagnostics, tensor shape, and applied thresholds.",
    )

    @field_validator("class_probabilities")
    @classmethod
    def validate_class_probabilities(cls, value: Dict[str, float]) -> Dict[str, float]:
        """Ensure all class probability scores lie within [0.0, 1.0]."""
        for label, prob in value.items():
            if not (0.0 <= prob <= 1.0):
                raise ValueError(f"Probability for '{label}' must be between 0.0 and 1.0, got {prob}.")
        return value

    @field_validator("slice_abnormality_scores")
    @classmethod
    def validate_slice_scores(cls, scores: List[float]) -> List[float]:
        """Ensure per-slice abnormality scores lie within [0.0, 1.0]."""
        for idx, score in enumerate(scores):
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"Slice score at index {idx} must be between 0.0 and 1.0, got {score}.")
        return scores

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "inference_run_id": 12,
                "scan_id": 4,
                "model_name": "NoduleCNN3D",
                "model_version": "v2.0.0",
                "class_probabilities": {"Benign": 0.2, "Malignant": 0.8},
            }
        },
    )

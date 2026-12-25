"""Pydantic Data Transfer Objects (DTOs) for AI Model Inference.

Validates incoming API request parameters for triggering 3D CNN inference runs
and serializes structured prediction results, volumetric metrics, and 2D
axial slice Grad-CAM heatmap matrices returned to clients.
"""

import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import settings
from app.models.nosql.inference_payload import LesionDetection


class NoduleCenter(BaseModel):
    """Voxel position (z = slice, y = row, x = column) in the uploaded volume."""

    z: float = Field(..., ge=0)
    y: float = Field(..., ge=0)
    x: float = Field(..., ge=0)


class InferenceTriggerRequest(BaseModel):
    """Request payload to trigger 3D CNN inference on a preprocessed CT scan."""

    confidence_threshold: float = Field(
        default=settings.DEFAULT_CONFIDENCE_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Kept so that existing clients work. It has no effect: the decision threshold "
        "belongs to the model and is returned as decision_threshold.",
    )
    nodule_center_voxel: Optional[NoduleCenter] = Field(
        default=None,
        description="Centre of the nodule in voxels of the uploaded volume. Without it, the centre of a full "
        "scan is classified and the answer contains a warning.",
    )
    run_gradcam_saliency: bool = Field(
        default=True,
        description="Kept so that existing clients work. The activation map is always computed.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "confidence_threshold": 0.45,
                "run_gradcam_saliency": True,
                "nodule_center_voxel": {"z": 60, "y": 210, "x": 145},
            }
        }
    )


class InferenceTriggerResponse(BaseModel):
    """Immediate acknowledgement upon queuing or starting an inference run."""

    inference_run_id: int = Field(..., ge=1, description="Unique database ID of the inference run.")
    scan_id: int = Field(..., ge=1, description="ID of the CT scan being processed.")
    status: str = Field(..., description="Execution status (e.g. RUNNING, QUEUED).")
    message: str = Field(..., description="Operational status message.")
    started_at: datetime.datetime = Field(..., description="UTC timestamp when execution began.")

    model_config = ConfigDict(from_attributes=True)


class VolumetricMetrics(BaseModel):
    """Volume measurements. A value of None means: not measured."""

    total_lung_volume_cm3: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Total segmented lung volume in cm³.",
    )
    total_lesion_volume_mm3: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Aggregate volume of detected pulmonary nodules in mm³.",
    )
    lung_involvement_percentage: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percentage of lung parenchymal volume affected.",
    )


class InferenceResultResponse(BaseModel):
    """Complete prediction output, diagnostic classifications, and 3D lesion localization."""

    id: int = Field(..., ge=1, description="Inference run primary key.")
    scan_id: int = Field(..., ge=1, description="Associated CT Scan ID.")
    patient_id: int = Field(..., ge=0, description="Associated Patient ID.")
    model_name: str = Field(..., min_length=1, description="Neural network architecture identifier.")
    model_version: str = Field(..., min_length=1, description="Model release version.")
    status: str = Field(..., description="Run execution status (QUEUED, RUNNING, COMPLETED, FAILED).")

    primary_prediction: Optional[str] = Field(None, description="Primary diagnostic classification.")
    confidence_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Model score of the predicted class (0.0 to 1.0). It can be below 0.5, "
        "because the decision threshold is not 0.5.",
    )
    risk_level: Optional[str] = Field(
        None,
        description="LOW for Benign, HIGH for Malignant. Not a clinical risk score.",
    )
    processing_time_ms: Optional[float] = Field(
        None,
        ge=0.0,
        description="Inference execution duration in milliseconds.",
    )

    class_probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Model scores for Benign and Malignant (sum = 1). Not calibrated probabilities.",
    )
    decision_threshold: Optional[float] = Field(
        None, description="Malignant score from which the prediction is 'Malignant'."
    )
    analysed_region: Optional[Dict[str, Any]] = Field(
        None, description="Which part of the volume was given to the model."
    )
    is_synthetic_input: bool = Field(False, description="True if the volume is a computer-made demo volume.")
    model_scope: str = Field("", description="What the model can and cannot do.")
    warnings: List[str] = Field(default_factory=list, description="Limits of this result, in plain words.")
    lesions_detected_count: Optional[int] = Field(
        default=None,
        ge=0,
        description="Number of detected lesions. None = not measured (the model is not a detector).",
    )
    lesions: List[LesionDetection] = Field(
        default_factory=list,
        description="Detected lesions. Empty, because the current model is not a detector.",
    )
    slice_abnormality_scores: List[float] = Field(
        default_factory=list,
        description="Highest activation map value per display slice (relative, 0.0 to 1.0). Not a probability.",
    )
    volumetric_metrics: VolumetricMetrics = Field(
        default_factory=VolumetricMetrics,
        description="Quantified lung and nodule volumetric metrics.",
    )
    started_at: datetime.datetime = Field(..., description="UTC timestamp when execution started.")
    completed_at: Optional[datetime.datetime] = Field(
        None,
        description="UTC timestamp when execution completed.",
    )

    @field_validator("class_probabilities")
    @classmethod
    def validate_probabilities(cls, value: Dict[str, float]) -> Dict[str, float]:
        """Validate that all class probabilities fall between 0.0 and 1.0."""
        for label, prob in value.items():
            if not (0.0 <= prob <= 1.0):
                raise ValueError(f"Class probability for '{label}' must be between 0.0 and 1.0, got {prob}.")
        return value

    @field_validator("slice_abnormality_scores")
    @classmethod
    def validate_slice_scores(cls, scores: List[float]) -> List[float]:
        """Validate that all per-slice abnormality scores fall between 0.0 and 1.0."""
        for idx, score in enumerate(scores):
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"Slice abnormality score at index {idx} must be between 0.0 and 1.0, got {score}.")
        return scores

    model_config = ConfigDict(from_attributes=True)


class InferenceRunSummaryResponse(BaseModel):
    """Condensed summary of an inference run for historical list views."""

    id: int = Field(..., ge=1, description="Inference run primary key.")
    scan_id: int = Field(..., ge=1, description="Associated CT Scan ID.")
    model_name: str = Field(..., description="Neural network architecture identifier.")
    model_version: str = Field(..., description="Model release version.")
    status: str = Field(..., description="Execution status.")
    primary_prediction: Optional[str] = Field(None, description="Primary diagnostic classification.")
    confidence_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence score (0.0 to 1.0).")
    risk_level: Optional[str] = Field(None, description="Risk categorization.")
    processing_time_ms: Optional[float] = Field(None, ge=0.0, description="Execution duration in milliseconds.")
    started_at: datetime.datetime = Field(..., description="Execution start timestamp.")
    completed_at: Optional[datetime.datetime] = Field(None, description="Execution completion timestamp.")

    model_config = ConfigDict(from_attributes=True)


class HeatmapSliceResponse(BaseModel):
    """2D axial slice Grad-CAM attention heatmap and intersecting lesion indicators."""

    scan_id: int = Field(..., ge=1, description="ID of the CT scan.")
    inference_run_id: int = Field(..., ge=1, description="Associated inference run ID.")
    slice_index: int = Field(..., ge=0, description="0-indexed axial slice number.")
    total_slices: int = Field(..., ge=1, description="Total axial slices in volumetric scan.")
    abnormality_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Highest activation map value on this slice (relative, 0.0 to 1.0).",
    )
    lesions_on_slice: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Lesions whose 3D bounding box intersects this axial slice.",
    )
    normalized_heatmap_grid: List[List[float]] = Field(
        ...,
        description="16x16 class activation map (values in 0.0 to 1.0) for PACS rendering.",
    )

    @field_validator("normalized_heatmap_grid")
    @classmethod
    def validate_heatmap_grid(cls, grid: List[List[float]]) -> List[List[float]]:
        """Validate 16x16 normalized matrix dimensions and intensity bounds [0.0, 1.0]."""
        if len(grid) != 16:
            raise ValueError(f"normalized_heatmap_grid must have 16 rows, got {len(grid)}.")
        for row_idx, row in enumerate(grid):
            if len(row) != 16:
                raise ValueError(
                    f"normalized_heatmap_grid row {row_idx} must have 16 columns, got {len(row)}."
                )
            for col_idx, val in enumerate(row):
                if not (0.0 <= val <= 1.0):
                    raise ValueError(
                        f"Heatmap intensity at ({row_idx}, {col_idx}) must be between 0.0 and 1.0, got {val}."
                    )
        return grid

    @field_validator("slice_index")
    @classmethod
    def validate_slice_index_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("slice_index must be non-negative.")
        return value

    @model_validator(mode="after")
    def validate_slice_within_bounds(self) -> "HeatmapSliceResponse":
        """Ensure slice_index falls within [0, total_slices)."""
        if self.slice_index >= self.total_slices:
            raise ValueError(
                f"slice_index ({self.slice_index}) must be less than total_slices ({self.total_slices})."
            )
        return self

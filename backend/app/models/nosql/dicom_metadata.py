from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class DicomMetadataDocument(BaseModel):
    id: Optional[str] = Field(None, alias="_id")
    scan_id: int
    scan_uid: str
    series_instance_uid: Optional[str] = None
    study_instance_uid: Optional[str] = None
    sop_instance_uids: List[str] = Field(default_factory=list)
    patient_name: Optional[str] = None
    patient_id: Optional[str] = None
    # None means: the file does not say it
    scanner_manufacturer: Optional[str] = None
    scanner_model: Optional[str] = None
    kvp: Optional[float] = None
    x_ray_tube_current_ma: Optional[float] = None
    slice_thickness_mm: Optional[float] = None
    pixel_spacing: Optional[List[float]] = None
    rows: Optional[int] = None
    columns: Optional[int] = None
    rescale_intercept: Optional[float] = None
    rescale_slope: Optional[float] = None
    window_center: float = -600.0
    window_width: float = 1500.0
    patient_position: Optional[str] = None
    slice_positions: List[float] = Field(default_factory=list)
    raw_header_tags: Dict[str, Any] = Field(default_factory=dict)

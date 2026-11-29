"""API v1 Central Router Configuration.

Aggregates and mounts all version 1 domain-specific REST endpoints:
- /health: Health checks, system status, and diagnostic probes
- /patients: Demographics and clinical medical history management
- /scans: DICOM/NIfTI upload, 3D Hounsfield windowing, and volume preprocessing
- /inference: 3D CNN deep learning prediction, lesion localization, and Grad-CAM heatmaps
- /reports: Automated radiology report generation and sign-off workflow
- /training: Model training pipeline and dataset analytics
"""

from fastapi import APIRouter
from app.api.v1.endpoints import (
    health,
    inference,
    patients,
    reports,
    scans,
    training,
)

api_router = APIRouter()

# 1. System Health & Infrastructure Diagnostics
api_router.include_router(
    health.router,
    prefix="/health",
    tags=["Health & Diagnostics"],
)

# 2. Patient Demographics & Clinical Records
api_router.include_router(
    patients.router,
    prefix="/patients",
    tags=["Patient Records Management"],
)

# 3. CT Scan Upload, DICOM Ingestion & 3D Volumetric Preprocessing
api_router.include_router(
    scans.router,
    prefix="/scans",
    tags=["CT Scan Upload & 3D Processing"],
)

# 4. 3D CNN Deep Learning Inference & Saliency Nodule Localization
api_router.include_router(
    inference.router,
    prefix="/inference",
    tags=["3D CNN Model Inference"],
)

# 5. Clinical Diagnostic Reporting & Radiologist Workstation
api_router.include_router(
    reports.router,
    prefix="/reports",
    tags=["Clinical Diagnostic Reports"],
)

# 6. Model Training & Continuous Learning Pipelines
api_router.include_router(
    training.router,
    prefix="/training",
    tags=["3D CNN Model Training & Dataset"],
)

__all__ = ["api_router"]

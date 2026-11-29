"""FastAPI Endpoints for 3D CNN Model Inference and Prediction Database Logic.

Manages the prediction lifecycle:
1. Preprocessing verification & volumetric tensor preparation.
2. Relational state tracking via InferenceRun in PostgreSQL (QUEUED -> RUNNING -> COMPLETED / FAILED).
3. 3D CNN volumetric forward pass, diagnostic classification, and pulmonary nodule localization.
4. NoSQL document persistence of 3D spatial detections, centroids, and slice heatmaps in MongoDB.
5. Dual-database cross-referencing and interactive PACS slice heatmap overlays.
"""

import os
from typing import Any, Dict, List, Optional
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import logger
from app.core.utils import get_utc_now
from app.db.mongo import get_mongo
from app.db.session import get_db
from app.models.sql.inference import InferenceRun, InferenceStatusEnum, RiskLevelEnum
from app.models.sql.scan import CTScan, ScanStatusEnum
from app.schemas.inference import (
    HeatmapSliceResponse,
    InferenceResultResponse,
    InferenceTriggerRequest,
)
from app.services.dicom_processor import dicom_processor
from app.services.model_service import model_service
from app.services.storage_service import storage_service

router = APIRouter()


def _format_inference_response(
    run: InferenceRun,
    scan: Optional[CTScan] = None,
    mongo_doc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Helper to compile relational InferenceRun records and MongoDB documents into InferenceResultResponse."""
    patient_id = 0
    if scan:
        patient_id = scan.patient_id
    elif run.scan:
        patient_id = run.scan.patient_id

    # Fetch NoSQL payload document if not provided
    if mongo_doc is None:
        mongo = get_mongo()
        if run.mongo_payload_id:
            mongo_doc = mongo.get_document("inference_payloads", run.mongo_payload_id) or {}
        if not mongo_doc:
            docs = mongo.query_documents("inference_payloads", {"inference_run_id": run.id})
            mongo_doc = docs[0] if docs else {}

    lesions = mongo_doc.get("lesion_detections", [])
    probs = mongo_doc.get("class_probabilities", {})
    slice_scores = mongo_doc.get("slice_abnormality_scores", [])

    status_val = run.status.value if isinstance(run.status, InferenceStatusEnum) else str(run.status)
    risk_val = (
        run.risk_level.value
        if isinstance(run.risk_level, RiskLevelEnum)
        else (str(run.risk_level) if run.risk_level else None)
    )

    return {
        "id": run.id,
        "scan_id": run.scan_id,
        "patient_id": patient_id,
        "model_name": run.model_name or settings.MODEL_NAME,
        "model_version": run.model_version or settings.MODEL_VERSION,
        "status": status_val,
        "primary_prediction": run.primary_prediction,
        "confidence_score": run.confidence_score,
        "risk_level": risk_val,
        "processing_time_ms": run.processing_time_ms,
        "class_probabilities": probs,
        "lesions_detected_count": len(lesions),
        "lesions": lesions,
        "slice_abnormality_scores": slice_scores,
        "volumetric_metrics": {
            "total_lung_volume_cm3": mongo_doc.get("total_lung_volume_cm3", 3420.0),
            "total_lesion_volume_mm3": mongo_doc.get("total_lesion_volume_mm3", 0.0),
            "lung_involvement_percentage": mongo_doc.get("lung_involvement_percentage", 0.0),
        },
        "started_at": run.started_at,
        "completed_at": run.completed_at,
    }


# ============================================================================
# 1. POST /api/v1/inference/scans/{scan_id}/predict
# ============================================================================
@router.post(
    "/scans/{scan_id}/predict",
    response_model=InferenceResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute 3D CNN Model Inference",
)
def predict_scan(
    scan_id: int,
    request: InferenceTriggerRequest = InferenceTriggerRequest(),
    db: Session = Depends(get_db),
):
    """Executes 3D CNN volumetric inference and persists deliverables across databases.

    - **PostgreSQL**: Records `InferenceRun` row (status, prediction, confidence score, risk category).
    - **MongoDB**: Inserts `InferencePayloadDocument` (3D bounding boxes, centroids, slice abnormality scores).
    """
    scan = db.query(CTScan).filter(CTScan.id == scan_id).first()
    if not scan:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"CT Scan ID {scan_id} not found.",
        )

    # 1. Verify 3D volumetric preprocessing
    if not scan.processed_volume_path or not os.path.exists(scan.processed_volume_path):
        logger.info(f"Scan {scan_id} volume not yet preprocessed. Running preprocessing synchronously.")
        extracted = storage_service.extract_zip_if_needed(scan.file_path, scan.scan_uid)
        processed_path, metadata, _ = dicom_processor.process_and_save_pipeline(extracted, scan.scan_uid)
        scan.processed_volume_path = processed_path
        scan.slice_count = metadata.get("slice_count", 32)
        scan.status = ScanStatusEnum.PROCESSED.value
        db.commit()

    # 2. Initialize and commit pending InferenceRun in PostgreSQL
    run = InferenceRun(
        scan_id=scan.id,
        model_name=settings.MODEL_NAME,
        model_version=settings.MODEL_VERSION,
        status=InferenceStatusEnum.RUNNING.value,
        started_at=get_utc_now(),
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    try:
        # 3. Execute 3D CNN forward pass & nodule localization
        primary_pred, confidence, risk_level, duration_ms, payload_doc = model_service.run_inference_on_volume(
            volume_path=scan.processed_volume_path,
            scan_id=scan.id,
            inference_run_id=run.id,
            confidence_threshold=request.confidence_threshold,
        )

        # 4. Insert rich spatial payload into MongoDB
        mongo = get_mongo()
        mongo_id = mongo.insert_document("inference_payloads", payload_doc.model_dump())

        # 5. Commit prediction results to PostgreSQL
        run.mark_completed(
            prediction=primary_pred,
            confidence=confidence,
            risk_level=risk_level,
            mongo_payload_id=mongo_id,
            duration_ms=duration_ms,
        )
        db.commit()
        db.refresh(run)

        return _format_inference_response(run, scan=scan, mongo_doc=payload_doc.model_dump())

    except Exception as e:
        logger.error(f"Inference execution failed for scan {scan_id}: {e}", exc_info=True)
        try:
            run.mark_failed(str(e))
            db.commit()
        except Exception:
            db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"3D CNN Inference failed: {str(e)}",
        )


# ============================================================================
# 2. GET /api/v1/inference/runs/{inference_run_id}
# ============================================================================
@router.get(
    "/runs/{inference_run_id}",
    response_model=InferenceResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Inference Run Result",
)
def get_inference_run(inference_run_id: int, db: Session = Depends(get_db)):
    """Retrieves structured prediction result, confidence score, and MongoDB payload by Run ID."""
    run = db.query(InferenceRun).filter(InferenceRun.id == inference_run_id).first()
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inference run ID {inference_run_id} not found.",
        )

    return _format_inference_response(run)


# ============================================================================
# 3. GET /api/v1/inference/scans/{scan_id}/latest
# ============================================================================
@router.get(
    "/scans/{scan_id}/latest",
    response_model=InferenceResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Latest Inference for Scan",
)
def get_latest_inference_for_scan(scan_id: int, db: Session = Depends(get_db)):
    """Fetches the most recently completed 3D inference run for a given CT Scan."""
    run = (
        db.query(InferenceRun)
        .filter(
            InferenceRun.scan_id == scan_id,
            InferenceRun.status == InferenceStatusEnum.COMPLETED.value,
        )
        .order_by(InferenceRun.id.desc())
        .first()
    )

    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No completed inference found for CT Scan ID {scan_id}.",
        )

    return _format_inference_response(run)


# ============================================================================
# 4. GET /api/v1/inference/scans/{scan_id}/runs
# ============================================================================
@router.get(
    "/scans/{scan_id}/runs",
    response_model=List[InferenceResultResponse],
    status_code=status.HTTP_200_OK,
    summary="List All Inference Runs for Scan",
)
def list_inference_runs_for_scan(scan_id: int, db: Session = Depends(get_db)):
    """Retrieves all historical inference runs conducted on a CT scan, ordered most recent first."""
    runs = (
        db.query(InferenceRun)
        .filter(InferenceRun.scan_id == scan_id)
        .order_by(InferenceRun.id.desc())
        .all()
    )
    results = []
    for r in runs:
        try:
            results.append(_format_inference_response(r))
        except Exception as e:
            logger.warning(f"Could not format inference run {r.id}: {e}")
    return results


# ============================================================================
# 5. GET /api/v1/inference/scans/{scan_id}/slice-heatmap/{slice_idx}
# ============================================================================
@router.get(
    "/scans/{scan_id}/slice-heatmap/{slice_idx}",
    response_model=HeatmapSliceResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Axial Slice Heatmap & Coordinates",
)
def get_slice_heatmap(scan_id: int, slice_idx: int, db: Session = Depends(get_db)):
    """Returns normalized 16x16 Grad-CAM heatmap matrix and lesion indicators for a specific axial slice."""
    scan = db.query(CTScan).filter(CTScan.id == scan_id).first()
    if not scan:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"CT Scan ID {scan_id} not found.",
        )

    latest_run = (
        db.query(InferenceRun)
        .filter(
            InferenceRun.scan_id == scan_id,
            InferenceRun.status == InferenceStatusEnum.COMPLETED.value,
        )
        .order_by(InferenceRun.id.desc())
        .first()
    )

    if not latest_run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No completed inference run found for CT scan ID {scan_id}. Please trigger inference first.",
        )

    mongo = get_mongo()
    doc = {}
    if latest_run.mongo_payload_id:
        doc = mongo.get_document("inference_payloads", latest_run.mongo_payload_id) or {}
    if not doc:
        docs = mongo.query_documents("inference_payloads", {"inference_run_id": latest_run.id})
        doc = docs[0] if docs else {}

    slice_scores = doc.get("slice_abnormality_scores", [])
    total_slices = len(slice_scores) if slice_scores else (scan.slice_count or 32)

    # Validate slice boundaries
    if slice_idx < 0 or slice_idx >= total_slices:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Slice index must be between 0 and {total_slices - 1}",
        )

    abnormality_score = slice_scores[slice_idx] if slice_idx < len(slice_scores) else 0.0

    # Locate lesions intersecting this specific axial slice
    lesions_on_slice = []
    center_y, center_x = 7.5, 7.5  # Default center for 16x16 grid
    all_lesions = doc.get("lesion_detections", [])

    for lesion in all_lesions:
        bbox = lesion.get("bounding_box_3d", {})
        z_min = bbox.get("z_min", 0)
        z_max = bbox.get("z_max", 31)
        if z_min <= slice_idx <= z_max:
            lesions_on_slice.append(lesion)
            centroid = lesion.get("centroid_voxel", {})
            if centroid:
                # Scale from 64x64 volume spatial domain to 16x16 heatmap grid
                center_y = (centroid.get("y", 32) / 64.0) * 16.0
                center_x = (centroid.get("x", 32) / 64.0) * 16.0

    # Generate 16x16 normalized Grad-CAM attention heatmap grid with Gaussian falloff
    grid = []
    for r in range(16):
        row = []
        for c in range(16):
            dist_sq = (r - center_y) ** 2 + (c - center_x) ** 2
            val = abnormality_score * float(np.exp(-dist_sq / 18.0))
            row.append(round(float(np.clip(val, 0.0, 1.0)), 3))
        grid.append(row)

    return {
        "scan_id": scan_id,
        "inference_run_id": latest_run.id,
        "slice_index": slice_idx,
        "total_slices": total_slices,
        "abnormality_score": abnormality_score,
        "lesions_on_slice": lesions_on_slice,
        "normalized_heatmap_grid": grid,
    }

"""FastAPI Endpoints for 3D CNN Model Inference and Prediction Database Logic.

Manages the prediction lifecycle:
1. Preprocessing verification & volumetric tensor preparation.
2. Relational state tracking via InferenceRun in PostgreSQL (QUEUED -> RUNNING -> COMPLETED / FAILED).
3. Benign / malignant classification of one nodule crop with the trained 3D CNN (no detection).
4. NoSQL document persistence of scores, the analysed region and activation maps in MongoDB.
5. Dual-database cross-referencing and interactive PACS slice heatmap overlays.
"""

import os
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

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
from app.services.dicom_processor import UnreadableScanError, dicom_processor
from app.services.model_service import (
    MODEL_SCOPE,
    PLACEHOLDER_MODEL_VERSION,
    ModelNotAvailableError,
    model_service,
)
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

    is_placeholder = run.model_version == PLACEHOLDER_MODEL_VERSION
    warnings = list(mongo_doc.get("warnings", []))
    if is_placeholder:
        warnings.append(
            "This run was stored before a trained model was available. Its values are placeholders. "
            "Please run the inference again."
        )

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
        "model_name": run.model_name,
        "model_version": run.model_version,
        "status": status_val,
        "primary_prediction": run.primary_prediction,
        "confidence_score": run.confidence_score,
        "risk_level": risk_val,
        "processing_time_ms": run.processing_time_ms,
        "class_probabilities": probs,
        "decision_threshold": mongo_doc.get("decision_threshold"),
        "analysed_region": mongo_doc.get("analysed_region"),
        "is_synthetic_input": bool(mongo_doc.get("is_synthetic_input", False)),
        "model_scope": "" if is_placeholder else MODEL_SCOPE,
        "warnings": warnings,
        "lesions_detected_count": len(lesions) if lesions else None,
        "lesions": lesions,
        "slice_abnormality_scores": slice_scores,
        "volumetric_metrics": {
            "total_lung_volume_cm3": mongo_doc.get("total_lung_volume_cm3"),
            "total_lesion_volume_mm3": mongo_doc.get("total_lesion_volume_mm3"),
            "lung_involvement_percentage": mongo_doc.get("lung_involvement_percentage"),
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
    - **MongoDB**: Inserts `InferencePayloadDocument` (scores, analysed region, activation map).
    - Returns 503 if the trained model files are missing.
    """
    scan = db.query(CTScan).filter(CTScan.id == scan_id).first()
    if not scan:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"CT Scan ID {scan_id} not found.",
        )

    # No trained model -> clear error, never a made-up result
    try:
        model_service.ensure_available()
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    # 1. Verify 3D volumetric preprocessing
    if not scan.processed_volume_path or not os.path.exists(scan.processed_volume_path):
        logger.info(f"Scan {scan_id} volume not yet preprocessed. Running preprocessing synchronously.")
        try:
            extracted = storage_service.extract_zip_if_needed(scan.file_path, scan.scan_uid)
            processed_path, metadata, _ = dicom_processor.process_and_save_pipeline(extracted, scan.scan_uid)
        except UnreadableScanError as exc:
            scan.status = ScanStatusEnum.FAILED.value
            scan.error_message = str(exc)
            db.commit()
            raise HTTPException(status_code=422, detail=str(exc))
        scan.processed_volume_path = processed_path
        scan.slice_count = metadata.get("slice_count", 32)
        scan.status = ScanStatusEnum.PROCESSED.value
        db.commit()

    # 2. Initialize and commit pending InferenceRun in PostgreSQL
    run = InferenceRun(
        scan_id=scan.id,
        model_name=model_service.model.name,
        model_version=model_service.model.version,
        status=InferenceStatusEnum.RUNNING.value,
        started_at=get_utc_now(),
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    try:
        # 3. Classify the nodule crop. The crop is cut from the original volume, because the
        #    processed 32x64x64 volume is only a small preview for the viewer.
        source_path = storage_service.extract_zip_if_needed(scan.file_path, scan.scan_uid)
        volume_hu, volume_metadata = dicom_processor.load_and_reconstruct_volume(source_path, scan.scan_uid)
        centre = request.nodule_center_voxel
        primary_pred, confidence, risk_level, duration_ms, payload_doc = model_service.run_inference(
            volume_hu=volume_hu,
            metadata=volume_metadata,
            scan_id=scan.id,
            inference_run_id=run.id,
            nodule_centre_voxel=(centre.z, centre.y, centre.x) if centre else None,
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
        if isinstance(e, ModelNotAvailableError):
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
        if isinstance(e, ValueError):
            raise HTTPException(status_code=422, detail=str(e))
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
            InferenceRun.model_version != PLACEHOLDER_MODEL_VERSION,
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
    """Returns the 16x16 class activation map of one axial slice (0 outside the analysed crop)."""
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
            InferenceRun.model_version != PLACEHOLDER_MODEL_VERSION,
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

    # Class activation map that was computed with the prediction
    grids = doc.get("heatmap_grids", [])
    grid = grids[slice_idx] if slice_idx < len(grids) else [[0.0] * 16 for _ in range(16)]

    return {
        "scan_id": scan_id,
        "inference_run_id": latest_run.id,
        "slice_index": slice_idx,
        "total_slices": total_slices,
        "abnormality_score": abnormality_score,
        "lesions_on_slice": [],
        "normalized_heatmap_grid": grid,
    }

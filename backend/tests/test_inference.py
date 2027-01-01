"""Integration and unit tests for 3D CNN model inference and database logic."""

import io

from tests.ct_files import chest_volume, dicom_zip


def test_3d_cnn_inference_pipeline(client):
    """Verifies complete inference lifecycle:

    1. Patient creation in relational database
    2. DICOM / CT Scan upload
    3. Triggering 3D CNN forward pass & nodule localization
    4. Verification of database persistence:
       - InferenceRun record in PostgreSQL with primary prediction & confidence score
       - MongoDB document with 3D lesion detections and axial abnormality scores
    5. Querying latest and historical inference runs
    6. Retrieval of normalized axial slice Grad-CAM heatmaps
    7. Validation of invalid slice bounds
    """
    # 1. Create patient record
    p_res = client.post("/api/v1/patients", json={
        "medical_record_number": "MRN-INF-TEST-3003",
        "full_name": "Gordon Freeman",
        "gender": "MALE",
        "medical_history_notes": "Heavy smoker, 30 pack-years. Hemoptysis."
    })
    assert p_res.status_code == 201
    patient_id = p_res.json()["id"]

    # 2. Upload and preprocess CT scan
    fake_scan_content = dicom_zip(chest_volume())
    upload_res = client.post(
        "/api/v1/scans/upload",
        data={
            "patient_id": patient_id,
            "modality": "CT",
            "anatomical_region": "Chest / Thorax",
            "auto_process": True
        },
        files={"file": ("gordon_chest.zip", io.BytesIO(fake_scan_content), "application/zip")}
    )
    assert upload_res.status_code == 201
    scan_id = upload_res.json()["scan_id"]

    # 3. Trigger 3D CNN Inference
    infer_res = client.post(
        f"/api/v1/inference/scans/{scan_id}/predict",
        json={"confidence_threshold": 0.45, "run_gradcam_saliency": True}
    )
    assert infer_res.status_code == 200
    inf_data = infer_res.json()

    assert inf_data["status"] == "COMPLETED"
    assert inf_data["primary_prediction"] is not None
    assert inf_data["confidence_score"] > 0.0
    assert "class_probabilities" in inf_data
    assert len(inf_data["slice_abnormality_scores"]) > 0
    assert inf_data["processing_time_ms"] > 0.0

    run_id = inf_data["id"]

    # 4. Fetch specific inference run by ID
    get_run_res = client.get(f"/api/v1/inference/runs/{run_id}")
    assert get_run_res.status_code == 200
    assert get_run_res.json()["primary_prediction"] == inf_data["primary_prediction"]

    # 5. Fetch latest inference for scan
    latest_res = client.get(f"/api/v1/inference/scans/{scan_id}/latest")
    assert latest_res.status_code == 200
    assert latest_res.json()["id"] == run_id

    # 6. List all runs for scan
    runs_res = client.get(f"/api/v1/inference/scans/{scan_id}/runs")
    assert runs_res.status_code == 200
    assert len(runs_res.json()) >= 1

    # 7. Fetch axial slice heatmap overlay
    slice_heatmap_res = client.get(f"/api/v1/inference/scans/{scan_id}/slice-heatmap/16")
    assert slice_heatmap_res.status_code == 200
    slice_data = slice_heatmap_res.json()
    assert slice_data["slice_index"] == 16
    assert len(slice_data["normalized_heatmap_grid"]) == 16

    # 8. Out of bounds slice index check
    invalid_slice_res = client.get(f"/api/v1/inference/scans/{scan_id}/slice-heatmap/999")
    assert invalid_slice_res.status_code == 400

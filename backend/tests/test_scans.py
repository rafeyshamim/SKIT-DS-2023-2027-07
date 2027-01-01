import io

from tests.ct_files import chest_volume, dicom_zip


def test_upload_and_process_scan(client):
    # 1. Create a patient first
    patient_res = client.post("/api/v1/patients", json={
        "medical_record_number": "MRN-SCAN-TEST-2002",
        "full_name": "Arthur Pendelton",
        "gender": "MALE"
    })
    patient_id = patient_res.json()["id"]

    # 2. Upload simulated CT scan file
    fake_scan_content = dicom_zip(chest_volume())
    file_tuple = ("patient_chest_scan.zip", io.BytesIO(fake_scan_content), "application/zip")

    upload_res = client.post(
        "/api/v1/scans/upload",
        data={
            "patient_id": patient_id,
            "modality": "CT",
            "anatomical_region": "Chest / Thorax",
            "auto_process": False
        },
        files={"file": file_tuple}
    )
    assert upload_res.status_code == 201
    scan_data = upload_res.json()
    assert "scan_id" in scan_data
    scan_id = scan_data["scan_id"]

    # 3. Explicitly trigger 3D reconstruction pipeline
    process_res = client.post(f"/api/v1/scans/{scan_id}/process")
    assert process_res.status_code == 200

    # 4. Query scan details
    detail_res = client.get(f"/api/v1/scans/{scan_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["patient_mrn"] == "MRN-SCAN-TEST-2002"

    # 5. Download preprocessed 3D volume (.npy)
    download_res = client.get(f"/api/v1/scans/{scan_id}/download-volume")
    assert download_res.status_code == 200
    assert len(download_res.content) > 0

    # 6. Delete CT scan and cleanup
    del_res = client.delete(f"/api/v1/scans/{scan_id}")
    assert del_res.status_code == 204

    # Verify 404 after deletion
    verify_res = client.get(f"/api/v1/scans/{scan_id}")
    assert verify_res.status_code == 404

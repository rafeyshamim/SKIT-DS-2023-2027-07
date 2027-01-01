"""Tests for the trained nodule classifier and its API contract."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from app.models.sql.inference import InferenceRun, RiskLevelEnum
from app.services.model_service import ModelNotAvailableError, NoduleClassifier, model_service
from app.ml.nodule_preprocessing import extract_crop, grey_to_hu, grey_to_unit
from tests.conftest import TestingSessionLocal

DATA = Path(__file__).resolve().parents[2] / "data" / "nodulemnist3d.npz"


@pytest.fixture(scope="module")
def test_split():
    with np.load(DATA) as data:
        return data["test_images"], data["test_labels"].reshape(-1)


@pytest.fixture
def scan_id_for(client):
    def upload(name, content):
        mrn = f"MRN-{name}-{np.random.default_rng().integers(1 << 40)}"
        patient = client.post("/api/v1/patients", json={
            "medical_record_number": mrn, "full_name": "Test Person", "gender": "FEMALE"}).json()
        res = client.post("/api/v1/scans/upload", data={"patient_id": patient["id"], "auto_process": True},
                          files={"file": (name, io.BytesIO(content), "application/octet-stream")})
        assert res.status_code == 201
        return res.json()["scan_id"]
    return upload


def npy_bytes(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def test_model_loads_and_is_deterministic(test_split):
    model = NoduleClassifier()
    assert model.is_loaded and model.classes == ["Benign", "Malignant"]
    crop = grey_to_unit(test_split[0][:1])
    first, second = model.predict(crop)[0], NoduleClassifier().predict(crop)[0]
    assert first == second


def test_stored_metrics_are_reproduced_on_the_test_split(test_split):
    images, labels = test_split
    model, info = model_service.model, model_service.model.info
    scores = np.concatenate([model.predict(grey_to_unit(images[i:i + 32]))[0] for i in range(0, len(images), 32)])
    np.testing.assert_allclose(scores[:12], info["first_test_probabilities"], atol=2e-3)
    assert len(np.unique(scores.round(4))) > 100  # different nodules give different scores
    predicted = scores >= model.threshold
    assert (predicted == labels).mean() == pytest.approx(info["test"]["accuracy"], abs=0.005)
    assert predicted[labels == 1].mean() == pytest.approx(info["test"]["sensitivity"], abs=0.02)


def test_crop_from_volume_equals_training_input(test_split):
    grey = test_split[0][3]
    volume = np.full((60, 70, 80), -1000.0, dtype=np.float32)
    volume[10:38, 20:48, 30:58] = grey_to_hu(grey)
    crop = extract_crop(volume, (23.5, 33.5, 43.5), (1.0, 1.0, 1.0))
    np.testing.assert_allclose(crop, grey_to_unit(grey), atol=1e-4)


def test_missing_weights_raise_an_error(tmp_path):
    model = NoduleClassifier(str(tmp_path))
    assert not model.is_loaded
    with pytest.raises(ModelNotAvailableError):
        model.predict(np.zeros((1, 28, 28, 28), dtype=np.float32))


def test_api_returns_503_and_health_tells_the_truth_without_weights(client, monkeypatch, tmp_path, scan_id_for):
    scan_id = scan_id_for("a.npy", npy_bytes(np.zeros((28, 28, 28), dtype=np.uint8)))
    monkeypatch.setattr(model_service, "model", NoduleClassifier(str(tmp_path)))
    res = client.post(f"/api/v1/inference/scans/{scan_id}/predict")
    assert res.status_code == 503 and "not available" in res.json()["detail"]
    assert client.get(f"/api/v1/inference/scans/{scan_id}/latest").status_code == 404
    health = client.get("/api/v1/health").json()
    assert health["status"] == "DEGRADED"
    assert health["ml_inference"]["is_loaded"] is False and health["ml_inference"]["error"]


def test_api_prediction_for_real_test_crops(client, test_split, scan_id_for):
    images, _ = test_split
    expected = model_service.model.predict(grey_to_unit(images[:4]))[0]
    for i in range(4):
        scan_id = scan_id_for(f"crop{i}.npy", npy_bytes(images[i]))
        body = client.post(f"/api/v1/inference/scans/{scan_id}/predict").json()
        assert body["class_probabilities"]["Malignant"] == pytest.approx(float(expected[i]), abs=1e-3)
        is_malignant = body["class_probabilities"]["Malignant"] >= body["decision_threshold"]
        assert body["primary_prediction"] == ("Malignant" if is_malignant else "Benign")
        assert body["risk_level"] == (RiskLevelEnum.HIGH if is_malignant else RiskLevelEnum.LOW).value
        assert body["analysed_region"]["source"] == "whole_nodule_crop"
        assert body["is_synthetic_input"] is False
        # Nothing that was not measured is reported as a number
        assert body["lesions"] == [] and body["lesions_detected_count"] is None
        assert set(body["volumetric_metrics"].values()) == {None}
        assert "not a detector" in body["model_scope"]
        # Fields that the frontend uses
        assert len(body["slice_abnormality_scores"]) == 32
        heat = client.get(f"/api/v1/inference/scans/{scan_id}/slice-heatmap/16").json()
        assert len(heat["normalized_heatmap_grid"]) == 16 and heat["total_slices"] == 32


def dicom_zip(volume_hu):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as out:
        for z, plane in enumerate(volume_hu):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
            ds.Rows, ds.Columns = plane.shape
            ds.BitsAllocated = ds.BitsStored = 16
            ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 15, 0, 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.SliceThickness, ds.PixelSpacing, ds.SliceLocation = 1.0, [1.0, 1.0], float(z)
            ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
            ds.PixelData = np.round(plane + 1024).astype(np.uint16).tobytes()
            buffer = io.BytesIO()
            ds.save_as(buffer, enforce_file_format=True)
            out.writestr(f"slice_{z:03d}.dcm", buffer.getvalue())
    return archive.getvalue()


def test_full_dicom_series_with_nodule_position(client, test_split, scan_id_for):
    grey = test_split[0][0]
    volume = np.full((40, 64, 64), -850.0, dtype=np.float32)
    volume[6:34, 10:38, 20:48] = grey_to_hu(grey)
    scan_id = scan_id_for("series.zip", dicom_zip(volume))
    url = f"/api/v1/inference/scans/{scan_id}/predict"

    placed = client.post(url, json={"nodule_center_voxel": {"z": 19.5, "y": 23.5, "x": 33.5}}).json()
    expected = float(model_service.model.predict(grey_to_unit(grey[None]))[0][0])
    assert placed["is_synthetic_input"] is False and placed["warnings"] == []
    assert placed["class_probabilities"]["Malignant"] == pytest.approx(expected, abs=0.01)

    centre = client.post(url).json()
    assert centre["analysed_region"]["source"] == "volume_centre"
    assert any("does not search" in w for w in centre["warnings"])
    assert client.post(url, json={"nodule_center_voxel": {"z": 500, "y": 1, "x": 1}}).status_code == 422


def test_unreadable_file_is_marked_as_synthetic(client, scan_id_for):
    scan_id = scan_id_for("broken.dcm", b"not a dicom file")
    first = client.post(f"/api/v1/inference/scans/{scan_id}/predict").json()
    second = client.post(f"/api/v1/inference/scans/{scan_id}/predict").json()
    assert first["is_synthetic_input"] is True and "not a patient scan" in first["warnings"][0]
    assert first["class_probabilities"] == second["class_probabilities"]


def test_old_placeholder_runs_are_not_served_as_results(client, scan_id_for):
    scan_id = scan_id_for("old.npy", npy_bytes(np.zeros((28, 28, 28), dtype=np.uint8)))
    with TestingSessionLocal() as db:
        run = InferenceRun(scan_id=scan_id, model_name="MedNet-3D-CNN", model_version="v1.2.0")
        db.add(run)
        run.mark_completed("Malignant Suspicion", 0.9)
        db.commit()
        run_id = run.id
    assert client.get(f"/api/v1/inference/scans/{scan_id}/latest").status_code == 404
    assert "placeholder" in client.get(f"/api/v1/inference/runs/{run_id}").json()["warnings"][0]


def test_report_contains_only_computed_values(client, test_split, scan_id_for):
    scan_id = scan_id_for("report.npy", npy_bytes(test_split[0][0]))
    run = client.post(f"/api/v1/inference/scans/{scan_id}/predict").json()
    report = client.post("/api/v1/reports/generate", json={"scan_id": scan_id, "inference_run_id": run["id"]}).json()
    assert run["primary_prediction"] in report["findings"] and "NOT MEASURED" in report["findings"]
    text = json.dumps(report).lower()
    assert "spiculated" not in text and "120 kvp" not in text and "biopsy" not in text

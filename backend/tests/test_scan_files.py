"""Every kind of upload is read for real or refused. Nothing is replaced by made-up data."""

import io

import numpy as np
import pytest

from app.models.sql.report import ReportStatusEnum
from app.services.dicom_processor import dicom_processor
from app.services.storage_service import storage_service
from app.services.surface_service import build_surfaces
from tests.ct_files import chest_volume, dicom_bytes, dicom_zip, nifti_bytes, zip_bytes

SPACING = (2.0, 0.8, 0.7)


@pytest.fixture
def patient_id(client):
    mrn = f"MRN-FILES-{np.random.default_rng().integers(1 << 40)}"
    return client.post("/api/v1/patients", json={"medical_record_number": mrn, "full_name": "Test"}).json()["id"]


@pytest.fixture
def upload(client, patient_id):
    def send(name, content, status=201):
        res = client.post("/api/v1/scans/upload", data={"patient_id": patient_id},
                          files={"file": (name, io.BytesIO(content), "application/octet-stream")})
        assert res.status_code == status, res.text
        return res.json() if status != 201 else client.get(f"/api/v1/scans/{res.json()['scan_id']}").json()
    return send


def marked_volume():
    """A chest with one bright block, so that a flipped or swapped axis is noticed."""
    volume = chest_volume()
    volume[30:34, 10:14, 44:52] = 900.0
    return volume


def read(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    return dicom_processor.load_and_reconstruct_volume(storage_service.extract_zip_if_needed(str(path), "T"), "T")


@pytest.mark.parametrize("name, content", [
    ("flat.zip", lambda v: dicom_zip(v, spacing=SPACING)),
    ("folders.zip", lambda v: dicom_zip(v, folder="study/series 1/", spacing=SPACING)),
    ("scan.nii.gz", lambda v: nifti_bytes(v, SPACING)),
    ("nifti.zip", lambda v: zip_bytes({"a/scan.nii.gz": nifti_bytes(v, SPACING)})),
])
def test_same_volume_from_every_format(tmp_path, monkeypatch, name, content):
    monkeypatch.setattr(storage_service, "upload_dir", str(tmp_path))
    volume = marked_volume()
    got, metadata = read(tmp_path, name, content(volume))
    np.testing.assert_allclose(got, volume, atol=0.5)
    assert metadata["spacing_from_file"] and not metadata.get("is_synthetic")
    np.testing.assert_allclose([metadata["slice_thickness_mm"], *metadata["pixel_spacing"]], SPACING, atol=1e-5)


def test_slices_are_sorted_by_position_and_the_largest_series_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_service, "upload_dir", str(tmp_path))
    volume = marked_volume()
    files = {f"{len(volume) - i:03d}.dcm": dicom_bytes(p, i * 2.5, (5.0, 1.0, 1.0), SeriesInstanceUID="1.2.3")
             for i, p in enumerate(volume)}
    files["scout.dcm"] = dicom_bytes(np.zeros((64, 64)), 0, SeriesInstanceUID="1.2.4")
    files["readme.txt"] = b"hello"
    got, metadata = read(tmp_path, "mixed.zip", zip_bytes(files))
    np.testing.assert_allclose(got, volume, atol=0.5)
    assert metadata["slice_thickness_mm"] == 2.5  # distance of the slices, not SliceThickness


@pytest.mark.parametrize("name", ["scan.nii.gz", "folders.zip"])
def test_upload_to_result(client, upload, name):
    volume = marked_volume()
    scan = upload(name, nifti_bytes(volume) if name.endswith("gz") else dicom_zip(volume, folder="a/b/"))
    assert scan["status"] == "PROCESSED" and scan["slice_count"] == 40
    assert scan["dicom_metadata"]["scanner_manufacturer"] is None
    run = client.post(f"/api/v1/inference/scans/{scan['id']}/predict").json()
    assert run["status"] == "COMPLETED" and run["is_synthetic_input"] is False


def test_scanner_name_comes_from_the_file(upload):
    scan = upload("s.zip", dicom_zip(chest_volume(), Manufacturer="ACME", ManufacturerModelName="One"))
    assert scan["dicom_metadata"]["scanner_manufacturer"] == "ACME One"


def test_one_dicom_slice_is_shown_but_not_classified(client, upload):
    scan = upload("slice.dcm", dicom_bytes(chest_volume()[20]))
    assert scan["status"] == "PROCESSED" and scan["slice_count"] == 1
    assert client.get(f"/api/v1/scans/{scan['id']}/slices/0").status_code == 200
    assert client.get(f"/api/v1/scans/{scan['id']}/surface").json()["parts"] == []
    res = client.post(f"/api/v1/inference/scans/{scan['id']}/predict")
    assert res.status_code == 422 and "only one slice" in res.json()["detail"]


@pytest.mark.parametrize("name, content, message", [
    ("broken.dcm", b"not a dicom file", "No CT images"),
    ("text.zip", zip_bytes({"a.txt": b"hello"}), "No CT images"),
    ("broken.nii.gz", b"not a nifti file", "NIfTI file cannot be read"),
    ("broken.npy", b"not an array", ".npy file cannot be read"),
    ("flat.npy", None, "3D array"),
    ("brain.dcm", dicom_bytes(np.zeros((32, 32)), Modality="MR"), "type MR"),
])
def test_unreadable_files_give_an_error_and_no_result(client, upload, name, content, message):
    if content is None:
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((5, 5)))
        content = buffer.getvalue()
    scan = upload(name, content)
    assert scan["status"] == "FAILED" and message in scan["error_message"]
    for path in (f"/api/v1/inference/scans/{scan['id']}/predict",):
        res = client.post(path)
        assert res.status_code == 422 and message in res.json()["detail"]
    assert client.get(f"/api/v1/inference/scans/{scan['id']}/latest").status_code == 404
    assert client.get(f"/api/v1/scans/{scan['id']}/surface").status_code == 422


def test_pictures_are_refused(upload):
    assert ".jpg" in upload("holiday.jpg", b"\xff\xd8", status=415)["detail"]


def test_demo_scan_is_marked_as_computer_made(client):
    scan = client.post("/api/v1/scans/sample").json()
    run = client.post(f"/api/v1/inference/scans/{scan['scan_id']}/predict").json()
    assert run["is_synthetic_input"] is True and "not a patient scan" in run["warnings"][0]
    detail = client.get(f"/api/v1/scans/{scan['scan_id']}").json()
    assert "computer-made" in detail["dicom_metadata"]["scanner_manufacturer"]
    assert client.get(f"/api/v1/scans/{scan['scan_id']}/surface").json()["is_synthetic"] is True


def test_surfaces_have_the_right_place_size_and_direction():
    parts = {p["name"]: p for p in build_surfaces(chest_volume(60, 64), (3.0, 5.0, 5.0))}
    assert set(parts) == {"Lungs", "Body surface"} and parts["Body surface"]["hidden"]
    for part in parts.values():
        v, f = np.array(part["vertices"]), np.array(part["faces"])
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0  # front sides look outside
    size = np.ptp(np.array(parts["Body surface"]["vertices"]), axis=0)
    # wide 0.9 x 320 mm, high 60 x 3 mm, deep 0.8 x 320 mm
    np.testing.assert_allclose(size, [288, 180, 256], atol=12)


def test_automatic_report_is_an_unsigned_draft(client, upload):
    scan = upload("s.zip", dicom_zip(chest_volume()))
    client.post(f"/api/v1/inference/scans/{scan['id']}/predict")
    report = client.post("/api/v1/reports/generate", json={"scan_id": scan["id"]}).json()
    assert report["radiologist_name"] == "Not reviewed by a radiologist"
    assert report["status"] == ReportStatusEnum.DRAFT.value
    assert report["clinical_history"] == "No clinical history was entered."
    assert "M.D." not in str(report)

# MedVision 3D CT Backend - REST API Contract Specification

> **Research and education tool, not for medical use.** It is not tested or approved for patients, and its output is not a diagnosis.

**Base URL**: `http://localhost:8000/api/v1`  
**Interactive Docs**: `http://localhost:8000/docs` (Swagger UI) / `http://localhost:8000/redoc` (ReDoc)

---

## 1. System Health & Diagnostics

### `GET /health`
Returns the runtime health of all dependent services and ML model readiness.

**Response `200 OK`**:
```json
{
  "status": "ONLINE",
  "service": "MedVision 3D CT Backend",
  "environment": "production",
  "database": {
    "relational_db": "HEALTHY",
    "nosql_mongo": "CONNECTED"
  },
  "ml_inference": {
    "model_name": "NoduleCNN3D",
    "model_version": "v2.0.0",
    "is_loaded": true,
    "weights_source": "nodule_cnn.onnx",
    "error": null,
    "classes": ["Benign", "Malignant"],
    "target_tensor_shape": [1, 28, 28, 28]
  }
}
```

---

## 2. Patient Records Management

### `POST /patients`
Registers a new patient record with a unique Medical Record Number (MRN).

**Request Body**:
```json
{
  "medical_record_number": "MRN-2026-9042",
  "full_name": "Jane Doe",
  "date_of_birth": "1968-04-12",
  "gender": "FEMALE",
  "contact_email": "jane.doe@example.com",
  "contact_phone": "+1-555-0199",
  "medical_history_notes": "40 pack-year smoking history, persistent cough."
}
```

**Response `201 Created`**:
```json
{
  "id": 1,
  "medical_record_number": "MRN-2026-9042",
  "full_name": "Jane Doe",
  "date_of_birth": "1968-04-12",
  "gender": "FEMALE",
  "contact_email": "jane.doe@example.com",
  "contact_phone": "+1-555-0199",
  "medical_history_notes": "40 pack-year smoking history, persistent cough.",
  "created_at": "2026-09-26T10:45:00.000Z",
  "updated_at": "2026-09-26T10:45:00.000Z"
}
```

### `GET /patients`
Lists patients with pagination and optional search filter.

**Query Parameters**:
- `page` (integer, default 1)
- `limit` (integer, default 20)
- `search` (string, optional: filter by name or MRN)

---

## 3. CT Scan Upload & 3D Reconstruction

### `POST /scans/upload`
Uploads a CT scan in multi-part format (`.dcm`, `.zip` of a DICOM series with or without folders, `.nii`, `.nii.gz`, or `.npy`).

- Other file types are refused with `415`.
- Reading runs in the background. Ask `GET /scans/{scan_id}` until `status` is `PROCESSED` or `FAILED`; `error_message` says why a file could not be read.
- A file without a CT volume never gets a result: `predict` and `surface` answer `422`.
- One DICOM slice can be viewed, but not classified.

**Request (Multipart Form-Data)**:
- `file`: Binary file stream
- `patient_id`: `1` (integer)
- `modality`: `"CT"` (string, default: `"CT"`)
- `anatomical_region`: `"Chest / Thorax"` (string)
- `auto_process`: `true` (boolean, default: `true`)

**Response `201 Created`**:
```json
{
  "scan_id": 1,
  "scan_uid": "SCAN_A1091C9F24D8",
  "patient_id": 1,
  "modality": "CT",
  "anatomical_region": "Chest / Thorax",
  "original_filename": "chest_scan_series.zip",
  "file_size_bytes": 14589200,
  "status": "PROCESSING",
  "message": "Scan uploaded successfully. 3D reconstruction pipeline initiated.",
  "created_at": "2026-09-26T10:46:00.000Z"
}
```

### `POST /scans/{scan_id}/process`
Triggers or re-runs 3D volumetric reconstruction and Hounsfield Unit calibration.

### `GET /scans/{scan_id}/surface`
Triangle surfaces for the 3D viewer, from simple HU thresholds (not a measured segmentation): `parts` (`name`, `color`, `hidden`, `vertices` in mm, `faces`), `volume_shape`, `spacing_mm`, `spacing_from_file`, `is_synthetic`.

### `GET /scans/{scan_id}`
Returns scan status along with DICOM acquisition parameters stored in MongoDB.

---

## 4. 3D CNN Model Inference

### `POST /inference/scans/{scan_id}/predict`
Classifies **one 28 x 28 x 28 mm crop** of the scan as benign or malignant. The model is not a detector.

Which crop is used (`analysed_region.source`):

| Source | When |
|---|---|
| `given_position` | `nodule_center_voxel` was sent (voxels of the uploaded volume) |
| `whole_nodule_crop` | The upload is a 28x28x28 `.npy` crop with grey values 0-255 |
| `demo_nodule_position` | Synthetic demo volume |
| `volume_centre` | Full scan without a position. The answer contains a warning |

**Request Body** (all fields are optional; `confidence_threshold` and `run_gradcam_saliency` are accepted for old clients and have no effect):
```json
{
  "nodule_center_voxel": { "z": 60, "y": 210, "x": 145 }
}
```

**Response `200 OK`** (example values):
```json
{
  "id": 1,
  "scan_id": 1,
  "patient_id": 1,
  "model_name": "NoduleCNN3D",
  "model_version": "v2.0.0",
  "status": "COMPLETED",
  "primary_prediction": "Malignant",
  "confidence_score": 0.8,
  "risk_level": "HIGH",
  "processing_time_ms": 12.4,
  "class_probabilities": { "Benign": 0.2, "Malignant": 0.8 },
  "decision_threshold": 0.7301,
  "analysed_region": {
    "source": "given_position",
    "center_voxel": { "z": 60, "y": 210, "x": 145 },
    "size_mm": [28, 28, 28],
    "spacing_mm": [1.25, 0.7, 0.7],
    "volume_shape": [120, 512, 512]
  },
  "is_synthetic_input": false,
  "model_scope": "Classifies one 28x28x28 mm crop around a lung nodule as benign or malignant...",
  "warnings": [],
  "lesions_detected_count": null,
  "lesions": [],
  "slice_abnormality_scores": [0.0, 0.0, 0.31, 1.0, 0.42, ...],
  "volumetric_metrics": {
    "total_lung_volume_cm3": null,
    "total_lesion_volume_mm3": null,
    "lung_involvement_percentage": null
  },
  "started_at": "2026-12-25T10:46:10.000Z",
  "completed_at": "2026-12-25T10:46:10.140Z"
}
```

`null` means "not measured". `risk_level` is only a label for the class (`LOW` = Benign, `HIGH` = Malignant).

**Errors:** `404` unknown scan, `422` position outside the volume, `503` the trained model files are missing (there is never a replacement result).

### `GET /inference/scans/{scan_id}/slice-heatmap/{slice_idx}`
Returns the class activation map of one axial slice as a 16x16 grid (0 outside the analysed crop). `lesions_on_slice` is always empty.

---

## 5. Report Texts

### `POST /reports/generate`
Generates a report text from the values that were really computed. Everything else is listed as "not measured".

**Request Body**:
```json
{
  "scan_id": 1,
  "inference_run_id": 1,
  "radiologist_name": "Not reviewed by a radiologist"
}
```

**Response `201 Created`**:
```json
{
  "id": 1,
  "scan_id": 1,
  "patient_id": 1,
  "inference_run_id": 1,
  "radiologist_name": "Not reviewed by a radiologist",
  "clinical_history": "40 pack-year smoking history, persistent cough.",
  "technique": "Uploaded chest CT volume. A 28 x 28 x 28 mm crop with 1 mm voxels was given to a 3D CNN...",
  "findings": "1. AUTOMATIC ANALYSIS: One crop was classified by NoduleCNN3D v2.0.0: Malignant (malignant score 0.80, ...)...",
  "impression": "Model output for the analysed crop: Malignant (...). This is not a diagnosis. A radiologist has to review the images.",
  "recommendations": "The software gives no treatment or follow-up advice...",
  "status": "DRAFT",
  "created_at": "2026-09-26T10:47:00.000Z",
  "updated_at": "2026-09-26T10:47:00.000Z"
}
```

### `PUT /reports/{report_id}`
Updates, amends, or adds final radiologist sign-off to a report.

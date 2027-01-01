# MedVision 3D CT Backend - System Architecture & Design

> **Research and education tool, not for medical use.** It is not tested or approved for patients, and its output is not a diagnosis.

## 1. Executive Architecture Overview

MedVision is an academic medical AI backend for 3D Computed Tomography (CT) volumes: reconstruction, benign / malignant classification of one nodule crop, and automatic report texts. It is not for medical use.

```mermaid
flowchart TD
    subgraph Clients["Clients & PACS Integration"]
        PACS["PACS / DICOM Workstation"]
        WebUI["Clinician / Radiologist Web Portal"]
        Mobile["Mobile / Tablet App"]
    end

    subgraph Gateway["API & Ingress Layer"]
        Proxy["Reverse Proxy / Nginx (Port 80/443)"]
    end

    subgraph BackendCore["FastAPI Backend Services (Port 8000)"]
        Router["API Router (v1)"]
        Auth["Auth & Security Guard"]
        PatientMgr["Patient Record Service"]
        ScanMgr["CT Scan Upload & Stream Service"]
        Reconstruct["3D Volumetric Reconstruction Engine"]
        InferenceEngine["3D CNN Inference Service (MedNet-3D)"]
        ReportGen["Report Text Generator"]
    end

    subgraph StorageLayer["Persistence & Storage Tier"]
        Postgres[(PostgreSQL 16: Relational DB)]
        Mongo[(MongoDB 7.0: NoSQL Document Store)]
        VolumeStore["Persistent Volume Store (Raw & Processed .npy)"]
        RedisQueue[(Redis 7: Queue & Cache)]
    end

    Clients --> Proxy
    Proxy --> Router
    Router --> Auth
    Auth --> PatientMgr
    Auth --> ScanMgr
    Auth --> InferenceEngine
    Auth --> ReportGen

    PatientMgr --> Postgres
    ScanMgr --> Postgres
    ScanMgr --> VolumeStore
    ScanMgr --> Mongo
    Reconstruct --> VolumeStore
    Reconstruct --> Mongo

    InferenceEngine --> Postgres
    InferenceEngine --> Mongo
    InferenceEngine --> VolumeStore
    InferenceEngine -.-> RedisQueue

    ReportGen --> Postgres
    ReportGen --> Mongo
```

---

## 2. Comparative Technology Evaluation

### A. FastAPI
- **Asynchronous Concurrency**: Built on Starlette and Uvicorn with native Python `async`/`await` support. High throughput for non-blocking I/O during large volumetric image file uploads and database writes.
- **Data Validation & Typing**: Integrated with Pydantic v2 for automatic request parsing, strict schema validation, and low latency serialization.
- **Automated OpenAPI / Swagger**: Generates live, interactive Swagger UI (`/docs`) and ReDoc (`/redoc`) documentation with zero maintenance overhead.

### B. PostgreSQL (Relational Database)
- **Role**: Serves as the primary source of truth for ACID-compliant structured medical records.
- **Entities**:
  - `patients`: Demographics, Medical Record Numbers (MRN), contact information, clinical histories.
  - `ct_scans`: Metadata indices, file storage paths, voxel dimensional parameters, processing lifecycle state.
  - `inference_runs`: Model versioning, run execution timestamps, categorical findings, confidence scores, risk categories, runtime latencies.
  - `reports`: Automatic report texts, name of the reviewer, status.
- **Referential Integrity**: Foreign key constraints with cascading deletes ensure orphan-free medical records.

### C. MongoDB (NoSQL Document Store)
- **Role**: Stores high-dimensional, polymorphic, and semi-structured medical imaging data.
- **Collections**:
  - `dicom_metadata`: Variable-length DICOM header tags (e.g., manufacturer-specific tags, acquisition parameters, slice positions, rescale factors).
  - `inference_payloads`: Rich 3D lesion detections, 3D bounding box coordinates $[z_{\min}, z_{\max}, y_{\min}, y_{\max}, x_{\min}, x_{\max}]$, lesion millimeter centroids, volumetric segmentations, and slice-by-slice abnormality probability arrays.

### D. Docker & Container Orchestration
- **Reproducibility**: Guarantees identical C-extensions, CUDA/CPU math libraries, and Python runtime across staging and production.
- **Security**: Runs as a non-root system user (`medvision`). There is no login, no audit log and no encryption yet, so do not store data of real patients. No HIPAA / GDPR check was done.
- **Service Isolation**: Decouples API services, PostgreSQL, MongoDB, and Redis into separate network-isolated containers with internal health checks.

---

## 3. End-to-End Medical Data Flow

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Radiologist / Client
    participant API as FastAPI Backend
    participant Storage as File / Volume Store
    participant PG as PostgreSQL
    participant Mongo as MongoDB
    participant Model as 3D CNN Model Service

    Clinician->>API: 1. POST /api/v1/patients (Register Patient)
    API->>PG: Insert Patient (MRN, Demographics)
    PG-->>API: Patient Record Created
    API-->>Clinician: 201 Created (Patient ID)

    Clinician->>API: 2. POST /api/v1/scans/upload (Multipart DICOM/ZIP)
    API->>Storage: Stream file chunks to disk
    API->>PG: Record CTScan (Status: UPLOADED)
    API->>API: Background 3D Reconstruction Task
    API->>Storage: Convert HU, Lung Window (-600, 1500), Resample to (32, 64, 64)
    API->>PG: Update CTScan (Status: PROCESSED, slice_count=32)
    API->>Mongo: Store DICOM header parameters
    API-->>Clinician: 201 Created (Scan ID, Processing Queued)

    Clinician->>API: 3. POST /api/v1/inference/scans/{id}/predict
    API->>PG: Insert InferenceRun (Status: RUNNING)
    API->>Model: Classify one nodule crop (1, 1, 28, 28, 28)
    Model->>Model: 3D convolutions, sigmoid score, class activation map
    Model-->>API: Scores for both classes, activation map
    API->>Mongo: Store InferencePayloadDocument (Analysed region, heatmaps)
    API->>PG: Update InferenceRun (Status: COMPLETED, Confidence, Risk Level)
    API-->>Clinician: 200 OK (Prediction, analysed region, warnings)

    Clinician->>API: 4. POST /api/v1/reports/generate
    API->>PG: Fetch Patient, Scan, and InferenceRun
    API->>Mongo: Fetch inference document
    API->>API: Write the report text from computed values
    API->>PG: Save report text (Status: DRAFT)
    API-->>Clinician: 201 Created (report text)
```

---

## 4. 3D Volumetric Preprocessing & CNN Inference Pipeline

### A. Hounsfield Unit (HU) Calibration
Raw DICOM pixel values $p$ are calibrated into physically meaningful tissue attenuation units:
$$\text{HU} = p \times \text{RescaleSlope} + \text{RescaleIntercept}$$

### B. Clinical Lung Windowing
CT scans contain a wide dynamic range $(-1024 \text{ to } +3000\text{ HU})$. For thoracic nodule detection, lung windowing is applied with Window Center $L = -600\text{ HU}$ and Window Width $W = 1500\text{ HU}$:
$$\text{Lower} = L - \frac{W}{2} = -1350\text{ HU}, \quad \text{Upper} = L + \frac{W}{2} = +150\text{ HU}$$
$$\text{HU}_{\text{norm}} = \frac{\text{clip}(\text{HU}, \text{Lower}, \text{Upper}) - \text{Lower}}{\text{Upper} - \text{Lower}} \in [0.0, 1.0]$$

### C. Preview Volume for the Viewer
For the viewer (not for the model), scans are resampled to uniform tensor dimensions:
$$\mathbf{T} \in \mathbb{R}^{B \times C \times D \times H \times W} = (1, 1, 32, 64, 64)$$

### D. Model Input
A cube of 28 x 28 x 28 mm around the nodule position is cut from the original volume, resampled to 1 mm voxels, clipped to -1024...400 HU and scaled to 0...1. The code is in `backend/app/ml/nodule_preprocessing.py` and is shared with the training script.

### E. 3D CNN Architecture (`NoduleCNN3D`)
- **Five convolution blocks** ($3 \times 3 \times 3$ filters, batch normalization, ReLU) with 16, 32, 32, 64 and 64 channels; two of them halve the resolution.
- **Global average pooling** and **one linear layer** with a sigmoid: score for "Malignant". The class is decided with a threshold that was chosen on the validation split.
- **Class activation map (CAM)**: shows which places of the crop raise the malignant score. It is not a detection and gives no bounding boxes or volumes.
- Training: `scripts/train_nodule_model.py`. Measured results: see the README.

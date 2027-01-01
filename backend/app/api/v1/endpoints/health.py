"""System Health & ML Model Readiness Endpoint.

Provides operational health diagnostics at `/api/v1/health`, verifying:
- Relational database connectivity (PostgreSQL / SQLite)
- MongoDB NoSQL connection status (or standalone fallback store)
- 3D CNN model memory load state (`model_service.model.is_loaded`) and warmup readiness
"""

import os

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.mongo import get_mongo
from app.db.session import get_db
from app.services.model_service import MODEL_SCOPE, model_service

router = APIRouter()


@router.get("", summary="System Health & Diagnostic Status")
def check_health(db: Session = Depends(get_db)):
    """Returns operational health across databases and the preloaded 3D CNN inference engine."""
    # 1. Verify Relational DB connectivity
    relational_db_healthy = True
    relational_db_status = "HEALTHY"
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        relational_db_healthy = False
        relational_db_status = f"UNHEALTHY: {str(exc)}"

    # 2. Verify MongoDB NoSQL connectivity
    mongo = get_mongo()
    mongo_status = "CONNECTED" if mongo.is_connected else "STANDALONE_FALLBACK_ACTIVE"

    # 3. Verify 3D CNN Model memory load & warmup readiness
    model_loaded = bool(model_service.model.is_loaded)
    model_warmed_up = bool(getattr(model_service, "is_warmed_up", False))
    overall_status = "ONLINE" if (relational_db_healthy and model_loaded) else "DEGRADED"

    return {
        "status": overall_status,
        "service": settings.PROJECT_NAME,
        "environment": settings.ENVIRONMENT,
        "database": {
            "relational_db": relational_db_status,
            "nosql_mongo": mongo_status,
        },
        "ml_inference": {
            "model_name": model_service.model.name,
            "model_version": model_service.model.version,
            "device": settings.MODEL_DEVICE,
            "is_loaded": model_loaded,
            "is_warmed_up": model_warmed_up,
            "warmup_duration_ms": getattr(model_service, "warmup_duration_ms", None),
            "weights_source": os.path.basename(model_service.model.weights_path) if model_loaded else None,
            "error": model_service.model.load_error,
            "classes": model_service.model.classes,
            "test_metrics": model_service.model.info.get("test"),
            "scope": MODEL_SCOPE,
            "target_tensor_shape": [1, 28, 28, 28],
        },
    }

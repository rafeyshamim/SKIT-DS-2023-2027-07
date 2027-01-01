"""Application Configuration and Environment Settings.

Defines global configuration for:
- API metadata and routing
- Storage file paths (uploads, processed 3D volumes)
- Database credentials (PostgreSQL relational and MongoDB NoSQL)
- 3D CNN Deep Learning model architecture, target tensor shapes, and checkpoints
"""

import os
from typing import List, Tuple

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    HAS_SETTINGS = True
except ImportError:
    from pydantic import BaseModel
    HAS_SETTINGS = False
    BaseSettings = BaseModel


class Settings(BaseSettings):
    """Global system configuration loaded from environment or defaults."""

    PROJECT_NAME: str = "MedVision 3D CT Backend"
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str = os.getenv("SECRET_KEY", "medvision_secret_jwt_key_2026_supersecure")
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() in ("1", "true", "yes")

    # Base filesystem directories
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    PROJECT_ROOT: str = os.path.dirname(BASE_DIR)

    # Volumetric Storage Paths
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", os.path.join(BASE_DIR, "data", "uploads"))
    PROCESSED_DIR: str = os.getenv("PROCESSED_DIR", os.path.join(BASE_DIR, "data", "processed"))
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "500"))

    # Relational Database (PostgreSQL with SQLite fallback for local development)
    POSTGRES_SERVER: str = os.getenv("POSTGRES_SERVER", "localhost")
    POSTGRES_PORT: int = int(os.getenv("POSTGRES_PORT", "5432"))
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "postgrespassword")
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "medvision_db")

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{os.path.join(BASE_DIR, 'medvision.db')}"
    )

    # MongoDB NoSQL Settings
    MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://root:mongopassword@localhost:27017")
    # Folder of the JSON files that replace MongoDB if it is not reachable
    MONGO_FALLBACK_DIR: str = os.getenv("MONGO_FALLBACK_DIR", os.path.join(BASE_DIR, "data", "mongo_store"))
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "medvision_metadata")

    # 3D CNN Model Configuration & Hyperparameters
    # Name, version, classes and threshold of the model come from its metrics file in MODEL_DIR.
    MODEL_DIR: str = os.getenv("MODEL_DIR", os.path.join(BASE_DIR, "app", "model_files"))
    MODEL_DEVICE: str = os.getenv("MODEL_DEVICE", "cpu")

    # Preview volume for the viewer (not the model input): (Channels, Depth, Height, Width)
    TARGET_VOLUME_SHAPE: Tuple[int, int, int, int] = (1, 32, 64, 64)
    DEFAULT_CONFIDENCE_THRESHOLD: float = float(os.getenv("DEFAULT_CONFIDENCE_THRESHOLD", "0.45"))

    # CORS Allowed Origins
    CORS_ORIGINS: List[str] = ["*"]

    if HAS_SETTINGS:
        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore"
        )


settings = Settings()

# Ensure runtime directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.PROCESSED_DIR, exist_ok=True)

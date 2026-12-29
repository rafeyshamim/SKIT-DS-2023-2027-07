"""MongoDB NoSQL Database Manager.

Manages MongoDB connections and persistence for unstructured/volumetric payloads:
- 3D nodule bounding boxes and spatial centroids (`inference_payloads`)
- Multi-slice axial abnormality heatmaps and saliency peak coordinates
- Volumetric lung quantification metrics
- DICOM volumetric header metadata (`dicom_metadata`)

Provides a transparent, atomic file-backed JSON document store fallback
when the MongoDB service is unreachable (e.g. during standalone testing).
"""

import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.core.logging import logger

INFERENCE_PAYLOADS_COLLECTION = "inference_payloads"
DICOM_METADATA_COLLECTION = "dicom_metadata"


def _sanitize_doc_id(doc_id: str) -> str:
    """Sanitizes document identifiers for safe local fallback filenames."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", str(doc_id).strip())
    return cleaned.strip("_") or uuid.uuid4().hex[:16]


def _normalize_mongo_doc(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalizes MongoDB `_id` (e.g. ObjectId) to a JSON-serializable string."""
    if doc is None:
        return None
    normalized = dict(doc)
    if "_id" in normalized and normalized["_id"] is not None:
        normalized["_id"] = str(normalized["_id"])
    return normalized


class MongoManager:
    """Manages MongoDB connections and provides a fallback file-backed document store."""

    def __init__(self):
        self.client = None
        self.db = None
        self.is_connected = False
        self._fallback_store_dir = os.path.join(settings.BASE_DIR, "data", "mongo_store")
        os.makedirs(self._fallback_store_dir, exist_ok=True)

    def _fallback_collection_dir(self, collection_name: str) -> str:
        safe_col = _sanitize_doc_id(collection_name)
        col_dir = os.path.join(self._fallback_store_dir, safe_col)
        os.makedirs(col_dir, exist_ok=True)
        return col_dir

    def _fallback_doc_path(self, collection_name: str, doc_id: str) -> str:
        return os.path.join(
            self._fallback_collection_dir(collection_name),
            f"{_sanitize_doc_id(doc_id)}.json",
        )

    def connect(self) -> None:
        """Connects to the MongoDB cluster, verifies ping status, and builds indices."""
        if settings.ENVIRONMENT == "test":
            self.client = None
            self.db = None
            self.is_connected = False
            logger.info("Test environment detected. Utilizing file-backed NoSQL document store.")
            return

        try:
            from pymongo import MongoClient

            client = MongoClient(
                settings.MONGODB_URL,
                serverSelectionTimeoutMS=1500,
                connectTimeoutMS=1500,
            )
            client.admin.command("ping")
            self.client = client
            self.db = self.client[settings.MONGODB_DATABASE]
            self.is_connected = True
            logger.info("Connected to MongoDB cluster at %s", settings.MONGODB_URL)
            self._ensure_indexes()
        except Exception as exc:
            if self.client:
                try:
                    self.client.close()
                except Exception:
                    pass
            self.client = None
            self.db = None
            self.is_connected = False
            logger.warning(
                "MongoDB not reachable (%s). Utilizing file-backed NoSQL document store at %s",
                exc,
                self._fallback_store_dir,
            )

    def _ensure_indexes(self) -> None:
        """Ensures query performance indices exist on primary NoSQL collections."""
        if not self.is_connected or self.db is None:
            return
        try:
            self.db[INFERENCE_PAYLOADS_COLLECTION].create_index("inference_run_id")
            self.db[INFERENCE_PAYLOADS_COLLECTION].create_index("scan_id")
            self.db[DICOM_METADATA_COLLECTION].create_index("scan_id")
            self.db[DICOM_METADATA_COLLECTION].create_index("scan_uid")
            logger.info("MongoDB collection indices verified.")
        except Exception as exc:
            logger.warning("Could not initialize MongoDB indices: %s", exc)

    def close(self) -> None:
        """Closes the active MongoDB client connection cleanly."""
        if self.client:
            self.client.close()
            self.client = None
            self.db = None
            self.is_connected = False
            logger.info("Closed MongoDB client connection.")

    def insert_document(self, collection_name: str, doc: Dict[str, Any]) -> str:
        """Inserts or upserts a document into MongoDB or the atomic local JSON fallback store."""
        payload = dict(doc)
        raw_id = payload.get("_id") or payload.get("id") or uuid.uuid4().hex[:16]
        doc_id = _sanitize_doc_id(str(raw_id))
        payload["_id"] = doc_id

        if self.is_connected and self.db is not None:
            try:
                self.db[collection_name].replace_one({"_id": doc_id}, payload, upsert=True)
                return doc_id
            except Exception as exc:
                logger.error("Failed to write to MongoDB: %s. Falling back to local store.", exc)

        # Atomic fallback file persistence
        file_path = self._fallback_doc_path(collection_name, doc_id)
        temp_path = f"{file_path}.{uuid.uuid4().hex[:6]}.tmp"
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
        os.replace(temp_path, file_path)
        return doc_id

    def get_document(self, collection_name: str, doc_id: Optional[str]) -> Optional[Dict[str, Any]]:
        """Retrieves a document by `_id` from MongoDB or the fallback local store."""
        if not doc_id:
            return None

        clean_id = _sanitize_doc_id(str(doc_id))
        if self.is_connected and self.db is not None:
            try:
                doc = self.db[collection_name].find_one({"_id": clean_id})
                if doc is not None:
                    return _normalize_mongo_doc(doc)
            except Exception as exc:
                logger.error("Failed to read from MongoDB: %s", exc)

        file_path = self._fallback_doc_path(collection_name, clean_id)
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as handle:
                    return json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to parse fallback document '%s': %s", file_path, exc)
        return None

    def query_documents(
        self,
        collection_name: str,
        query_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Queries documents matching exact key-value criteria."""
        query = query_filter or {}
        if self.is_connected and self.db is not None:
            try:
                return [_normalize_mongo_doc(d) for d in self.db[collection_name].find(query)]
            except Exception as exc:
                logger.error("Failed to query MongoDB: %s", exc)

        results: List[Dict[str, Any]] = []
        col_dir = self._fallback_collection_dir(collection_name)
        for fname in sorted(os.listdir(col_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(col_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if all(data.get(k) == v for k, v in query.items()):
                    results.append(data)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable fallback document '%s': %s", fpath, exc)
        return results

    def count_documents(
        self,
        collection_name: str,
        query_filter: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Returns number of documents matching `query_filter`."""
        query = query_filter or {}
        if self.is_connected and self.db is not None:
            try:
                return int(self.db[collection_name].count_documents(query))
            except Exception as exc:
                logger.error("Failed to count MongoDB documents: %s", exc)

        return len(self.query_documents(collection_name, query))

    def delete_document(self, collection_name: str, doc_id: Optional[str]) -> bool:
        """Deletes a document by `_id` from MongoDB and local fallback store."""
        if not doc_id:
            return False

        clean_id = _sanitize_doc_id(str(doc_id))
        deleted = False
        if self.is_connected and self.db is not None:
            try:
                res = self.db[collection_name].delete_one({"_id": clean_id})
                deleted = res.deleted_count > 0
            except Exception as exc:
                logger.error("Failed to delete from MongoDB: %s", exc)

        file_path = self._fallback_doc_path(collection_name, clean_id)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                deleted = True
            except OSError as exc:
                logger.warning("Failed to remove fallback file '%s': %s", file_path, exc)
        return deleted

    def save_inference_payload(self, payload: Dict[str, Any]) -> str:
        """Persists a 3D inference payload document into `inference_payloads`."""
        return self.insert_document(INFERENCE_PAYLOADS_COLLECTION, payload)

    def get_inference_payload(
        self,
        payload_id: Optional[str] = None,
        inference_run_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieves an inference payload by document ID or SQL `inference_run_id`."""
        if payload_id:
            doc = self.get_document(INFERENCE_PAYLOADS_COLLECTION, payload_id)
            if doc is not None:
                return doc
        if inference_run_id is not None:
            docs = self.query_documents(
                INFERENCE_PAYLOADS_COLLECTION,
                {"inference_run_id": inference_run_id},
            )
            return docs[0] if docs else None
        return None


mongo_manager = MongoManager()


def get_mongo() -> MongoManager:
    """Dependency / accessor returning the global MongoManager instance."""
    return mongo_manager


__all__ = [
    "INFERENCE_PAYLOADS_COLLECTION",
    "DICOM_METADATA_COLLECTION",
    "MongoManager",
    "mongo_manager",
    "get_mongo",
]

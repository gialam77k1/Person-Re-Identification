from __future__ import annotations

import math
import re
import threading
import uuid
from datetime import date
from typing import Any

from src.trace_api.clients import (
    InferenceClient,
    MlflowRegistryClient,
    QdrantGalleryClient,
    S3GalleryStore,
    TraceUpstreamError,
)
from src.trace_api.config import TraceSettings
from src.trace_api.simulation import UploadedAsset, prepare_simulated_gallery
from src.trace_api.store import TraceStore


class TraceServiceError(RuntimeError):
    pass


def collection_name(release_id: str, gallery_revision: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", release_id.lower()).strip("_")
    return f"reid_trace_{slug}_{gallery_revision[:12]}"[:200]


class TraceService:
    def __init__(
        self,
        settings: TraceSettings,
        *,
        store: TraceStore | None = None,
        inference: InferenceClient | None = None,
        registry: MlflowRegistryClient | None = None,
        qdrant: QdrantGalleryClient | None = None,
        objects: S3GalleryStore | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or TraceStore(settings.database_path)
        self.inference = inference or InferenceClient(settings.inference_api_url, settings.request_timeout_seconds)
        self.registry = registry or MlflowRegistryClient(settings.mlflow_url, settings.request_timeout_seconds)
        self.qdrant = qdrant or QdrantGalleryClient(
            settings.qdrant_url, settings.qdrant_alias, settings.request_timeout_seconds
        )
        self.objects = objects or S3GalleryStore(
            endpoint_url=settings.s3_endpoint_url,
            bucket=settings.s3_bucket,
            access_key=settings.s3_access_key,
            secret_key=settings.s3_secret_key,
            region=settings.s3_region,
        )
        self.reindex_lock = threading.Lock()

    def initialize(self) -> None:
        self.objects.ensure_bucket()

    def close(self) -> None:
        self.inference.close()
        self.registry.close()
        self.qdrant.close()

    def status(self) -> dict[str, Any]:
        state = self.store.state()
        runtime_release = ""
        registry_release = ""
        registry_version = ""
        model_info: dict[str, Any] = {}
        errors: list[str] = []
        try:
            model_info = self.inference.model_info()
            runtime_release = str(model_info.get("release_id") or "")
        except TraceUpstreamError as exc:
            errors.append(str(exc))
        if runtime_release:
            try:
                champion = self.registry.champion(runtime_release.partition(":")[0], self.settings.champion_alias)
                registry_release = champion["release_id"]
                registry_version = champion["registry_version"]
            except TraceUpstreamError as exc:
                errors.append(str(exc))

        gallery_release = str(state.get("gallery_release") or "")
        runtime_is_champion = bool(runtime_release and registry_release and runtime_release == registry_release)
        synchronized = bool(
            runtime_is_champion
            and gallery_release == runtime_release
            and state.get("status") == "READY"
            and state.get("active_revision") == state.get("desired_revision")
        )
        desired = str(state.get("desired_revision") or "")
        summary = self.store.revision_summary(desired or state.get("active_revision"))
        total = int(state.get("total") or 0)
        processed = int(state.get("processed") or 0)
        return {
            "status": "SYNCHRONIZED" if synchronized else "ATTENTION",
            "synchronized": synchronized,
            "runtime_is_champion": runtime_is_champion,
            "runtime_release": runtime_release or None,
            "registry_release": registry_release or None,
            "registry_version": registry_version or None,
            "gallery_release": gallery_release or None,
            "gallery_alias": self.settings.qdrant_alias,
            "gallery_state": state.get("status", "EMPTY"),
            "gallery_error": state.get("error"),
            "active_collection": state.get("active_collection"),
            "active_revision": state.get("active_revision"),
            "desired_revision": state.get("desired_revision"),
            "progress": round(processed / total, 4) if total else 0.0,
            "processed": processed,
            "total": total,
            "gallery": summary,
            "model": model_info,
            "warnings": errors,
            "message": self._status_message(
                runtime_release, registry_release, gallery_release, str(state.get("status"))
            ),
        }

    @staticmethod
    def _status_message(runtime_release: str, registry_release: str, gallery_release: str, state: str) -> str:
        if not runtime_release:
            return "Inference runtime is unavailable."
        if not registry_release:
            return "Serving model is available but the MLflow champion could not be verified."
        if runtime_release != registry_release:
            return "Serving model does not match the MLflow champion."
        if state in {"PENDING", "RUNNING"}:
            return "Champion is ready; gallery embeddings are being updated in the background."
        if gallery_release != runtime_release:
            return "Search remains available with the previous gallery while re-indexing is pending."
        return "Champion, inference runtime and gallery embeddings are synchronized."

    def needs_reindex(self) -> bool:
        status = self.status()
        state = self.store.state()
        return bool(
            status["runtime_is_champion"]
            and state.get("desired_revision")
            and (
                state.get("status") in {"PENDING", "FAILED"}
                or state.get("gallery_release") != status.get("runtime_release")
                or state.get("active_revision") != state.get("desired_revision")
            )
        )

    def import_gallery(
        self,
        assets: list[UploadedAsset],
        *,
        week_start: date,
        identity_limit: int,
        min_images: int,
        max_images: int,
        seed: int,
    ) -> dict[str, Any]:
        revision, prepared = prepare_simulated_gallery(
            assets,
            week_start=week_start,
            identity_limit=identity_limit,
            min_images=min_images,
            max_images=max_images,
            seed=seed,
        )
        if self.store.revision_summary(revision)["images"]:
            self.store.update_state(desired_revision=revision, status="PENDING", error=None)
            return {"revision": revision, **self.store.revision_summary(revision), "reused": True}

        rows: list[dict[str, Any]] = []
        for item in prepared:
            occurrence_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{revision}:{item['identity_id']}:{item['captured_at']}:{item['content_sha256']}",
                )
            )
            suffix = ".png" if item["content"].startswith(b"\x89PNG") else ".jpg"
            object_key = f"gallery/{revision}/{occurrence_id}{suffix}"
            self.objects.put(object_key, item["content"], item["content_type"])
            rows.append(
                {
                    **{key: value for key, value in item.items() if key != "content"},
                    "id": occurrence_id,
                    "object_key": object_key,
                }
            )
        self.store.add_revision(revision, rows)
        return {"revision": revision, **self.store.revision_summary(revision), "reused": False}

    def reindex(self) -> None:
        if not self.reindex_lock.acquire(blocking=False):
            return
        try:
            state = self.store.state()
            revision = str(state.get("desired_revision") or "")
            if not revision:
                return
            model_info = self.inference.model_info()
            release_id = str(model_info.get("release_id") or "")
            champion = self.registry.champion(release_id.partition(":")[0], self.settings.champion_alias)
            if champion["release_id"] != release_id:
                raise TraceServiceError(
                    f"Refusing gallery re-index: runtime={release_id}, champion={champion['release_id']}"
                )
            dimension = int(model_info.get("embedding_dim") or 0)
            rows = self.store.occurrences(revision)
            if not rows or dimension <= 0:
                raise TraceServiceError("Gallery revision or embedding contract is empty")
            target = collection_name(release_id, revision)
            self.store.update_state(status="RUNNING", processed=0, total=len(rows), error=None)
            collection_exists = self.qdrant.collection_exists(target)
            if collection_exists and self.qdrant.point_count(target) != len(rows):
                # A deterministic collection name may remain after an interrupted
                # re-index. Never promote a partially materialized gallery.
                self.qdrant.delete_collection(target)
                collection_exists = False
            if not collection_exists:
                self.qdrant.create_collection(target, dimension)
                batch: list[dict[str, Any]] = []
                for index, row in enumerate(rows, start=1):
                    content, content_type = self.objects.get(row["object_key"])
                    embedding = self.inference.embed(content, row["source_name"], content_type)
                    if embedding.get("model_release") != release_id:
                        raise TraceServiceError("Champion changed while gallery was being re-indexed")
                    vector = [float(value) for value in embedding["embedding"]]
                    if len(vector) != dimension or not all(math.isfinite(value) for value in vector):
                        raise TraceServiceError("Inference API returned an invalid gallery embedding")
                    batch.append(
                        {
                            "id": row["id"],
                            "vector": vector,
                            "payload": {
                                "occurrence_id": row["id"],
                                "identity_id": row["identity_id"],
                                "display_name": row["display_name"],
                                "camera_id": row["camera_id"],
                                "captured_at": row["captured_at"],
                                "gallery_revision": revision,
                                "release_id": release_id,
                            },
                        }
                    )
                    if len(batch) == 64 or index == len(rows):
                        self.qdrant.upsert(target, batch)
                        batch = []
                    self.store.update_state(processed=index)
            if self.qdrant.point_count(target) != len(rows):
                raise TraceServiceError("Gallery index count does not match its source revision")
            self.qdrant.switch_alias(target)
            self.store.update_state(
                status="READY",
                active_collection=target,
                active_revision=revision,
                desired_revision=revision,
                gallery_release=release_id,
                processed=len(rows),
                total=len(rows),
                error=None,
            )
        except Exception as exc:
            self.store.update_state(status="FAILED", error=str(exc))
        finally:
            self.reindex_lock.release()

    def search(self, content: bytes, filename: str, content_type: str) -> dict[str, Any]:
        state = self.store.state()
        active_revision = str(state.get("active_revision") or "")
        if not active_revision or not state.get("active_collection"):
            raise TraceServiceError("Gallery is not indexed yet")
        embedding = self.inference.embed(content, filename, content_type)
        release_id = str(embedding.get("model_release") or "")
        points = self.qdrant.query([float(value) for value in embedding["embedding"]], 100)
        by_identity: dict[str, dict[str, Any]] = {}
        for point in points:
            payload = point.get("payload") if isinstance(point, dict) else None
            if not isinstance(payload, dict) or not payload.get("identity_id"):
                continue
            identity_id = str(payload["identity_id"])
            score = float(point.get("score") or 0.0)
            current = by_identity.get(identity_id)
            if current is None or score > current["similarity"]:
                by_identity[identity_id] = {
                    "identity_id": identity_id,
                    "display_name": str(payload.get("display_name") or identity_id),
                    "similarity": score,
                    "evidence_occurrence_id": str(payload.get("occurrence_id") or ""),
                }
        candidates = sorted(by_identity.values(), key=lambda item: item["similarity"], reverse=True)[:3]
        best = candidates[0] if candidates else None
        matched = bool(best and best["similarity"] >= self.settings.match_threshold)
        camera_results: list[dict[str, Any]] = [
            {"camera_id": camera_id, "matched": False}
            for camera_id in range(1, 7)
        ]
        if matched and best:
            identity_points = self.qdrant.query(
                [float(value) for value in embedding["embedding"]],
                256,
                identity_id=best["identity_id"],
            )
            best_by_camera: dict[int, dict[str, Any]] = {}
            for point in identity_points:
                payload = point.get("payload") if isinstance(point, dict) else None
                if not isinstance(payload, dict) or str(payload.get("identity_id") or "") != best["identity_id"]:
                    continue
                try:
                    camera_id = int(payload.get("camera_id"))
                    score = float(point.get("score") or 0.0)
                except (TypeError, ValueError):
                    continue
                if camera_id not in range(1, 7) or score < self.settings.match_threshold:
                    continue
                current = best_by_camera.get(camera_id)
                if current is None or score > current["similarity"]:
                    best_by_camera[camera_id] = {
                        "camera_id": camera_id,
                        "matched": True,
                        "id": str(payload.get("occurrence_id") or ""),
                        "identity_id": best["identity_id"],
                        "display_name": str(payload.get("display_name") or best["display_name"]),
                        "captured_at": str(payload.get("captured_at") or ""),
                        "similarity": score,
                    }
            camera_results = [
                best_by_camera.get(camera_id, {"camera_id": camera_id, "matched": False})
                for camera_id in range(1, 7)
            ]
        appearances = [item for item in camera_results if item["matched"]]
        gallery_release = str(state.get("gallery_release") or "")
        mismatch = bool(gallery_release and gallery_release != release_id)
        return {
            "matched": matched,
            "threshold": self.settings.match_threshold,
            "query_model_release": release_id,
            "gallery_model_release": gallery_release,
            "version_synchronized": not mismatch,
            "compatibility_mode": mismatch,
            "warning": (
                "Gallery embeddings are from a different model release; results are provisional." if mismatch else None
            ),
            "best_match": best if matched else None,
            "candidates": candidates,
            "appearances": appearances,
            "camera_results": camera_results,
        }

    def image(self, occurrence_id: str) -> tuple[bytes, str, str]:
        row = self.store.occurrence(occurrence_id)
        if row is None:
            raise KeyError(occurrence_id)
        content, content_type = self.objects.get(row["object_key"])
        filename = row["source_name"].split("/")[-1]
        return content, content_type, filename

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mimetypes
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import httpx


TOP_K = 3
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
REID_FILENAME = re.compile(
    r"^(?P<person_id>-?\d+)_c(?P<camera_id>\d+)(?:s\d+)?(?:_|$)",
    re.IGNORECASE,
)


class ChampionSearchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Identity:
    person_id: int
    camera_id: int


@dataclass(frozen=True)
class GalleryEmbedding:
    path: Path
    embedding: tuple[float, ...]
    identity: Identity | None


def parse_identity(path: Path) -> Identity | None:
    match = REID_FILENAME.match(path.stem)
    if match is None:
        return None
    return Identity(
        person_id=int(match.group("person_id")),
        camera_id=int(match.group("camera_id")),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ChampionSearchError(
            f"Embedding dimensions differ or are empty: {len(left)} != {len(right)}"
        )
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    denominator = left_norm * right_norm
    if not math.isfinite(denominator) or denominator <= 0:
        raise ChampionSearchError("Embedding has an invalid norm.")
    score = dot / denominator
    if not math.isfinite(score):
        raise ChampionSearchError("Cosine similarity is not finite.")
    return float(score)


def rank_gallery(
    query_embedding: Sequence[float],
    query_identity: Identity | None,
    gallery: Sequence[GalleryEmbedding],
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for item in gallery:
        # Match the standard ReID protocol: the same identity observed by the
        # same camera is not a valid retrieval target.
        if query_identity is not None and item.identity == query_identity:
            continue
        correct = (
            query_identity is not None
            and item.identity is not None
            and query_identity.person_id == item.identity.person_id
        )
        ranked.append(
            {
                "image": str(item.path),
                "person_id": item.identity.person_id if item.identity else None,
                "camera_id": item.identity.camera_id if item.identity else None,
                "similarity": cosine_similarity(query_embedding, item.embedding),
                "match": (
                    correct
                    if query_identity is not None and item.identity is not None
                    else None
                ),
            }
        )
    ranked.sort(key=lambda value: value["similarity"], reverse=True)
    return [{"rank": index, **item} for index, item in enumerate(ranked[:TOP_K], start=1)]


def image_paths(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


class ChampionEmbeddingClient:
    def __init__(
        self,
        *,
        api_url: str,
        tracking_uri: str,
        champion_alias: str,
        timeout: float,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.tracking_uri = tracking_uri
        self.champion_alias = champion_alias
        self.http = httpx.Client(timeout=timeout)
        self.model_info: dict[str, Any] = {}
        self.champion_registry_version = ""

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> ChampionEmbeddingClient:
        self.verify_champion()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _json_get(self, endpoint: str) -> dict[str, Any]:
        try:
            response = self.http.get(f"{self.api_url}{endpoint}")
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ChampionSearchError(f"Cannot read {endpoint} from {self.api_url}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ChampionSearchError(f"{endpoint} did not return a JSON object.")
        return payload

    def verify_champion(self) -> None:
        ready = self._json_get("/ready")
        checks = ready.get("checks")
        if ready.get("status") != "ready" or not isinstance(checks, dict) or not all(checks.values()):
            raise ChampionSearchError(f"Inference API is not ready: {ready}")

        model_info = self._json_get("/model-info")
        active_release = str(model_info.get("release_id", "")).strip()
        if not active_release or ":" not in active_release:
            raise ChampionSearchError(f"Invalid active release in /model-info: {active_release!r}")

        model_name = active_release.partition(":")[0]
        try:
            import mlflow
            from mlflow import MlflowClient

            mlflow.set_tracking_uri(self.tracking_uri)
            champion = MlflowClient().get_model_version_by_alias(
                model_name, self.champion_alias
            )
        except Exception as exc:
            raise ChampionSearchError(
                f"Cannot resolve MLflow alias {model_name}@{self.champion_alias} "
                f"from {self.tracking_uri}: {exc}"
            ) from exc

        champion_release = str(champion.tags.get("release.id", "")).strip()
        if not champion_release:
            raise ChampionSearchError(
                f"MLflow alias {model_name}@{self.champion_alias} has no release.id tag."
            )
        if champion_release != active_release:
            raise ChampionSearchError(
                "Serving release does not match the MLflow champion: "
                f"serving={active_release}, champion={champion_release}."
            )

        self.model_info = model_info
        self.champion_registry_version = str(champion.version)

    def embed(self, path: Path) -> tuple[float, ...]:
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            with path.open("rb") as handle:
                response = self.http.post(
                    f"{self.api_url}/embed",
                    files={"image": (path.name, handle, mime_type)},
                )
            response.raise_for_status()
            payload = response.json()
        except (OSError, httpx.HTTPError, ValueError) as exc:
            raise ChampionSearchError(f"Embedding failed for {path}: {exc}") from exc

        active_release = str(self.model_info["release_id"])
        if payload.get("model_release") != active_release:
            raise ChampionSearchError(
                f"Release changed while embedding {path}: "
                f"expected {active_release}, received {payload.get('model_release')}"
            )
        values = payload.get("embedding")
        expected_dim = int(self.model_info.get("embedding_dim", 0))
        if not isinstance(values, list) or len(values) != expected_dim:
            raise ChampionSearchError(
                f"Invalid embedding for {path}: expected {expected_dim} values."
            )
        embedding = tuple(float(value) for value in values)
        if not all(math.isfinite(value) for value in embedding):
            raise ChampionSearchError(f"Embedding contains NaN or Inf for {path}.")
        return embedding


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Embed one query and a new gallery with the active MLflow champion, "
            "then print only the top-3 cosine matches."
        )
    )
    parser.add_argument("--query", required=True, help="Path to one JPG/PNG query image.")
    parser.add_argument(
        "--gallery-dir", required=True, help="Directory containing JPG/PNG gallery images."
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("INFERENCE_API_URL", "http://localhost:8080"),
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    )
    parser.add_argument(
        "--champion-alias",
        default=os.getenv("MLFLOW_CHAMPION_ALIAS", "champion"),
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    query = Path(args.query).expanduser().resolve()
    gallery_dir = Path(args.gallery_dir).expanduser().resolve()
    if not query.is_file() or query.suffix.lower() not in IMAGE_SUFFIXES:
        raise ChampionSearchError(f"Query must be an existing JPG/PNG image: {query}")
    if not gallery_dir.is_dir():
        raise ChampionSearchError(f"Gallery directory does not exist: {gallery_dir}")

    candidates = image_paths(gallery_dir)
    query_identity = parse_identity(query)
    query_sha256 = sha256_file(query)
    gallery_paths = [path for path in candidates if sha256_file(path) != query_sha256]
    if not gallery_paths:
        raise ChampionSearchError("Gallery has no usable image after excluding the query image.")

    with ChampionEmbeddingClient(
        api_url=args.api_url,
        tracking_uri=args.tracking_uri,
        champion_alias=args.champion_alias,
        timeout=args.timeout,
    ) as client:
        query_embedding = client.embed(query)
        gallery = [
            GalleryEmbedding(
                path=path,
                embedding=client.embed(path),
                identity=parse_identity(path),
            )
            for path in gallery_paths
        ]
        result = {
            "champion": {
                "release_id": client.model_info["release_id"],
                "registered_model_version": client.champion_registry_version,
                "alias": args.champion_alias,
                "triton_model": client.model_info.get("model_name"),
                "triton_model_version": client.model_info.get("model_version"),
                "embedding_dim": client.model_info.get("embedding_dim"),
            },
            "query": {
                "image": str(query),
                "person_id": query_identity.person_id if query_identity else None,
                "camera_id": query_identity.camera_id if query_identity else None,
            },
            "gallery_images": len(gallery),
            "top_3": rank_gallery(query_embedding, query_identity, gallery),
        }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ChampionSearchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True)
class TraceSettings:
    database_path: Path
    inference_api_url: str
    mlflow_url: str
    qdrant_url: str
    qdrant_alias: str
    champion_alias: str
    s3_endpoint_url: str
    s3_bucket: str
    s3_access_key: str
    s3_secret_key: str
    s3_region: str
    match_threshold: float
    max_upload_bytes: int
    max_gallery_upload_bytes: int
    request_timeout_seconds: int
    champion_poll_seconds: int
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "TraceSettings":
        threshold = float(os.getenv("TRACE_MATCH_THRESHOLD", "0.60"))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("TRACE_MATCH_THRESHOLD must be between zero and one")
        origins = tuple(
            item.strip() for item in os.getenv("TRACE_CORS_ORIGINS", "http://localhost:3002").split(",") if item.strip()
        )
        return cls(
            database_path=Path(os.getenv("TRACE_DATABASE_PATH", "trace.db")),
            inference_api_url=os.getenv("TRACE_INFERENCE_API_URL", "http://localhost:8080").rstrip("/"),
            mlflow_url=os.getenv("TRACE_MLFLOW_URL", "http://localhost:5000").rstrip("/"),
            qdrant_url=os.getenv("TRACE_QDRANT_URL", "http://localhost:6333").rstrip("/"),
            qdrant_alias=os.getenv("TRACE_QDRANT_ALIAS", "reid_gallery_active"),
            champion_alias=os.getenv("TRACE_CHAMPION_ALIAS", "champion"),
            s3_endpoint_url=os.getenv("TRACE_S3_ENDPOINT_URL", "http://localhost:9000"),
            s3_bucket=os.getenv("TRACE_S3_BUCKET", "reid-trace-gallery"),
            s3_access_key=os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
            s3_secret_key=os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"),
            s3_region=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            match_threshold=threshold,
            max_upload_bytes=positive_int("TRACE_MAX_UPLOAD_BYTES", 10 * 1024 * 1024),
            max_gallery_upload_bytes=positive_int("TRACE_MAX_GALLERY_UPLOAD_BYTES", 512 * 1024 * 1024),
            request_timeout_seconds=positive_int("TRACE_REQUEST_TIMEOUT_SECONDS", 60),
            champion_poll_seconds=positive_int("TRACE_CHAMPION_POLL_SECONDS", 30),
            cors_origins=origins,
        )

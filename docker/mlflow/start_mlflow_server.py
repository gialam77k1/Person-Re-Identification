from __future__ import annotations

import os
from urllib.parse import quote_plus


def require_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def main() -> None:
    postgres_user = quote_plus(require_environment("POSTGRES_USER"))
    postgres_password = quote_plus(require_environment("POSTGRES_PASSWORD"))
    postgres_database = quote_plus(require_environment("POSTGRES_DB"))
    artifact_bucket = require_environment("MLFLOW_ARTIFACT_BUCKET")
    # MLflow 3 enables Host-header validation by default.  Docker services use
    # the Compose DNS name (``mlflow:5000``), which is intentionally not part
    # of MLflow's localhost/private-IP defaults.  Keep the allow-list explicit
    # so internal clients can reach the registry without disabling the
    # security middleware.
    allowed_hosts = os.environ.get(
        "MLFLOW_ALLOWED_HOSTS",
        "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,"
        "mlflow,mlflow:5000,reid-mlflow,reid-mlflow:5000",
    )
    # MLflow's FastAPI workers read the official environment variable when
    # constructing the security middleware.  Passing only --allowed-hosts is
    # not sufficient in every MLflow 3.x launcher/worker combination: the
    # parent process receives the CLI option, while a worker may fall back to
    # the default host list and reject a browser's ``localhost:5000`` header.
    os.environ["MLFLOW_SERVER_ALLOWED_HOSTS"] = allowed_hosts
    backend_store_uri = (
        f"postgresql+psycopg2://{postgres_user}:{postgres_password}"
        f"@postgres:5432/{postgres_database}"
    )
    os.execvp(
        "mlflow",
        [
            "mlflow",
            "server",
            "--host",
            "0.0.0.0",
            "--port",
            "5000",
            "--allowed-hosts",
            allowed_hosts,
            "--backend-store-uri",
            backend_store_uri,
            "--serve-artifacts",
            "--artifacts-destination",
            f"s3://{artifact_bucket}",
        ],
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.config import ReleaseContract, verify_serving_model_artifacts
from src.qdrant_release_index import (
    QdrantIndexError,
    QdrantReleaseIndex,
    environment_alias,
    load_reference_bundle,
)


class ReleaseError(RuntimeError):
    pass


PRODUCTION_RUNTIME_KEYS = (
    "RELEASE_RUNTIME_MANAGED",
    "RELEASE_ID",
    "API_IMAGE",
    "SERVING_ARTIFACTS_ROOT",
    "TRITON_MODEL_REPOSITORY",
    "TRITON_MODEL_NAME",
    "TRITON_MODEL_VERSION",
    "API_MODEL_MANIFEST_PATH",
    "API_TRITON_MODEL_REPOSITORY",
    "QDRANT_COLLECTION",
)


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseError(f"Cannot read JSON {path}: {exc}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_yaml_checksum(payload: bytes) -> str | None:
    """Hash the stable YAML representation used by release-policy generation."""
    try:
        document = yaml.safe_load(payload.decode("utf-8"))
        canonical = yaml.safe_dump(document, sort_keys=False).encode("utf-8")
    except (UnicodeDecodeError, yaml.YAMLError):
        return None
    return hashlib.sha256(canonical).hexdigest()


def historical_git_payload(git_commit: str, path: Path) -> bytes | None:
    """Read a tracked release contract file from its immutable source commit."""
    try:
        relative = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None
    result = subprocess.run(
        ["git", "show", f"{git_commit}:{relative}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout


def historical_git_checksum(git_commit: str, path: Path) -> str | None:
    payload = historical_git_payload(git_commit, path)
    return hashlib.sha256(payload).hexdigest() if payload is not None else None


def resolve_repository_path(value: str) -> Path:
    candidate = (ROOT / value).resolve()
    try:
        candidate.relative_to(ROOT)
    except ValueError as exc:
        raise ReleaseError(f"Artifact path escapes repository: {value}") from exc
    return candidate


def resolve_release_path(
    value: str | Path,
    repository_root: Path | None = None,
) -> Path:
    """Resolve one release path inside a checkout or immutable serving bundle."""
    root = (repository_root or ROOT).resolve()
    candidate = Path(value)
    candidate = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ReleaseError(f"Release path escapes repository root: {value}") from exc
    return candidate


def validate_candidate(
    validation_report_path: Path,
    manifest_path: Path,
    expected_release_id: str,
    *,
    verify_files: bool = True,
    repository_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    report = read_json(validation_report_path)
    manifest = read_json(manifest_path)
    errors: list[str] = []

    if report.get("status") != "PASS" or report.get("passed") is not True:
        errors.append("validation report is not PASS")
    if report.get("release_id") != expected_release_id:
        errors.append("validation report release_id does not match")
    failed_checks = report.get("failed_checks")
    if not isinstance(failed_checks, list) or failed_checks:
        errors.append("validation report contains failed or invalid checks")

    release = manifest.get("release", {})
    validation = manifest.get("validation", {})
    source = manifest.get("source", {})
    if release.get("release_id") != expected_release_id:
        errors.append("manifest release_id does not match")
    if release.get("status") != "validated" or validation.get("status") != "PASS":
        errors.append("manifest is not validated")
    if not re.fullmatch(r"[0-9a-f]{40}", str(source.get("git_commit", ""))):
        errors.append("manifest source Git commit is invalid")

    files = manifest.get("files")
    report_files = report.get("validated_artifacts")
    if not isinstance(files, list) or not files:
        errors.append("manifest has no artifact checksums")
        files = []
    if not isinstance(report_files, list):
        errors.append("validation report has no validated artifacts")
        report_files = []
    report_checksums = {
        item.get("role"): item.get("sha256")
        for item in report_files
        if isinstance(item, dict)
    }
    for item in files:
        if not isinstance(item, dict):
            errors.append("manifest contains an invalid artifact entry")
            continue
        role = str(item.get("role", "unknown"))
        expected_sha = str(item.get("sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            errors.append(f"artifact {role} has an invalid checksum")
            continue
        if report_checksums.get(role) != expected_sha:
            errors.append(f"artifact {role} differs between report and manifest")
        if verify_files:
            repository_value = str(item.get("repository_path", ""))
            path = resolve_release_path(repository_value, repository_root)
            if not path.is_file():
                current_sha = None
            else:
                current_sha = sha256_file(path)
            if current_sha != expected_sha:
                source_commit = str(source.get("git_commit", ""))
                historical_path = resolve_repository_path(repository_value)
                historical_payload = historical_git_payload(source_commit, historical_path)
                historical_sha = (
                    hashlib.sha256(historical_payload).hexdigest()
                    if historical_payload is not None
                    else None
                )
                accepted = historical_sha == expected_sha
                if role == "validation_policy":
                    current_yaml_sha = (
                        canonical_yaml_checksum(path.read_bytes())
                        if path.is_file()
                        else None
                    )
                    historical_yaml_sha = (
                        canonical_yaml_checksum(historical_payload)
                        if historical_payload is not None
                        else None
                    )
                    accepted = accepted or expected_sha in {
                        current_yaml_sha,
                        historical_yaml_sha,
                    }
                if not accepted:
                    if current_sha is None:
                        errors.append(f"artifact {role} is missing: {path}")
                    else:
                        errors.append(f"artifact {role} checksum mismatch")

    if errors:
        raise ReleaseError("; ".join(errors))
    return report, manifest


def release_version_slug(release_id: str) -> str:
    _, separator, version = release_id.partition(":")
    if not separator or not version:
        raise ReleaseError("release_id must use the name:version format")
    slug = re.sub(r"[^a-z0-9_.-]+", "-", version.lower()).strip("-.")
    if not slug:
        raise ReleaseError("release_id has no usable version")
    return slug


def build_image_reference(repository: str, git_commit: str, release_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{7,40}", git_commit.lower()):
        raise ReleaseError("image Git commit must contain 7 to 40 hexadecimal characters")
    return f"{repository}:{git_commit[:7].lower()}-model-{release_version_slug(release_id)}"


def validate_image_reference(image: str, git_commit: str, release_id: str) -> None:
    expected_suffix = f":{git_commit[:7].lower()}-model-{release_version_slug(release_id)}"
    if not image.lower().endswith(expected_suffix):
        raise ReleaseError(f"image must end with {expected_suffix}")


def deployment_identity(record: dict[str, Any]) -> str:
    """Return a stable identity for one immutable serving release."""
    fields = {
        key: record.get(key)
        for key in (
            "release_id",
            "image",
            "image_git_commit",
            "model_git_commit",
            "manifest",
            "qdrant_collection",
            "qdrant_manifest_sha256",
        )
    }
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def archive_deployment_record(
    directory: Path,
    record: dict[str, Any],
    repository_lock: Path,
) -> Path:
    """Persist a release once without ever replacing an existing history entry."""
    release_id = str(record.get("release_id") or "unknown-release")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", release_id).strip("-.") or "release"
    destination = directory / "history" / f"{slug}-{deployment_identity(record)[:16]}"
    if destination.exists():
        archived = read_json(destination / "record.json")
        if deployment_identity(archived) != deployment_identity(record):
            raise ReleaseError(f"Immutable deployment history collision: {destination}")
        if not (destination / "dvc.lock").is_file():
            raise ReleaseError(f"Immutable deployment history is incomplete: {destination}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        (temporary / "record.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copy2(repository_lock, temporary / "dvc.lock")
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def write_deployment_state(
    state_root: Path,
    environment: str,
    record: dict[str, Any],
    *,
    repository_lock: Path | None = None,
) -> None:
    directory = state_root / environment
    directory.mkdir(parents=True, exist_ok=True)
    current = directory / "current.json"
    previous = directory / "previous.json"
    current_lock = directory / "current.dvc.lock"
    previous_lock = directory / "previous.dvc.lock"
    repository_lock = repository_lock or ROOT / "dvc.lock"
    if not repository_lock.is_file():
        raise ReleaseError("The immutable candidate dvc.lock is missing.")

    current_record = read_json(current) if current.is_file() else None
    release_changed = (
        current_record is not None
        and current_record.get("release_id") != record.get("release_id")
    )
    if release_changed:
        if not current_lock.is_file():
            raise ReleaseError("The current deployment has no immutable dvc.lock.")
        shutil.copy2(current, previous)
        shutil.copy2(current_lock, previous_lock)
        archive_deployment_record(directory, current_record, current_lock)

    temporary = directory / "current.json.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(current)
    shutil.copy2(repository_lock, current_lock)
    archive_deployment_record(directory, record, repository_lock)
    (directory / "pending.json").unlink(missing_ok=True)


def write_pending_state(state_root: Path, environment: str, record: dict[str, Any]) -> None:
    directory = state_root / environment
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pending.json").write_text(
        json.dumps(record, indent=2) + "\n",
        encoding="utf-8",
    )


def production_runtime_environment(record: dict[str, Any]) -> dict[str, str]:
    """Build the Compose overlay that recreates the exact promoted release."""
    mapping = {
        "RELEASE_RUNTIME_MANAGED": "1",
        "RELEASE_ID": record.get("release_id"),
        "API_IMAGE": record.get("image"),
        "SERVING_ARTIFACTS_ROOT": record.get("serving_artifacts_root"),
        "TRITON_MODEL_REPOSITORY": record.get("persistent_triton_model_repository"),
        "TRITON_MODEL_NAME": record.get("triton_model_name"),
        "TRITON_MODEL_VERSION": record.get("triton_model_version"),
        "API_MODEL_MANIFEST_PATH": record.get("manifest"),
        "API_TRITON_MODEL_REPOSITORY": record.get("triton_model_repository"),
        "QDRANT_COLLECTION": record.get("qdrant_collection"),
    }
    invalid = [
        key
        for key in PRODUCTION_RUNTIME_KEYS
        if not isinstance(mapping.get(key), str) or not str(mapping[key]).strip()
    ]
    if invalid:
        raise ReleaseError(
            "Production state cannot recreate serving runtime; missing: "
            + ", ".join(invalid)
        )
    for key in ("SERVING_ARTIFACTS_ROOT", "TRITON_MODEL_REPOSITORY"):
        if not Path(str(mapping[key])).is_absolute():
            raise ReleaseError(f"Production runtime {key} must be an absolute path")
    return {key: str(mapping[key]) for key in PRODUCTION_RUNTIME_KEYS}


def write_production_runtime_environment(
    state_root: Path,
    record: dict[str, Any],
    *,
    output: Path | None = None,
) -> Path:
    environment = production_runtime_environment(record)
    destination = output or state_root / "production" / "runtime.env"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        "# Generated from production/current.json; do not edit manually.\n"
        + "".join(f"{key}={environment[key]}\n" for key in PRODUCTION_RUNTIME_KEYS),
        encoding="utf-8",
    )
    os.chmod(temporary, 0o600)
    temporary.replace(destination)
    return destination


def select_rollback_record(state_root: Path, environment: str) -> tuple[dict[str, Any], Path]:
    directory = state_root / environment
    if (directory / "pending.json").is_file():
        target = directory / "current.json"
        lock = directory / "current.dvc.lock"
        if target.is_file() and lock.is_file():
            return read_json(target), lock

    current_path = directory / "current.json"
    current = read_json(current_path) if current_path.is_file() else {}
    current_release = current.get("release_id")
    previous = directory / "previous.json"
    previous_lock = directory / "previous.dvc.lock"
    if previous.is_file() and previous_lock.is_file():
        record = read_json(previous)
        if record.get("release_id") != current_release:
            return record, previous_lock

    candidates: list[tuple[str, dict[str, Any], Path]] = []
    for record_path in (directory / "history").glob("*/record.json"):
        lock = record_path.with_name("dvc.lock")
        if not lock.is_file():
            continue
        record = read_json(record_path)
        if record.get("release_id") == current_release:
            continue
        candidates.append((str(record.get("deployed_at") or ""), record, lock))
    if candidates:
        _, record, lock = max(candidates, key=lambda item: item[0])
        return record, lock
    raise ReleaseError(
        f"No distinct rollback target recorded for {environment}; "
        f"current release is {current_release or 'unknown'}"
    )


def runtime_snapshot_record(
    environment: str,
    model_info: dict[str, Any],
    inspect_payload: dict[str, Any],
) -> dict[str, Any]:
    """Build a rollback record from the service that is currently running."""
    config = inspect_payload.get("Config")
    if not isinstance(config, dict):
        raise ReleaseError("Inference container inspection has no Config section")
    environment_items = config.get("Env")
    if not isinstance(environment_items, list):
        raise ReleaseError("Inference container inspection has no environment")
    runtime_environment = {
        key: value
        for item in environment_items
        if isinstance(item, str) and "=" in item
        for key, value in [item.split("=", 1)]
    }
    manifest_value = runtime_environment.get("MODEL_MANIFEST_PATH")
    triton_value = runtime_environment.get("API_TRITON_MODEL_REPOSITORY")
    if not manifest_value or not triton_value:
        raise ReleaseError("Running inference service does not expose its release paths")
    manifest_path = resolve_repository_path(manifest_value)
    triton_path = resolve_repository_path(triton_value)
    validation_path = manifest_path.with_name("validation_report.json")
    release_id = str(model_info.get("release_id") or "")
    if not release_id:
        raise ReleaseError("Running inference service did not report a release_id")
    _, manifest = validate_candidate(validation_path, manifest_path, release_id)
    image = str(config.get("Image") or "")
    if not image:
        raise ReleaseError("Running inference service did not report its image")
    image_git_commit = str(model_info.get("git_commit") or manifest["source"]["git_commit"])
    local_image = False
    try:
        validate_image_reference(image, image_git_commit, release_id)
    except ReleaseError:
        local_image = True
    publication_path = manifest_path.parent / "dvc_publication.json"
    stage = "package_triton"
    if publication_path.is_file():
        publication = read_json(publication_path)
        candidate = publication.get("dvc", {}).get("stage")
        if isinstance(candidate, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", candidate):
            stage = candidate
    return {
        "schema_version": 1,
        "environment": environment,
        "image": image,
        "image_git_commit": image_git_commit,
        "release_id": release_id,
        "model_git_commit": manifest["source"]["git_commit"],
        "manifest": str(manifest_path.relative_to(ROOT)),
        "validation_report": str(validation_path.relative_to(ROOT)),
        "triton_model_repository": str(triton_path.relative_to(ROOT)),
        "dvc_stage": stage,
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "rollback": False,
        "runtime_snapshot": True,
        "local_image": local_image,
        "triton_model_name": str(model_info.get("model_name") or "reid_embedding"),
        "triton_model_version": str(model_info.get("model_version") or ""),
        "qdrant_alias": str(model_info.get("qdrant_collection") or ""),
    }


def snapshot_running_deployment(
    state_root: Path,
    environment: str,
    api_url: str,
    *,
    container_name: str = "reid-inference-api",
) -> dict[str, Any]:
    current = state_root / environment / "current.json"
    if current.is_file():
        return read_json(current)
    model_info = api_json(api_url, "/model-info")
    result = subprocess.run(
        ["docker", "inspect", container_name],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ReleaseError(
            f"Cannot inspect running inference service: {result.stderr.strip() or 'unknown error'}"
        )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ReleaseError("Docker returned invalid inference container metadata") from exc
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise ReleaseError("Docker returned no inference container metadata")
    record = runtime_snapshot_record(environment, model_info, payload[0])
    write_deployment_state(state_root, environment, record)
    return record


def api_json(api_url: str, endpoint: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{api_url.rstrip('/')}{endpoint}", timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise ReleaseError(f"API request failed for {endpoint}: {exc}") from exc


def wait_for_release(
    api_url: str,
    release_id: str,
    attempts: int = 30,
    *,
    qdrant_collection: str | None = None,
) -> None:
    last_error = "API did not become ready"
    for attempt in range(attempts):
        try:
            ready = api_json(api_url, "/ready")
            model_info = api_json(api_url, "/model-info")
            collection_matches = (
                qdrant_collection is None
                or model_info.get("qdrant_collection") == qdrant_collection
            )
            if (
                ready.get("status") == "ready"
                and model_info.get("release_id") == release_id
                and collection_matches
            ):
                return
            last_error = (
                f"ready={ready.get('status')}, release_id={model_info.get('release_id')}, "
                f"qdrant_collection={model_info.get('qdrant_collection')}"
            )
        except ReleaseError as exc:
            last_error = str(exc)
        if attempt + 1 < attempts:
            time.sleep(2)
    raise ReleaseError(f"Deployment smoke test failed: {last_error}")


def registry_alias_release(tracking_uri: str, release_id: str, alias: str) -> str:
    try:
        import mlflow
        from mlflow import MlflowClient

        model_name = release_id.partition(":")[0]
        mlflow.set_tracking_uri(tracking_uri)
        version = MlflowClient().get_model_version_by_alias(model_name, alias)
    except Exception as exc:
        raise ReleaseError(f"Cannot resolve MLflow alias {alias}: {exc}") from exc
    resolved = str(version.tags.get("release.id") or "")
    if not resolved:
        raise ReleaseError(f"MLflow alias {model_name}@{alias} has no release.id tag")
    return resolved


def verify_release_alignment(
    state_root: Path,
    environment: str,
    api_url: str,
    qdrant_url: str,
    *,
    tracking_uri: str | None = None,
    registry_alias: str = "champion",
) -> dict[str, Any]:
    """Prove that state, API, Triton, Qdrant and optionally MLflow agree."""
    state = read_json(state_root / environment / "current.json")
    release_id = str(state.get("release_id") or "")
    collection = str(state.get("qdrant_collection") or "")
    alias = str(state.get("qdrant_alias") or environment_alias(environment))
    if not release_id or not collection:
        raise ReleaseError("Current deployment state has no release or Qdrant collection")

    ready = api_json(api_url, "/ready")
    model_info = api_json(api_url, "/model-info")
    failures: list[str] = []
    if ready.get("status") != "ready":
        failures.append(f"API readiness is {ready.get('status')}")
    if model_info.get("release_id") != release_id:
        failures.append(f"runtime release is {model_info.get('release_id')}")
    if model_info.get("qdrant_collection") != collection:
        failures.append(f"runtime Qdrant collection is {model_info.get('qdrant_collection')}")
    if str(model_info.get("model_name") or "") != str(state.get("triton_model_name") or ""):
        failures.append(f"Triton model is {model_info.get('model_name')}")
    if str(model_info.get("model_version") or "") != str(state.get("triton_model_version") or ""):
        failures.append(f"Triton version is {model_info.get('model_version')}")

    qdrant = QdrantReleaseIndex(qdrant_url)
    alias_target = qdrant.alias_target(alias)
    if alias_target != collection:
        failures.append(f"Qdrant alias {alias} targets {alias_target}")

    registry_release: str | None = None
    if tracking_uri:
        registry_release = registry_alias_release(tracking_uri, release_id, registry_alias)
        if registry_release != release_id:
            failures.append(
                f"MLflow alias {registry_alias} targets {registry_release}"
            )
    if failures:
        raise ReleaseError(
            f"Release alignment failed for {release_id}: " + "; ".join(failures)
        )
    return {
        "status": "SYNCHRONIZED",
        "environment": environment,
        "release_id": release_id,
        "runtime_release": str(model_info.get("release_id")),
        "triton_model": str(model_info.get("model_name")),
        "triton_version": str(model_info.get("model_version")),
        "qdrant_collection": collection,
        "qdrant_alias": alias,
        "registry_release": registry_release,
    }


def preflight_serving_release(
    manifest_path: Path,
    triton_repository: Path,
    expected_release_id: str,
    *,
    repository_root: Path | None = None,
) -> tuple[str, str]:
    try:
        triton_manifest = read_json(triton_repository / "triton_model_manifest.json")
        model_name = str(triton_manifest.get("model_name") or "")
        model_version = str(triton_manifest.get("model_version") or "")
        if not model_name or not re.fullmatch(r"[A-Za-z0-9_.-]+", model_version):
            raise ValueError("Triton model manifest has an invalid model name or version.")
        contract = ReleaseContract.load(manifest_path, repository_root=repository_root)
        if contract.release_id != expected_release_id:
            raise ValueError("Serving contract release_id does not match the deployment request.")
        verify_serving_model_artifacts(
            contract,
            triton_repository,
            model_name,
            model_version,
        )
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"Serving preflight failed: {exc}") from exc
    return model_name, model_version


def require_healthy_qdrant(container_name: str = "reid-qdrant") -> None:
    result = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            "{{.State.Status}}/{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}",
            container_name,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    status = result.stdout.strip()
    if result.returncode != 0 or status != "running/healthy":
        detail = result.stderr.strip() or status or "container not found"
        raise ReleaseError(f"Qdrant must be running and healthy before deployment: {detail}")


def materialize_serving_bundle(
    state_root: Path,
    release_root: Path,
    manifest_path: Path,
    triton_repository: Path,
) -> tuple[Path, Path]:
    """Copy a validated release outside the ephemeral Actions checkout.

    The API and Triton must not bind-mount files that actions/checkout can
    remove after the deployment job. The manifest digest makes the bundle
    immutable and allows staging and production to reuse the exact bytes.
    """
    artifacts_root = (ROOT / "artifacts").resolve()
    try:
        release_relative = release_root.resolve().relative_to(artifacts_root)
        triton_relative = triton_repository.resolve().relative_to(artifacts_root)
    except ValueError as exc:
        raise ReleaseError("Serving release must be located under repository artifacts/") from exc

    digest = sha256_file(manifest_path)
    serving_root = state_root.resolve() / "serving"
    bundle_root = serving_root / digest[:16]
    persistent_artifacts = bundle_root / "artifacts"
    persistent_release = persistent_artifacts / release_relative
    persistent_triton = persistent_artifacts / triton_relative
    marker = bundle_root / "bundle.json"

    if bundle_root.exists():
        metadata = read_json(marker) if marker.is_file() else {}
        if (
            metadata.get("manifest_sha256") != digest
            or not persistent_release.is_dir()
            or not persistent_triton.is_dir()
        ):
            raise ReleaseError(f"Existing serving bundle is incomplete: {bundle_root}")
        return persistent_artifacts, persistent_triton

    serving_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{digest[:12]}-", dir=serving_root))
    try:
        temporary_artifacts = temporary / "artifacts"
        destination = temporary_artifacts / release_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(release_root, destination)
        temporary_marker = temporary / "bundle.json"
        temporary_marker.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "manifest_sha256": digest,
                    "release_path": str(release_relative),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(bundle_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return persistent_artifacts, persistent_triton


def build_compose_environment(
    base: dict[str, str],
    *,
    release_id: str,
    image: str,
    manifest_relative: Path,
    triton_relative: Path,
    triton_repository: Path,
    serving_artifacts_root: Path,
    model_name: str,
    model_version: str,
    qdrant_collection: str,
    monitoring_storage_path: Path | None = None,
) -> dict[str, str]:
    environment = base.copy()
    environment.update(
        {
            "RELEASE_RUNTIME_MANAGED": "1",
            "RELEASE_ID": release_id,
            "API_IMAGE": image,
            # These paths are resolved inside the inference image, where the
            # repository artifacts directory is mounted at /app/artifacts.
            "API_MODEL_MANIFEST_PATH": str(manifest_relative),
            "API_TRITON_MODEL_REPOSITORY": str(triton_relative),
            "SERVING_ARTIFACTS_ROOT": str(serving_artifacts_root.resolve()),
            "TRITON_MODEL_NAME": model_name,
            "TRITON_MODEL_VERSION": model_version,
            "QDRANT_COLLECTION": qdrant_collection,
            # Docker Compose resolves a relative host path without ./ as a
            # named volume. Always pass the canonical host path for Triton.
            "TRITON_MODEL_REPOSITORY": str(triton_repository.resolve()),
        }
    )
    if monitoring_storage_path is not None:
        environment["MONITORING_STORAGE_PATH"] = str(monitoring_storage_path.resolve())
    return environment


def resolve_monitoring_storage_path(
    configured: str,
    *,
    node_exporter_container: str = "reid-node-exporter",
) -> Path:
    """Use the textfile collector mount as the canonical cross-checkout storage."""
    result = subprocess.run(
        ["docker", "inspect", node_exporter_container],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ReleaseError("Docker returned invalid node exporter metadata") from exc
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            mounts = payload[0].get("Mounts", [])
            for mount in mounts if isinstance(mounts, list) else []:
                if (
                    isinstance(mount, dict)
                    and mount.get("Destination") == "/textfile"
                    and isinstance(mount.get("Source"), str)
                ):
                    return Path(mount["Source"]).resolve().parent
    candidate = Path(configured)
    return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()


def deploy(args: argparse.Namespace, *, is_rollback: bool = False) -> dict[str, Any]:
    repository_root = Path(getattr(args, "source_repository_root", ROOT)).resolve()
    report_path = resolve_release_path(args.validation_report, repository_root)
    manifest_path = resolve_release_path(args.manifest, repository_root)
    _, manifest = validate_candidate(
        report_path,
        manifest_path,
        args.release_id,
        repository_root=repository_root,
    )
    if not getattr(args, "allow_local_image", False):
        validate_image_reference(args.image, args.image_git_commit, args.release_id)

    triton_repository = resolve_release_path(args.triton_model_repository, repository_root)
    if not triton_repository.is_dir():
        raise ReleaseError(f"Triton model repository is missing: {triton_repository}")
    model_name, model_version = preflight_serving_release(
        manifest_path,
        triton_repository,
        args.release_id,
        repository_root=repository_root,
    )
    require_healthy_qdrant(os.environ.get("QDRANT_CONTAINER_NAME", "reid-qdrant"))
    qdrant = QdrantReleaseIndex(args.qdrant_url, batch_size=args.qdrant_batch_size)
    bundle = load_reference_bundle(
        manifest_path,
        args.release_id,
        root=repository_root,
    )
    qdrant_collection = qdrant.ensure_collection(bundle)
    qdrant_alias = args.qdrant_alias or environment_alias(args.environment)
    previous_qdrant_collection = qdrant.alias_target(qdrant_alias)
    release_root = manifest_path.parents[1]
    try:
        manifest_relative = manifest_path.relative_to(repository_root)
        report_relative = report_path.relative_to(repository_root)
        triton_relative = triton_repository.relative_to(repository_root)
    except ValueError as exc:
        raise ReleaseError("Manifest and Triton repository must be inside the repository") from exc

    record = {
        "schema_version": 1,
        "environment": args.environment,
        "image": args.image,
        "image_git_commit": args.image_git_commit,
        "release_id": args.release_id,
        "model_git_commit": manifest["source"]["git_commit"],
        "manifest": str(manifest_relative),
        "validation_report": str(report_relative),
        "triton_model_repository": str(triton_relative),
        "dvc_stage": "package_triton",
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "rollback": is_rollback,
        "triton_model_name": model_name,
        "triton_model_version": model_version,
        "qdrant_alias": qdrant_alias,
        "qdrant_collection": qdrant_collection,
        "previous_qdrant_collection": previous_qdrant_collection,
        "qdrant_manifest_sha256": bundle.manifest_sha256,
        "qdrant_points_count": bundle.count,
        "qdrant_vector_size": bundle.dimension,
    }
    publication_path = release_root / "release" / "dvc_publication.json"
    if publication_path.is_file():
        publication = read_json(publication_path)
        stage = publication.get("dvc", {}).get("stage")
        if not isinstance(stage, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", stage):
            raise ReleaseError("DVC publication report has an invalid stage")
        record["dvc_stage"] = stage
    state_root = Path(args.state_root).resolve()
    if repository_root == ROOT.resolve():
        serving_artifacts_root, persistent_triton_repository = materialize_serving_bundle(
            state_root,
            release_root,
            manifest_path,
            triton_repository,
        )
    else:
        serving_artifacts_root = resolve_release_path("artifacts", repository_root)
        persistent_triton_repository = triton_repository
    record["serving_artifacts_root"] = str(serving_artifacts_root)
    record["persistent_triton_model_repository"] = str(persistent_triton_repository)
    write_pending_state(state_root, args.environment, record)

    compose_environment = build_compose_environment(
        dict(os.environ),
        release_id=args.release_id,
        image=args.image,
        manifest_relative=manifest_relative,
        triton_relative=triton_relative,
        triton_repository=persistent_triton_repository,
        serving_artifacts_root=serving_artifacts_root,
        model_name=model_name,
        model_version=model_version,
        # Bind the API to the immutable physical collection. The stable alias
        # is switched only after this exact model/index pair passes readiness.
        qdrant_collection=qdrant_collection,
        monitoring_storage_path=resolve_monitoring_storage_path(
            os.environ.get("MONITORING_STORAGE_PATH", "../person-reid-monitoring")
        ),
    )
    compose = [
        "docker",
        "compose",
        "--env-file",
        args.env_file,
        "--file",
        args.compose_file,
    ]
    try:
        if not args.skip_pull:
            subprocess.run(["docker", "pull", args.image], check=True, cwd=ROOT)
        subprocess.run(
            compose
            + [
                "up",
                "-d",
                "--no-build",
                "--no-deps",
                "--force-recreate",
                "triton-server",
                "inference-api",
            ],
            check=True,
            cwd=ROOT,
            env=compose_environment,
        )
        wait_for_release(
            args.api_url,
            args.release_id,
            attempts=90,
            qdrant_collection=qdrant_collection,
        )
        qdrant.switch_alias(qdrant_alias, qdrant_collection)
    except (ReleaseError, QdrantIndexError, subprocess.CalledProcessError):
        qdrant.restore_alias(qdrant_alias, previous_qdrant_collection)
        subprocess.run(compose + ["ps"], cwd=ROOT, env=compose_environment, check=False)
        subprocess.run(
            compose + ["logs", "--no-color", "--tail", "200", "triton-server", "inference-api"],
            cwd=ROOT,
            env=compose_environment,
            check=False,
        )
        raise

    if args.environment == "production":
        write_production_runtime_environment(state_root, record)
    deployment_lock = getattr(args, "deployment_lock", None)
    write_deployment_state(
        state_root,
        args.environment,
        record,
        repository_lock=Path(deployment_lock) if deployment_lock else None,
    )
    return record


def rollback(args: argparse.Namespace) -> dict[str, Any]:
    previous, previous_lock = select_rollback_record(Path(args.state_root), args.environment)
    stage = str(previous.get("dvc_stage", ""))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", stage):
        raise ReleaseError("Rollback state has an invalid DVC stage")
    serving_artifacts = previous.get("serving_artifacts_root")
    if isinstance(serving_artifacts, str) and Path(serving_artifacts).is_dir():
        artifacts_root = Path(serving_artifacts).resolve()
        if artifacts_root.name != "artifacts":
            raise ReleaseError(
                "Immutable serving bundle has an invalid artifacts root: "
                f"{artifacts_root}"
            )
        args.source_repository_root = str(artifacts_root.parent)
    else:
        # Legacy releases may predate persistent serving bundles. DVC remains a
        # compatibility fallback, but its historical lock must never leak into
        # the live checkout whether the pull succeeds or fails.
        checkout_lock = ROOT / "dvc.lock"
        backup = checkout_lock.read_bytes() if checkout_lock.is_file() else None
        try:
            shutil.copy2(previous_lock, checkout_lock)
            subprocess.run(
                [sys.executable, "-m", "dvc", "pull", "--with-deps", stage],
                check=True,
                cwd=ROOT,
            )
        finally:
            if backup is None:
                checkout_lock.unlink(missing_ok=True)
            else:
                checkout_lock.write_bytes(backup)
        args.source_repository_root = str(ROOT)
    args.image = previous["image"]
    args.image_git_commit = previous["image_git_commit"]
    args.release_id = previous["release_id"]
    args.manifest = previous["manifest"]
    args.validation_report = previous["validation_report"]
    args.triton_model_repository = previous["triton_model_repository"]
    args.deployment_lock = str(previous_lock)
    if previous.get("local_image") is True:
        args.skip_pull = True
        args.allow_local_image = True
    return deploy(args, is_rollback=True)


def add_shared_deploy_arguments(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument("--environment", choices=("staging", "production"), required=True)
    parser.add_argument("--image", required=required)
    parser.add_argument("--image-git-commit", required=required)
    parser.add_argument("--release-id", required=required)
    parser.add_argument("--validation-report", required=required)
    parser.add_argument("--manifest", required=required)
    parser.add_argument("--triton-model-repository", required=required)
    parser.add_argument("--compose-file", default="docker-compose.mlops.yml")
    parser.add_argument("--env-file", default=".env.mlops")
    parser.add_argument("--api-url", default="http://localhost:8080")
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_DEPLOY_URL", "http://localhost:6333"),
    )
    parser.add_argument(
        "--qdrant-alias",
        default=None,
        help="Stable serving alias. Defaults to an environment-specific alias.",
    )
    parser.add_argument(
        "--qdrant-batch-size",
        type=int,
        default=int(os.environ.get("QDRANT_INDEX_BATCH_SIZE", "128")),
    )
    parser.add_argument(
        "--state-root",
        default=os.environ.get("DEPLOYMENT_STATE_ROOT", "../person-reid-deployments"),
    )
    parser.add_argument("--skip-pull", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate, deploy, and roll back model releases.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="Verify a candidate without deploying it.")
    verify.add_argument("--release-id", required=True)
    verify.add_argument("--validation-report", required=True)
    verify.add_argument("--manifest", required=True)

    deploy_parser = subparsers.add_parser("deploy", help="Deploy a validated release.")
    add_shared_deploy_arguments(deploy_parser, required=True)

    snapshot_parser = subparsers.add_parser(
        "snapshot", help="Record the currently running release as a rollback baseline."
    )
    snapshot_parser.add_argument(
        "--environment", choices=("staging", "production"), required=True
    )
    snapshot_parser.add_argument("--api-url", default="http://localhost:8080")
    snapshot_parser.add_argument(
        "--state-root",
        default=os.environ.get("DEPLOYMENT_STATE_ROOT", "../person-reid-deployments"),
    )
    snapshot_parser.add_argument(
        "--container-name",
        default=os.environ.get("INFERENCE_CONTAINER_NAME", "reid-inference-api"),
    )

    rollback_parser = subparsers.add_parser("rollback", help="Restore the previous recorded release.")
    add_shared_deploy_arguments(rollback_parser, required=False)
    rollback_parser.add_argument("--output")

    alignment_parser = subparsers.add_parser(
        "verify-alignment",
        help="Verify runtime, Triton, Qdrant and MLflow release alignment.",
    )
    alignment_parser.add_argument(
        "--environment", choices=("staging", "production"), required=True
    )
    alignment_parser.add_argument("--api-url", default="http://localhost:8080")
    alignment_parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_DEPLOY_URL", "http://localhost:6333"),
    )
    alignment_parser.add_argument(
        "--state-root",
        default=os.environ.get("DEPLOYMENT_STATE_ROOT", "../person-reid-deployments"),
    )
    alignment_parser.add_argument("--tracking-uri")
    alignment_parser.add_argument("--registry-alias", default="champion")
    alignment_parser.add_argument("--output")

    runtime_parser = subparsers.add_parser(
        "runtime-env",
        help="Regenerate the Compose runtime overlay from deployment state.",
    )
    runtime_parser.add_argument(
        "--state-root",
        default=os.environ.get("DEPLOYMENT_STATE_ROOT", "../person-reid-deployments"),
    )
    runtime_parser.add_argument("--environment", choices=("production",), default="production")
    runtime_parser.add_argument("--output")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "verify":
            validate_candidate(
                Path(args.validation_report).resolve(),
                Path(args.manifest).resolve(),
                args.release_id,
            )
            print(f"Candidate validation: PASS ({args.release_id})")
            return 0
        if args.command == "snapshot":
            record = snapshot_running_deployment(
                Path(args.state_root).resolve(),
                args.environment,
                args.api_url,
                container_name=args.container_name,
            )
            print(json.dumps(record, indent=2))
            return 0
        if args.command == "runtime-env":
            state_root = Path(args.state_root).resolve()
            record = read_json(state_root / args.environment / "current.json")
            destination = write_production_runtime_environment(
                state_root,
                record,
                output=Path(args.output).resolve() if args.output else None,
            )
            print(destination)
            return 0
        if args.command == "verify-alignment":
            report = verify_release_alignment(
                Path(args.state_root).resolve(),
                args.environment,
                args.api_url,
                args.qdrant_url,
                tracking_uri=args.tracking_uri,
                registry_alias=args.registry_alias,
            )
            if args.output:
                output = Path(args.output).resolve()
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 0
        record = deploy(args) if args.command == "deploy" else rollback(args)
        if args.command == "rollback" and args.output:
            output = Path(args.output).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2))
        return 0
    except (ReleaseError, QdrantIndexError, subprocess.CalledProcessError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

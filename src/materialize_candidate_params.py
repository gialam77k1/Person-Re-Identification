from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import yaml


class CandidateParamsError(RuntimeError):
    pass


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CandidateParamsError(f"{path} must contain a YAML mapping.")
    return value


def params_from_lock(lock: dict[str, Any]) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    stages = lock.get("stages")
    if not isinstance(stages, dict):
        raise CandidateParamsError("Candidate dvc.lock is missing stages.")

    for stage in stages.values():
        if not isinstance(stage, dict):
            continue
        files = stage.get("params")
        if not isinstance(files, dict):
            continue
        values = files.get("params.yaml")
        if not isinstance(values, dict):
            continue
        nested = values.get("v2_pipeline")
        if isinstance(nested, dict):
            for key, value in nested.items():
                _record(resolved, str(key), value)
        for key, value in values.items():
            if isinstance(key, str) and key.startswith("v2_pipeline."):
                _record(resolved, key.removeprefix("v2_pipeline."), value)

    if not resolved:
        raise CandidateParamsError(
            "Candidate dvc.lock does not contain v2_pipeline parameter evidence."
        )
    return resolved


def _record(resolved: dict[str, Any], key: str, value: Any) -> None:
    if key in resolved and resolved[key] != value:
        raise CandidateParamsError(
            f"Candidate dvc.lock contains conflicting values for v2_pipeline.{key}."
        )
    resolved[key] = value


def expected_version(release_id: str) -> int:
    match = re.fullmatch(r".+:v([1-9][0-9]*)", release_id)
    if match is None:
        raise CandidateParamsError(
            f"Iterative candidate release ID must end in :vN: {release_id}"
        )
    return int(match.group(1))


def materialize_params(
    base: dict[str, Any],
    lock: dict[str, Any],
    release_id: str,
    release_slug: str,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lock_values = params_from_lock(lock)
    if snapshot is not None:
        candidate = snapshot.get("v2_pipeline")
        if not isinstance(candidate, dict):
            raise CandidateParamsError(
                "Candidate params snapshot is missing the v2_pipeline mapping."
            )
        candidate = dict(candidate)
        for key, value in lock_values.items():
            if key in candidate and candidate[key] != value:
                raise CandidateParamsError(
                    f"Candidate params snapshot disagrees with dvc.lock for "
                    f"v2_pipeline.{key}."
                )
    else:
        current = base.get("v2_pipeline")
        if not isinstance(current, dict):
            raise CandidateParamsError("Base params are missing v2_pipeline.")
        candidate = {**current, **lock_values}

    required = {
        "release_id": release_id,
        "release_slug": release_slug,
        "model_version": expected_version(release_id),
    }
    for key, expected in required.items():
        if candidate.get(key) != expected:
            raise CandidateParamsError(
                f"Candidate v2_pipeline.{key} does not match the requested release: "
                f"expected {expected!r}, got {candidate.get(key)!r}."
            )

    source_root = candidate.get("source_root")
    expected_root = f"artifacts/duke/{release_slug}"
    if source_root != expected_root:
        raise CandidateParamsError(
            f"Candidate source_root must be {expected_root!r}, got {source_root!r}."
        )

    result = dict(base)
    result["v2_pipeline"] = candidate
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Restore the exact version-neutral DVC params for a candidate release."
    )
    parser.add_argument("--base", required=True)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--snapshot")
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--release-slug", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base = read_yaml_mapping(Path(args.base))
    lock = read_yaml_mapping(Path(args.lock))
    snapshot = read_yaml_mapping(Path(args.snapshot)) if args.snapshot else None
    result = materialize_params(
        base, lock, args.release_id, args.release_slug, snapshot
    )
    output = Path(args.output)
    output.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")
    print(
        f"Restored immutable DVC params for {args.release_id} "
        f"({args.release_slug})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

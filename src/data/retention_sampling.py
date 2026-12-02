from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


PROTOCOL = "identity-retention-v1"


def _pid(sample: dict[str, Any]) -> int:
    return int(sample["pid"])


def _camid(sample: dict[str, Any]) -> int:
    return int(sample["camid"])


def _eligible_identities(
    query_samples: list[dict[str, Any]], gallery_samples: list[dict[str, Any]]
) -> list[int]:
    query_by_pid: dict[int, list[dict[str, Any]]] = {}
    gallery_by_pid: dict[int, list[dict[str, Any]]] = {}
    for sample in query_samples:
        query_by_pid.setdefault(_pid(sample), []).append(sample)
    for sample in gallery_samples:
        gallery_by_pid.setdefault(_pid(sample), []).append(sample)

    eligible: list[int] = []
    for pid in sorted(set(query_by_pid) & set(gallery_by_pid)):
        query_cameras = {_camid(sample) for sample in query_by_pid[pid]}
        gallery_cameras = {_camid(sample) for sample in gallery_by_pid[pid]}
        if any(query_camera != gallery_camera for query_camera in query_cameras for gallery_camera in gallery_cameras):
            eligible.append(pid)
    return eligible


def _stable_identity_order(identities: list[int], seed: int) -> list[int]:
    return sorted(
        identities,
        key=lambda pid: (hashlib.sha256(f"{PROTOCOL}\0{seed}\0{pid}".encode()).digest(), pid),
    )


def _relative_path(sample: dict[str, Any], dataset_root: Path) -> str:
    path = Path(str(sample["img_path"])).resolve()
    try:
        return path.relative_to(dataset_root).as_posix()
    except ValueError:
        return path.name


def _sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def select_identity_retention_subset(
    query_samples: list[dict[str, Any]],
    gallery_samples: list[dict[str, Any]],
    *,
    dataset_root: str | Path,
    identity_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not 0.0 < identity_ratio <= 1.0:
        raise ValueError("evaluation.retention_sample.identity_ratio must be in (0, 1].")

    eligible = _eligible_identities(query_samples, gallery_samples)
    if not eligible:
        raise ValueError("Retention sampling found no identity with a valid cross-camera match.")

    selected_count = max(1, math.ceil(len(eligible) * identity_ratio))
    selected = sorted(_stable_identity_order(eligible, seed)[:selected_count])
    selected_set = set(selected)
    sampled_query = [sample for sample in query_samples if _pid(sample) in selected_set]
    sampled_gallery = [sample for sample in gallery_samples if _pid(sample) in selected_set]
    root = Path(dataset_root).resolve()

    records = []
    for split, samples in (("query", sampled_query), ("gallery", sampled_gallery)):
        for sample in samples:
            records.append(
                {
                    "split": split,
                    "path": _relative_path(sample, root),
                    "pid": _pid(sample),
                    "camid": _camid(sample),
                }
            )
    records.sort(key=lambda item: (item["split"], item["path"], item["pid"], item["camid"]))

    metadata = {
        "enabled": True,
        "protocol": PROTOCOL,
        "identity_ratio": float(identity_ratio),
        "seed": int(seed),
        "eligible_identity_count": len(eligible),
        "selected_identity_count": len(selected),
        "selected_identity_sha256": _sha256_json(selected),
        "subset_sha256": _sha256_json({"protocol": PROTOCOL, "records": records}),
        "full_query_count": len(query_samples),
        "full_gallery_count": len(gallery_samples),
        "sampled_query_count": len(sampled_query),
        "sampled_gallery_count": len(sampled_gallery),
    }
    return sampled_query, sampled_gallery, metadata

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import PurePosixPath
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MARKET_DUKE_NAME = re.compile(r"^(?P<pid>-?\d+)_c(?P<camera>\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class UploadedAsset:
    filename: str
    content_type: str
    content: bytes


@dataclass(frozen=True)
class LabeledAsset:
    asset: UploadedAsset
    person_id: str
    source_camera: int
    content_sha256: str


def _safe_path(value: str) -> str:
    normalized = value.replace("\\", "/").lstrip("/")
    path = PurePosixPath(normalized)
    if not normalized or ".." in path.parts:
        raise ValueError(f"Unsafe uploaded path: {value!r}")
    return path.as_posix()


def _manifest_labels(assets: list[UploadedAsset]) -> tuple[str, dict[str, tuple[str, int]]]:
    manifest_asset = next(
        (item for item in assets if PurePosixPath(item.filename).name == "manifest.json"),
        None,
    )
    if manifest_asset is None:
        return "gallery-demo", {}
    try:
        manifest = json.loads(manifest_asset.content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid manifest.json: {exc}") from exc
    dataset = str(manifest.get("dataset") or manifest.get("source_dataset") or "gallery-demo")
    labels: dict[str, tuple[str, int]] = {}
    for index, sample in enumerate(manifest.get("samples", [])):
        if not isinstance(sample, dict):
            raise ValueError(f"manifest sample {index} must be an object")
        relative = _safe_path(str(sample.get("image", "")))
        try:
            labels[relative] = (str(sample["person_id"]), int(sample["camera_id"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid identity metadata in manifest sample {index}") from exc
    return dataset, labels


def label_assets(assets: list[UploadedAsset]) -> tuple[str, list[LabeledAsset]]:
    dataset, manifest_labels = _manifest_labels(assets)
    result: list[LabeledAsset] = []
    seen_hashes: set[str] = set()
    for asset in assets:
        safe_name = _safe_path(asset.filename)
        suffix = PurePosixPath(safe_name).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            continue
        is_image = asset.content.startswith(b"\xff\xd8\xff") or asset.content.startswith(b"\x89PNG\r\n\x1a\n")
        if not is_image:
            continue
        digest = hashlib.sha256(asset.content).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        label = next(
            (value for path, value in manifest_labels.items() if safe_name == path or safe_name.endswith(f"/{path}")),
            None,
        )
        if label is None:
            stem = PurePosixPath(safe_name).stem
            match = MARKET_DUKE_NAME.match(stem)
            if match:
                label = (match.group("pid"), int(match.group("camera")))
            else:
                parts = stem.split("_")
                if len(parts) >= 3 and parts[0].lstrip("-").isdigit() and parts[2].isdigit():
                    label = (parts[0], int(parts[2]))
        person_id = str(label[0]).strip() if label is not None else ""
        is_negative_numeric_id = person_id.lstrip("-").isdigit() and int(person_id) < 0
        if label is not None and person_id and not is_negative_numeric_id and int(label[1]) >= 1:
            result.append(
                LabeledAsset(
                    asset=asset,
                    person_id=person_id,
                    source_camera=int(label[1]),
                    content_sha256=digest,
                )
            )
    if not result:
        raise ValueError("No valid labeled JPG/PNG images were found")
    return dataset, result


def prepare_simulated_gallery(
    assets: list[UploadedAsset],
    *,
    week_start: date,
    identity_limit: int,
    min_images: int,
    max_images: int,
    seed: int,
) -> tuple[str, list[dict[str, Any]]]:
    if identity_limit < 1 or min_images < 2 or max_images < min_images:
        raise ValueError("Invalid gallery sampling limits")
    dataset, labeled = label_assets(assets)
    camera_frequency = Counter(item.source_camera for item in labeled)
    selected_source_cameras = {camera for camera, _ in camera_frequency.most_common(6)}
    filtered = [item for item in labeled if item.source_camera in selected_source_cameras]
    camera_map = {source: index for index, source in enumerate(sorted(selected_source_cameras), start=1)}
    grouped: dict[str, list[LabeledAsset]] = defaultdict(list)
    for item in filtered:
        grouped[item.person_id].append(item)
    eligible = [
        person_id
        for person_id, items in grouped.items()
        if len(items) >= min_images and len({item.source_camera for item in items}) >= 2
    ]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    selected_identities = eligible[:identity_limit]
    if not selected_identities:
        raise ValueError("Gallery needs at least one identity with enough images from two cameras")

    tz = timezone(timedelta(hours=7))
    rows: list[dict[str, Any]] = []
    for identity_index, person_id in enumerate(selected_identities):
        identity_seed = int.from_bytes(hashlib.sha256(person_id.encode()).digest()[:8], "big")
        identity_rng = random.Random(seed * 1009 + identity_seed + identity_index)
        by_camera: dict[int, list[LabeledAsset]] = defaultdict(list)
        for item in grouped[person_id]:
            by_camera[item.source_camera].append(item)
        camera_order = list(by_camera)
        identity_rng.shuffle(camera_order)
        desired = min(len(grouped[person_id]), identity_rng.randint(min_images, max_images))
        chosen = [by_camera[camera_order[0]][0], by_camera[camera_order[1]][0]]
        remaining = [item for item in grouped[person_id] if item not in chosen]
        identity_rng.shuffle(remaining)
        chosen.extend(remaining[: max(0, desired - len(chosen))])
        start_day = identity_rng.randint(0, 6)
        start_minute = identity_rng.randint(6 * 60, 19 * 60)
        current = datetime.combine(week_start + timedelta(days=start_day), time.min, tzinfo=tz) + timedelta(
            minutes=start_minute
        )
        current_camera: int | None = None
        # Keep images from the same camera close together, then traverse cameras
        # in numeric order to avoid impossible random jumps in the demo timeline.
        chosen.sort(key=lambda item: (camera_map[item.source_camera], item.asset.filename))
        for item in chosen:
            camera = camera_map[item.source_camera]
            if current_camera is None:
                delta = timedelta(0)
            elif camera == current_camera:
                delta = timedelta(seconds=identity_rng.randint(15, 75))
            else:
                hops = abs(camera - current_camera)
                delta = timedelta(minutes=identity_rng.randint(5, 15) * max(1, hops))
            current += delta
            week_end = datetime.combine(week_start + timedelta(days=7), time.min, tzinfo=tz)
            if current >= week_end:
                current = week_end - timedelta(seconds=identity_rng.randint(1, 300))
            rows.append(
                {
                    "identity_id": f"{dataset}:{person_id}",
                    "display_name": (
                        f"Demo Person {int(person_id):04d}" if person_id.isdigit() else f"Demo Person {person_id}"
                    ),
                    "camera_id": camera,
                    "captured_at": current.isoformat(),
                    "source_name": item.asset.filename,
                    "content_type": item.asset.content_type or "image/jpeg",
                    "content": item.asset.content,
                    "content_sha256": item.content_sha256,
                }
            )
            current_camera = camera

    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda value: (value["identity_id"], value["captured_at"])):
        digest.update(
            (f"{row['identity_id']}\0{row['camera_id']}\0{row['captured_at']}\0{row['content_sha256']}\n").encode()
        )
    return digest.hexdigest(), rows

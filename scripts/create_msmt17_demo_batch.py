from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_CAMERAS = (1, 5, 7, 11, 13, 14)


def parse_sample(path: Path) -> tuple[int, int]:
    parts = path.stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected MSMT17 filename: {path.name}")
    return int(parts[0]), int(parts[2])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_samples(
    source_root: Path,
    *,
    count: int,
    cameras: tuple[int, ...],
    seed: int,
) -> list[dict[str, Any]]:
    if count < len(cameras):
        raise ValueError("count must be at least the number of selected cameras")
    train_root = source_root / "train"
    if not train_root.is_dir():
        raise FileNotFoundError(f"MSMT17 train split not found: {train_root}")
    by_camera: dict[int, list[tuple[Path, int]]] = {camera: [] for camera in cameras}
    for path in sorted(train_root.rglob("*.jpg")):
        person_id, camera_id = parse_sample(path)
        if camera_id in by_camera:
            by_camera[camera_id].append((path, person_id))

    base, remainder = divmod(count, len(cameras))
    quotas = {
        camera: base + (1 if index < remainder else 0)
        for index, camera in enumerate(cameras)
    }
    selected: list[dict[str, Any]] = []
    content_hashes: set[str] = set()
    for camera in cameras:
        candidates = list(by_camera[camera])
        random.Random(seed + camera).shuffle(candidates)
        camera_samples = []
        for path, person_id in candidates:
            content_sha256 = sha256(path)
            if content_sha256 in content_hashes:
                continue
            content_hashes.add(content_sha256)
            camera_samples.append(
                {
                    "source": path,
                    "person_id": person_id,
                    "camera_id": camera,
                    "sha256": content_sha256,
                }
            )
            if len(camera_samples) == quotas[camera]:
                break
        if len(camera_samples) != quotas[camera]:
            raise ValueError(
                f"Camera {camera} only provides {len(camera_samples)} unique images; "
                f"{quotas[camera]} are required."
            )
        selected.extend(camera_samples)
    return selected


def select_identity_balanced_samples(
    source_root: Path,
    *,
    count: int,
    identity_count: int,
    cameras: tuple[int, ...],
    seed: int,
) -> list[dict[str, Any]]:
    if identity_count < 2:
        raise ValueError("identity_count must be at least 2")
    if count < identity_count * 2:
        raise ValueError("count must allow at least two images per identity")
    train_root = source_root / "train"
    if not train_root.is_dir():
        raise FileNotFoundError(f"MSMT17 train split not found: {train_root}")

    by_identity: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(train_root.rglob("*.jpg")):
        person_id, camera_id = parse_sample(path)
        if camera_id in cameras:
            by_identity[person_id][camera_id].append(path)

    minimum_per_identity, extra_identities = divmod(count, identity_count)
    maximum_per_identity = minimum_per_identity + int(extra_identities > 0)
    eligible = [
        person_id
        for person_id, camera_groups in by_identity.items()
        if len(camera_groups) >= 2
        and sum(len(paths) for paths in camera_groups.values()) >= maximum_per_identity
    ]
    if len(eligible) < identity_count:
        raise ValueError(
            f"Only {len(eligible)} cross-camera identities provide at least "
            f"{maximum_per_identity} images; {identity_count} are required."
        )

    camera_base, camera_remainder = divmod(count, len(cameras))
    camera_targets = {
        camera: camera_base + (1 if index < camera_remainder else 0)
        for index, camera in enumerate(cameras)
    }
    best_plan: list[tuple[Path, int, int]] | None = None
    best_score: tuple[int, int] | None = None

    # Try several deterministic identity orders and retain the most even camera
    # allocation. This keeps every identity useful for triplet learning while
    # avoiding a batch dominated by one camera.
    for attempt in range(128):
        rng = random.Random(seed + attempt * 1009)
        candidates = list(eligible)
        rng.shuffle(candidates)
        selected_identities = candidates[:identity_count]
        camera_counts: Counter[int] = Counter()
        plan: list[tuple[Path, int, int]] = []

        for identity_index, person_id in enumerate(selected_identities):
            required = minimum_per_identity + (1 if identity_index < extra_identities else 0)
            available = {
                camera: list(paths)
                for camera, paths in by_identity[person_id].items()
            }
            for camera, paths in available.items():
                random.Random(seed + attempt * 7919 + person_id * 31 + camera).shuffle(paths)

            chosen: list[tuple[Path, int]] = []
            # Force the first two samples to come from different cameras.
            first_cameras = sorted(
                available,
                key=lambda camera: (
                    camera_targets[camera] - camera_counts[camera],
                    len(available[camera]),
                    -camera,
                ),
                reverse=True,
            )[:2]
            for camera in first_cameras:
                chosen.append((available[camera].pop(), camera))
                camera_counts[camera] += 1

            while len(chosen) < required:
                usable = [camera for camera, paths in available.items() if paths]
                camera = max(
                    usable,
                    key=lambda value: (
                        camera_targets[value] - camera_counts[value],
                        len(available[value]),
                        -value,
                    ),
                )
                chosen.append((available[camera].pop(), camera))
                camera_counts[camera] += 1

            plan.extend((path, person_id, camera) for path, camera in chosen)

        deviations = [abs(camera_counts[camera] - camera_targets[camera]) for camera in cameras]
        score = (sum(deviations), max(deviations))
        if best_score is None or score < best_score:
            best_score = score
            best_plan = plan
        if score == (0, 0):
            break

    if best_plan is None:
        raise RuntimeError("Unable to construct an identity-balanced sample plan")

    selected = []
    content_hashes: set[str] = set()
    for path, person_id, camera_id in best_plan:
        content_sha256 = sha256(path)
        if content_sha256 in content_hashes:
            raise ValueError(f"Duplicate MSMT17 image content selected: {path}")
        content_hashes.add(content_sha256)
        selected.append(
            {
                "source": path,
                "person_id": person_id,
                "camera_id": camera_id,
                "sha256": content_sha256,
            }
        )
    return selected


def create_batch(
    source_root: Path,
    output_root: Path,
    *,
    count: int = 2000,
    cameras: tuple[int, ...] = DEFAULT_CAMERAS,
    seed: int = 20261110,
    dataset_label: str = "msmt17-demo",
    identity_count: int | None = None,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing batch: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    if identity_count is None:
        selected = select_samples(source_root, count=count, cameras=cameras, seed=seed)
        selection_method = "deterministic camera-stratified sampling without replacement"
    else:
        selected = select_identity_balanced_samples(
            source_root,
            count=count,
            identity_count=identity_count,
            cameras=cameras,
            seed=seed,
        )
        selection_method = "deterministic identity-balanced cross-camera sampling"
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_root.name}-", dir=output_root.parent))
    try:
        samples = []
        per_camera: Counter[int] = Counter()
        per_identity: Counter[int] = Counter()
        identity_cameras: dict[int, set[int]] = defaultdict(set)
        identities: set[int] = set()
        for item in selected:
            camera = int(item["camera_id"])
            source = Path(item["source"])
            relative = Path("images") / f"c{camera:02d}" / source.name
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, destination)
                link_mode = "hardlink"
            except OSError:
                shutil.copy2(source, destination)
                link_mode = "copy"
            samples.append(
                {
                    "image": relative.as_posix(),
                    "person_id": int(item["person_id"]),
                    "camera_id": camera,
                    "sha256": item["sha256"],
                    "source_image": source.relative_to(source_root).as_posix(),
                }
            )
            per_camera[camera] += 1
            person_id = int(item["person_id"])
            identities.add(person_id)
            per_identity[person_id] += 1
            identity_cameras[person_id].add(camera)

        manifest = {
            "schema_version": 1,
            "batch_id": output_root.name,
            "dataset": dataset_label,
            "source_dataset": "MSMT17_V1",
            "purpose": "six-camera Data Inbox batch with automatic identity-disjoint evaluation split",
            "seed": seed,
            "selected_cameras": list(cameras),
            "selection_policy": {
                "method": selection_method,
                "camera_choice": "best six-camera subset from the exhaustive MSMT17 coverage analysis",
                "requested_identities": identity_count,
                "minimum_cameras_per_identity": 2 if identity_count is not None else None,
                "content_deduplication": "SHA256",
            },
            "summary": {
                "images": len(samples),
                "identities": len(identities),
                "cameras": len(per_camera),
                "images_per_camera": {str(key): per_camera[key] for key in sorted(per_camera)},
                "images_per_identity_min": min(per_identity.values()),
                "images_per_identity_max": max(per_identity.values()),
                "cross_camera_identities": sum(
                    len(camera_ids) >= 2 for camera_ids in identity_cameras.values()
                ),
                "link_mode": link_mode,
            },
            "samples": samples,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output_root)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic 2,000-image, six-camera MSMT17 Data Inbox batch."
    )
    parser.add_argument("--source", default="datasets/MSMT17_V1")
    parser.add_argument("--output", default="datasets/inbox/msmt17-demo-v3-2000-6cam")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--cameras", default=",".join(map(str, DEFAULT_CAMERAS)))
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--dataset-label", default="msmt17-demo")
    parser.add_argument(
        "--identity-count",
        type=int,
        help="Select this many cross-camera identities and distribute count evenly between them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = create_batch(
        Path(args.source),
        Path(args.output),
        count=args.count,
        cameras=tuple(int(value) for value in args.cameras.split(",")),
        seed=args.seed,
        dataset_label=args.dataset_label,
        identity_count=args.identity_count,
    )
    print(json.dumps({"output": args.output, **manifest["summary"]}, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from scripts.create_msmt17_demo_batch import create_batch


class CreateMSMT17DemoBatchTest(unittest.TestCase):
    def test_creates_balanced_reproducible_six_camera_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "MSMT17_V1"
            for camera in range(1, 7):
                for index in range(3):
                    path = source / "train" / f"{index:04d}" / f"{index:04d}_{index:03d}_{camera:02d}_sample.jpg"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"\xff\xd8\xff" + bytes([camera, index]))
            output = root / "inbox" / "demo"
            manifest = create_batch(
                source,
                output,
                count=12,
                cameras=(1, 2, 3, 4, 5, 6),
                seed=7,
            )

            self.assertEqual(manifest["summary"]["images"], 12)
            self.assertEqual(manifest["summary"]["cameras"], 6)
            self.assertEqual(set(manifest["summary"]["images_per_camera"].values()), {2})
            self.assertEqual(manifest["source_dataset"], "MSMT17_V1")
            self.assertEqual(manifest["dataset"], "msmt17-demo")
            self.assertTrue((output / "manifest.json").is_file())
            self.assertTrue(all((output / item["image"]).is_file() for item in manifest["samples"]))

    def test_creates_identity_balanced_cross_camera_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "MSMT17_V1"
            for person_id in range(6):
                for camera in range(1, 7):
                    path = (
                        source
                        / "train"
                        / f"{person_id:04d}"
                        / f"{person_id:04d}_000_{camera:02d}_sample.jpg"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"\xff\xd8\xff" + bytes([person_id, camera]))

            output = root / "inbox" / "balanced"
            manifest = create_batch(
                source,
                output,
                count=24,
                identity_count=4,
                cameras=(1, 2, 3, 4, 5, 6),
                seed=11,
            )
            identity_counts = Counter(item["person_id"] for item in manifest["samples"])
            identity_cameras: dict[int, set[int]] = defaultdict(set)
            for item in manifest["samples"]:
                identity_cameras[item["person_id"]].add(item["camera_id"])

            self.assertEqual(len(identity_counts), 4)
            self.assertEqual(set(identity_counts.values()), {6})
            self.assertTrue(all(len(cameras) >= 2 for cameras in identity_cameras.values()))
            self.assertEqual(set(manifest["summary"]["images_per_camera"].values()), {4})
            self.assertEqual(manifest["summary"]["cross_camera_identities"], 4)
            self.assertEqual(
                json.loads((output / "manifest.json").read_text(encoding="utf-8")),
                manifest,
            )


if __name__ == "__main__":
    unittest.main()

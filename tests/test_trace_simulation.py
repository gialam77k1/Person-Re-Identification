from __future__ import annotations

import json
import unittest
from datetime import date, datetime, timedelta, timezone

from src.trace_api.simulation import UploadedAsset, prepare_simulated_gallery


def jpeg(name: str, marker: int) -> UploadedAsset:
    return UploadedAsset(name, "image/jpeg", b"\xff\xd8\xff" + bytes([marker]) * 8)


class TraceSimulationTests(unittest.TestCase):
    def test_manifest_supports_string_identities_and_builds_stable_week(self) -> None:
        samples = []
        assets: list[UploadedAsset] = []
        marker = 1
        for identity in ("alice", "bob"):
            for camera in (10, 20, 30):
                for image_index in range(2):
                    name = f"images/{identity}_cam{camera}_{image_index}.jpg"
                    samples.append({"image": name, "person_id": identity, "camera_id": camera})
                    assets.append(jpeg(f"demo/{name}", marker))
                    marker += 1
        assets.append(
            UploadedAsset(
                "demo/manifest.json",
                "application/json",
                json.dumps({"dataset": "week-demo", "samples": samples}).encode(),
            )
        )

        first_revision, first = prepare_simulated_gallery(
            assets,
            week_start=date(2026, 12, 1),
            identity_limit=2,
            min_images=4,
            max_images=6,
            seed=7,
        )
        second_revision, second = prepare_simulated_gallery(
            assets,
            week_start=date(2026, 12, 1),
            identity_limit=2,
            min_images=4,
            max_images=6,
            seed=7,
        )

        self.assertEqual(first_revision, second_revision)
        self.assertEqual(
            [{key: value for key, value in row.items() if key != "content"} for row in first],
            [{key: value for key, value in row.items() if key != "content"} for row in second],
        )
        self.assertEqual({row["camera_id"] for row in first}, {1, 2, 3})
        self.assertEqual({row["identity_id"] for row in first}, {"week-demo:alice", "week-demo:bob"})
        week_start = datetime(2026, 12, 1, tzinfo=timezone(timedelta(hours=7)))
        week_end = week_start + timedelta(days=7)
        self.assertTrue(all(week_start <= datetime.fromisoformat(row["captured_at"]) < week_end for row in first))

    def test_filename_fallback_requires_two_cameras(self) -> None:
        assets = [jpeg(f"0001_c1_{index}.jpg", index + 1) for index in range(4)]
        with self.assertRaisesRegex(ValueError, "two cameras"):
            prepare_simulated_gallery(
                assets,
                week_start=date(2026, 12, 1),
                identity_limit=1,
                min_images=4,
                max_images=8,
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()

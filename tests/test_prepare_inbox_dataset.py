from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from src.prepare_inbox_dataset import (
    DEFAULT_EVALUATION_IDENTITY_RATIO,
    DEFAULT_MAX_EVALUATION_IDENTITIES,
    DEFAULT_MIN_EVALUATION_IDENTITIES,
    DEFAULT_MIN_TRAIN_IDENTITIES,
    build_view,
    load_samples,
    split_identity_disjoint,
    validate_samples,
)


class PrepareInboxDatasetTest(unittest.TestCase):
    def test_default_split_policy_uses_thirty_percent_of_identities(self) -> None:
        self.assertEqual(DEFAULT_EVALUATION_IDENTITY_RATIO, 0.30)
        self.assertEqual(DEFAULT_MIN_EVALUATION_IDENTITIES, 30)
        self.assertEqual(DEFAULT_MAX_EVALUATION_IDENTITIES, 100)
        self.assertEqual(DEFAULT_MIN_TRAIN_IDENTITIES, 50)

    def test_manifest_images_become_canonical_train_view_with_fixed_test(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            base = root / "duke"
            (source / "images").mkdir(parents=True)
            samples = []
            for pid in (42, 43):
                for camera in (3, 11):
                    name = f"person-{pid}-camera-{camera}.jpg"
                    (source / "images" / name).write_bytes(
                        b"\xff\xd8\xff" + bytes([pid, camera])
                    )
                    samples.append(
                        {"image": f"images/{name}", "person_id": pid, "camera_id": camera}
                    )
            (source / "manifest.json").write_text(
                json.dumps({"samples": samples}),
                encoding="utf-8",
            )
            (base / "query").mkdir(parents=True)
            (base / "bounding_box_test").mkdir()
            base_config = root / "base.yaml"
            base_config.write_text(
                yaml.safe_dump(
                    {
                        "data": {
                            "location": {"root": "old"},
                            "expected_train_images": 0,
                            "expected_train_identities": 0,
                        },
                        "evaluation": {"dataset_pointer": "old.dvc"},
                    }
                ),
                encoding="utf-8",
            )
            view = root / "view"
            config = root / "runtime.yaml"
            pointer = root / "inbox.dvc"

            revision = validate_samples(
                source,
                load_samples(source),
                evaluation_identity_ratio=0.5,
                min_evaluation_identities=1,
                max_evaluation_identities=1,
                min_train_identities=1,
                split_seed=7,
            )[1]
            result = build_view(
                argparse.Namespace(
                    source=str(source),
                    base_dataset=str(base),
                    base_config=str(base_config),
                    output_root=str(view),
                    output_config=str(config),
                    output_pointer=str(pointer),
                    revision=revision,
                    evaluation_identity_ratio=0.5,
                    min_evaluation_identities=1,
                    max_evaluation_identities=1,
                    min_train_identities=1,
                    split_seed=7,
                )
            )

            self.assertEqual(result["train_images"], 2)
            self.assertEqual(result["query_images"], 1)
            self.assertEqual(result["gallery_images"], 1)
            self.assertFalse(result["identity_overlap"])
            self.assertEqual(len(list((view / "bounding_box_train").glob("*.jpg"))), 2)
            self.assertEqual(len(list((view / "query").glob("*.jpg"))), 1)
            self.assertEqual(len(list((view / "bounding_box_test").glob("*.jpg"))), 1)
            runtime = yaml.safe_load(config.read_text(encoding="utf-8"))
            self.assertEqual(runtime["data"]["expected_train_images"], 2)
            self.assertEqual(
                yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"][0]["md5"],
                revision,
            )

    def test_split_requires_cross_camera_identity_and_never_leaks_identity(self) -> None:
        samples = [
            (Path(f"/{pid}-{camera}.jpg"), pid, camera)
            for pid in range(10)
            for camera in (1, 11)
        ]
        result = split_identity_disjoint(
            samples,
            evaluation_identity_ratio=0.3,
            min_evaluation_identities=3,
            max_evaluation_identities=3,
            min_train_identities=5,
            seed=3,
        )
        train_ids = {item[1] for item in result["train"]}
        evaluation_ids = {item[1] for item in [*result["query"], *result["gallery"]]}
        self.assertFalse(train_ids & evaluation_ids)
        self.assertEqual(len(result["query"]), 3)
        self.assertEqual(len(result["gallery"]), 3)
        for query in result["query"]:
            self.assertTrue(
                any(item[1] == query[1] and item[2] != query[2] for item in result["gallery"])
            )

    def test_split_uses_thirty_percent_and_keeps_all_evaluation_images_out_of_train(self) -> None:
        samples = [
            (Path(f"/{pid}-{camera}-{index}.jpg"), pid, camera)
            for pid in range(100)
            for camera in (1, 2)
            for index in range(2)
        ]

        result = split_identity_disjoint(samples, seed=11)

        train_ids = {sample[1] for sample in result["train"]}
        query_ids = {sample[1] for sample in result["query"]}
        gallery_ids = {sample[1] for sample in result["gallery"]}
        self.assertEqual(len(query_ids), 30)
        self.assertEqual(len(train_ids), 70)
        self.assertEqual(query_ids, gallery_ids)
        self.assertFalse(train_ids & query_ids)
        self.assertEqual(len(result["query"]), 30)
        self.assertEqual(len(result["gallery"]), 90)

    def test_split_rejects_batch_without_enough_cross_camera_identities(self) -> None:
        samples = [
            (Path(f"/{pid}-{camera}.jpg"), pid, camera)
            for pid in range(100)
            for camera in ((1, 2) if pid < 20 else (1,))
        ]

        with self.assertRaisesRegex(ValueError, "need 30, found 20"):
            split_identity_disjoint(samples)


if __name__ == "__main__":
    unittest.main()

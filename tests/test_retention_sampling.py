from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data.retention_sampling import select_identity_retention_subset


def sample(root: Path, split: str, pid: int, camid: int, index: int) -> dict:
    return {
        "img_path": str(root / split / f"{pid:04d}_c{camid + 1}_{index:04d}.jpg"),
        "pid": pid,
        "camid": camid,
    }


class RetentionSamplingTest(unittest.TestCase):
    def fixtures(self, root: Path) -> tuple[list[dict], list[dict]]:
        queries: list[dict] = []
        galleries: list[dict] = []
        for pid in range(1, 21):
            queries.append(sample(root, "query", pid, 0, 0))
            galleries.append(sample(root, "gallery", pid, 1, 0))
            galleries.append(sample(root, "gallery", pid, 2, 1))
        return queries, galleries

    def test_selects_ten_percent_by_identity_and_keeps_all_selected_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queries, galleries = self.fixtures(root)
            selected_query, selected_gallery, metadata = select_identity_retention_subset(
                queries, galleries, dataset_root=root, identity_ratio=0.10, seed=42
            )
        selected_pids = {int(item["pid"]) for item in selected_query}
        self.assertEqual(len(selected_pids), 2)
        self.assertEqual({int(item["pid"]) for item in selected_gallery}, selected_pids)
        self.assertEqual(len(selected_query), 2)
        self.assertEqual(len(selected_gallery), 4)
        self.assertEqual(metadata["selected_identity_count"], 2)

    def test_selection_and_checksum_are_reproducible_across_roots(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            q1, g1 = self.fixtures(Path(first))
            q2, g2 = self.fixtures(Path(second))
            _, _, metadata1 = select_identity_retention_subset(
                q1, g1, dataset_root=first, identity_ratio=0.10, seed=42
            )
            _, _, metadata2 = select_identity_retention_subset(
                q2, g2, dataset_root=second, identity_ratio=0.10, seed=42
            )
        self.assertEqual(metadata1["selected_identity_sha256"], metadata2["selected_identity_sha256"])
        self.assertEqual(metadata1["subset_sha256"], metadata2["subset_sha256"])

    def test_excludes_identity_without_cross_camera_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queries, galleries = self.fixtures(root)
            queries.append(sample(root, "query", 99, 0, 0))
            galleries.append(sample(root, "gallery", 99, 0, 0))
            selected_query, _, metadata = select_identity_retention_subset(
                queries, galleries, dataset_root=root, identity_ratio=1.0, seed=42
            )
        self.assertNotIn(99, {int(item["pid"]) for item in selected_query})
        self.assertEqual(metadata["eligible_identity_count"], 20)

    def test_rejects_invalid_ratio(self) -> None:
        with self.assertRaises(ValueError):
            select_identity_retention_subset([], [], dataset_root=".", identity_ratio=0.0, seed=42)


if __name__ == "__main__":
    unittest.main()

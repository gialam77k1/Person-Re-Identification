from __future__ import annotations

import unittest
from pathlib import Path

from src.champion_gallery_search import (
    GalleryEmbedding,
    Identity,
    ChampionSearchError,
    cosine_similarity,
    parse_identity,
    rank_gallery,
)


class ChampionGallerySearchTest(unittest.TestCase):
    def test_parse_duke_and_market_style_names(self) -> None:
        self.assertEqual(parse_identity(Path("0244_c7_query.jpg")), Identity(244, 7))
        self.assertEqual(
            parse_identity(Path("0001_c2s1_001051_00.jpg")), Identity(1, 2)
        )
        self.assertIsNone(parse_identity(Path("unlabelled.jpg")))

    def test_cosine_rejects_dimension_mismatch(self) -> None:
        with self.assertRaises(ChampionSearchError):
            cosine_similarity((1.0, 0.0), (1.0,))

    def test_rank_gallery_returns_only_top_three_and_marks_matches(self) -> None:
        query_identity = Identity(24, 7)
        gallery = [
            GalleryEmbedding(Path("0244_c2_a.jpg"), (1.0, 0.0), Identity(24, 2)),
            GalleryEmbedding(Path("0244_c5_b.jpg"), (0.9, 0.1), Identity(24, 5)),
            GalleryEmbedding(Path("0100_c1_c.jpg"), (0.7, 0.3), Identity(100, 1)),
            GalleryEmbedding(Path("0200_c3_d.jpg"), (0.0, 1.0), Identity(200, 3)),
        ]
        ranked = rank_gallery((1.0, 0.0), query_identity, gallery)
        self.assertEqual(len(ranked), 3)
        self.assertEqual([item["rank"] for item in ranked], [1, 2, 3])
        self.assertEqual([item["match"] for item in ranked], [True, True, False])

    def test_rank_gallery_excludes_same_identity_and_camera(self) -> None:
        query_identity = Identity(24, 7)
        ranked = rank_gallery(
            (1.0, 0.0),
            query_identity,
            [
                GalleryEmbedding(
                    Path("0244_c7_same-camera.jpg"), (1.0, 0.0), Identity(24, 7)
                ),
                GalleryEmbedding(
                    Path("0244_c2_cross-camera.jpg"), (0.9, 0.1), Identity(24, 2)
                ),
            ],
        )
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["person_id"], 24)
        self.assertEqual(ranked[0]["camera_id"], 2)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from src.find_candidate_artifact import CandidateArtifactError, select_artifact
from src.materialize_candidate_params import (
    CandidateParamsError,
    materialize_params,
)
from src.resolve_release_publication import ReleasePublicationError, resolve_stage


class CandidateReleaseMaterializationTest(unittest.TestCase):
    def test_selects_latest_non_expired_exact_artifact(self) -> None:
        selected = select_artifact(
            {
                "artifacts": [
                    {
                        "name": "reports-cycle-1",
                        "expired": False,
                        "created_at": "2026-11-10T01:00:00Z",
                        "workflow_run": {"id": 10},
                    },
                    {
                        "name": "reports-cycle-1",
                        "expired": False,
                        "created_at": "2026-11-11T01:00:00Z",
                        "workflow_run": {"id": 11},
                    },
                    {
                        "name": "reports-cycle-1",
                        "expired": True,
                        "created_at": "2026-11-12T01:00:00Z",
                        "workflow_run": {"id": 12},
                    },
                ]
            },
            "reports-cycle-1",
        )
        self.assertEqual(selected["workflow_run"]["id"], 11)

    def test_rejects_missing_candidate_artifact(self) -> None:
        with self.assertRaises(CandidateArtifactError):
            select_artifact({"artifacts": []}, "reports-cycle-1")

    def test_publication_must_match_release_and_slug(self) -> None:
        publication = {
            "status": "PASS",
            "release_id": "market1501-duke-vit-bnneck:v2",
            "dvc": {"stage": "v2_package_triton"},
            "model_manifest": {
                "path": "artifacts/pipeline/market1501-duke-vit-bnneck-v2/release/model_manifest.json"
            },
        }
        self.assertEqual(
            resolve_stage(
                publication,
                "market1501-duke-vit-bnneck:v2",
                "market1501-duke-vit-bnneck-v2",
            ),
            "v2_package_triton",
        )
        with self.assertRaises(ReleasePublicationError):
            resolve_stage(publication, "market1501-duke-vit-bnneck:v3", "wrong-v3")

    @staticmethod
    def candidate_lock() -> dict:
        return {
            "schema": "2.0",
            "stages": {
                "v2_validate_release": {
                    "params": {
                        "params.yaml": {
                            "v2_pipeline.release_id": "market1501-duke-vit-bnneck:v3",
                            "v2_pipeline.release_slug": "market1501-duke-vit-bnneck-v3",
                            "v2_pipeline.source_root": "artifacts/duke/market1501-duke-vit-bnneck-v3",
                        }
                    }
                },
                "v2_package_triton": {
                    "params": {
                        "params.yaml": {
                            "v2_pipeline.release_slug": "market1501-duke-vit-bnneck-v3",
                            "v2_pipeline.model_version": 3,
                        }
                    }
                },
            },
        }

    def test_restores_legacy_candidate_params_from_lock(self) -> None:
        base = {
            "pipeline": {"release_id": "unrelated:v1"},
            "v2_pipeline": {
                "release_id": "market1501-duke-vit-bnneck:v2",
                "release_slug": "market1501-duke-vit-bnneck-v2",
                "source_root": "artifacts/duke/market1501-duke-vit-bnneck-v2",
                "model_version": 2,
                "conda_env": "reid",
            },
        }
        restored = materialize_params(
            base,
            self.candidate_lock(),
            "market1501-duke-vit-bnneck:v3",
            "market1501-duke-vit-bnneck-v3",
        )
        self.assertEqual(restored["v2_pipeline"]["model_version"], 3)
        self.assertEqual(
            restored["v2_pipeline"]["release_slug"],
            "market1501-duke-vit-bnneck-v3",
        )
        self.assertEqual(restored["pipeline"], base["pipeline"])

    def test_snapshot_must_match_candidate_lock(self) -> None:
        base = {"v2_pipeline": {}}
        snapshot = {
            "v2_pipeline": {
                "release_id": "market1501-duke-vit-bnneck:v3",
                "release_slug": "market1501-duke-vit-bnneck-v4",
                "source_root": "artifacts/duke/market1501-duke-vit-bnneck-v4",
                "model_version": 4,
            }
        }
        with self.assertRaises(CandidateParamsError):
            materialize_params(
                base,
                self.candidate_lock(),
                "market1501-duke-vit-bnneck:v3",
                "market1501-duke-vit-bnneck-v3",
                snapshot,
            )


if __name__ == "__main__":
    unittest.main()

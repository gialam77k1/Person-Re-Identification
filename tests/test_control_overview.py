from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.control_api.config import ControlSettings
from src.control_api.overview import OverviewService


class FakeHttpClient:
    def get_text(self, url: str) -> str:
        return "ready"

    def get_json(self, url: str) -> dict:
        if url.endswith("/model-info"):
            return {
                "release_id": "market1501-vit-bnneck:v1",
                "embedding_dim": 512,
                "model_name": "reid_embedding",
                "model_version": "1",
                "qdrant_collection": "reference-v1",
            }
        if "registered-models/alias" in url:
            return {
                "model_version": {
                    "tags": [
                        {"key": "release.id", "value": "market1501-vit-bnneck:v1"}
                    ]
                }
            }
        if url.endswith("/aliases"):
            return {
                "result": {
                    "aliases": [
                        {
                            "alias_name": "reid_reference_active",
                            "collection_name": "reference-v1",
                        }
                    ]
                }
            }
        if "/collections/" in url:
            return {"result": {"status": "green", "points_count": 3368}}
        return {"status": "ready"}

    def prometheus_query(self, base_url: str, query: str) -> dict:
        return {
            "data": {
                "result": [
                    {
                        "metric": {"release_id": "market1501-vit-bnneck:v1"},
                        "value": [123.0, "1"],
                    }
                ]
            }
        }


class InsufficientDataHttpClient(FakeHttpClient):
    def prometheus_query(self, base_url: str, query: str) -> dict:
        if query == "reid_embedding_drift_state":
            metric = {"release_id": "model:v3", "state": "INSUFFICIENT_DATA"}
            value = "1"
        elif query == "reid_embedding_drift_current_samples":
            metric, value = {"release_id": "model:v3"}, "27"
        elif query == "reid_embedding_drift_minimum_samples":
            metric, value = {"release_id": "model:v3"}, "100"
        else:
            return {"data": {"result": []}}
        return {"data": {"result": [{"metric": metric, "value": [123.0, value]}]}}


class OverviewServiceTest(unittest.TestCase):
    def test_aggregates_service_model_collection_and_drift_status(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = replace(
                ControlSettings.from_env(), database_path=Path(temporary) / "db"
            )
            overview = OverviewService(settings, FakeHttpClient()).overview()

        self.assertEqual(overview["services"]["ready"], 5)
        self.assertEqual(overview["services"]["checked"], 5)
        self.assertEqual(overview["model"]["embedding_dim"], 512)
        self.assertEqual(overview["collection"]["points_count"], 3368)
        self.assertEqual(overview["drift"]["status"], "DRIFT")
        self.assertTrue(overview["drift"]["matches_serving_release"])
        self.assertEqual(overview["alignment"]["status"], "ALIGNED")
        self.assertEqual(
            overview["alignment"]["qdrant_alias_target"], "reference-v1"
        )

    def test_browser_links_never_expose_docker_only_hostnames(self) -> None:
        settings = ControlSettings.from_env()
        services = OverviewService(settings, FakeHttpClient()).services()
        by_name = {service["name"]: service for service in services}

        self.assertEqual(
            by_name["Triton"]["url"],
            "http://localhost:8000/v2",
        )
        self.assertEqual(
            by_name["Inference API"]["url"],
            "http://localhost:8080/docs",
        )
        self.assertEqual(
            by_name["Prometheus"]["url"],
            "http://localhost:9090",
        )
        self.assertNotEqual(
            by_name["Prometheus"]["url"],
            by_name["Grafana"]["url"],
        )
        self.assertNotIn("triton-server", by_name["Triton"]["url"])
        self.assertNotIn("inference-api", by_name["Inference API"]["url"])

    def test_insufficient_runtime_samples_are_not_reported_as_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = replace(
                ControlSettings.from_env(), database_path=Path(temporary) / "db"
            )
            overview = OverviewService(settings, InsufficientDataHttpClient()).overview()

        self.assertEqual(overview["drift"]["status"], "INSUFFICIENT_DATA")
        self.assertIsNone(overview["drift"]["detected"])
        self.assertEqual(overview["drift"]["current_samples"], 27)
        self.assertEqual(overview["drift"]["minimum_samples"], 100)
        self.assertFalse(overview["drift"]["matches_serving_release"])

    def test_version_mismatch_is_reported_instead_of_hidden(self) -> None:
        class MismatchedHttpClient(FakeHttpClient):
            def get_json(self, url: str) -> dict:
                if "registered-models/alias" in url:
                    return {
                        "model_version": {
                            "tags": [{"key": "release.id", "value": "model:v2"}]
                        }
                    }
                if url.endswith("/aliases"):
                    return {
                        "result": {
                            "aliases": [
                                {
                                    "alias_name": "reid_reference_active",
                                    "collection_name": "reference-v0",
                                }
                            ]
                        }
                    }
                return super().get_json(url)

        settings = ControlSettings.from_env()
        overview = OverviewService(settings, MismatchedHttpClient()).overview()

        self.assertEqual(overview["alignment"]["status"], "MISMATCH")
        self.assertFalse(overview["alignment"]["checks"]["registry_champion"])
        self.assertFalse(overview["alignment"]["checks"]["qdrant_alias"])


if __name__ == "__main__":
    unittest.main()

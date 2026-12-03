from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.trace_api.service import TraceService
from src.trace_api.store import TraceStore


class FakeInference:
    def close(self) -> None:
        pass

    def model_info(self) -> dict:
        return {"release_id": "model:v3", "embedding_dim": 3}

    def embed(self, content: bytes, filename: str, content_type: str) -> dict:
        return {"model_release": "model:v3", "embedding": [1.0, 0.0, 0.0]}


class FakeRegistry:
    def close(self) -> None:
        pass

    def champion(self, model_name: str, alias: str) -> dict:
        return {"release_id": "model:v3", "registry_version": "7"}


class FakeQdrant:
    def close(self) -> None:
        pass

    def query(self, vector: list[float], limit: int) -> list[dict]:
        return [
            {
                "score": 0.82,
                "payload": {
                    "identity_id": "demo:1",
                    "display_name": "Demo Person 0001",
                    "occurrence_id": "one",
                },
            }
        ]


class FakeObjects:
    def ensure_bucket(self) -> None:
        pass


class TraceServiceTests(unittest.TestCase):
    def test_search_stays_available_with_explicit_version_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = TraceStore(Path(directory) / "trace.db")
            store.add_revision(
                "revision-a",
                [
                    {
                        "id": "one",
                        "identity_id": "demo:1",
                        "display_name": "Demo Person 0001",
                        "camera_id": 1,
                        "captured_at": "2026-12-01T08:00:00+07:00",
                        "object_key": "gallery/revision-a/one.jpg",
                        "content_type": "image/jpeg",
                        "source_name": "one.jpg",
                        "content_sha256": "abc",
                    }
                ],
            )
            store.update_state(
                status="READY",
                active_collection="gallery_v2",
                active_revision="revision-a",
                desired_revision="revision-a",
                gallery_release="model:v2",
                processed=1,
                total=1,
            )
            settings = SimpleNamespace(match_threshold=0.6)
            service = TraceService(
                settings,
                store=store,
                inference=FakeInference(),
                registry=FakeRegistry(),
                qdrant=FakeQdrant(),
                objects=FakeObjects(),
            )

            result = service.search(b"query", "query.jpg", "image/jpeg")

            self.assertTrue(result["matched"])
            self.assertTrue(result["compatibility_mode"])
            self.assertEqual(result["query_model_release"], "model:v3")
            self.assertEqual(result["gallery_model_release"], "model:v2")
            self.assertEqual(len(result["appearances"]), 1)


if __name__ == "__main__":
    unittest.main()

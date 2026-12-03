from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.trace_api.store import TraceStore


class TraceStoreTests(unittest.TestCase):
    def test_gallery_revision_and_state_survive_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.db"
            store = TraceStore(path)
            store.add_revision(
                "revision-a",
                [
                    {
                        "id": "one",
                        "identity_id": "demo:1",
                        "display_name": "Demo Person 0001",
                        "camera_id": 2,
                        "captured_at": "2026-12-01T08:00:00+07:00",
                        "object_key": "gallery/revision-a/one.jpg",
                        "content_type": "image/jpeg",
                        "source_name": "0001_c2.jpg",
                        "content_sha256": "abc",
                    }
                ],
            )
            store.update_state(
                status="READY",
                active_collection="gallery_v2",
                active_revision="revision-a",
                gallery_release="model:v2",
                processed=1,
                total=1,
            )

            reopened = TraceStore(path)
            self.assertEqual(reopened.state()["gallery_release"], "model:v2")
            self.assertEqual(
                reopened.revision_summary("revision-a"),
                {"images": 1, "identities": 1, "cameras": 1},
            )
            self.assertEqual(reopened.identity_occurrences("revision-a", "demo:1")[0]["camera_id"], 2)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import httpx

from src.trace_api.clients import MlflowRegistryClient


class MlflowRegistryClientTests(unittest.TestCase):
    def test_champion_uses_mlflow_v3_alias_endpoint(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/api/2.0/mlflow/registered-models/alias")
            self.assertEqual(request.url.params["name"], "reid-model")
            self.assertEqual(request.url.params["alias"], "champion")
            return httpx.Response(
                200,
                json={
                    "model_version": {
                        "version": "4",
                        "run_id": "run-123",
                        "tags": [{"key": "release.id", "value": "reid-model:v7"}],
                    }
                },
            )

        client = MlflowRegistryClient("http://mlflow:5000")
        client.http.close()
        client.http = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            result = client.champion("reid-model", "champion")
        finally:
            client.close()

        self.assertEqual(
            result,
            {
                "release_id": "reid-model:v7",
                "registry_version": "4",
                "run_id": "run-123",
            },
        )


if __name__ == "__main__":
    unittest.main()

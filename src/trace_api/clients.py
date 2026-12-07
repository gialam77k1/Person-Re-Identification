from __future__ import annotations

from io import BytesIO
from typing import Any
from urllib.parse import quote

import httpx


class TraceUpstreamError(RuntimeError):
    """Raised when an external serving dependency cannot satisfy a request."""


class InferenceClient:
    def __init__(self, base_url: str, timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self.http.close()

    def ready(self) -> dict[str, Any]:
        return self._get("/ready")

    def model_info(self) -> dict[str, Any]:
        return self._get("/model-info")

    def embed(self, content: bytes, filename: str, content_type: str) -> dict[str, Any]:
        try:
            response = self.http.post(
                f"{self.base_url}/embed",
                files={"image": (filename, content, content_type)},
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TraceUpstreamError(f"Inference embedding failed: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("embedding"), list):
            raise TraceUpstreamError("Inference API returned an invalid embedding payload")
        return payload

    def _get(self, endpoint: str) -> dict[str, Any]:
        try:
            response = self.http.get(f"{self.base_url}{endpoint}")
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TraceUpstreamError(f"Cannot read {endpoint} from inference API: {exc}") from exc
        if not isinstance(payload, dict):
            raise TraceUpstreamError(f"Inference API {endpoint} returned invalid JSON")
        return payload


class MlflowRegistryClient:
    def __init__(self, base_url: str, timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self.http.close()

    def champion(self, model_name: str, alias: str) -> dict[str, str]:
        try:
            response = self.http.get(
                # MLflow 3.x exposes alias lookup at /registered-models/alias.
                # The old /get-by-alias route returns 404 on current servers.
                f"{self.base_url}/api/2.0/mlflow/registered-models/alias",
                params={"name": model_name, "alias": alias},
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TraceUpstreamError(f"Cannot resolve MLflow champion alias: {exc}") from exc
        version = payload.get("model_version") if isinstance(payload, dict) else None
        if not isinstance(version, dict):
            raise TraceUpstreamError("MLflow champion response has no model_version")
        tags = {
            str(item.get("key")): str(item.get("value"))
            for item in version.get("tags", [])
            if isinstance(item, dict) and item.get("key")
        }
        release_id = tags.get("release.id", "")
        if not release_id:
            raise TraceUpstreamError("MLflow champion has no release.id tag")
        return {
            "release_id": release_id,
            "registry_version": str(version.get("version", "")),
            "run_id": str(version.get("run_id", "")),
        }


class QdrantGalleryClient:
    def __init__(self, base_url: str, alias: str, timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.alias = alias
        self.http = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self.http.close()

    def collection_exists(self, collection: str) -> bool:
        response = self.http.get(f"{self.base_url}/collections/{quote(collection, safe='')}", timeout=self.http.timeout)
        if response.status_code == 404:
            return False
        self._raise(response, "read Qdrant collection")
        return True

    def create_collection(self, collection: str, dimension: int) -> None:
        response = self.http.put(
            f"{self.base_url}/collections/{quote(collection, safe='')}",
            json={"vectors": {"size": dimension, "distance": "Cosine"}},
        )
        self._raise(response, "create Qdrant gallery collection")

    def point_count(self, collection: str) -> int:
        response = self.http.post(
            f"{self.base_url}/collections/{quote(collection, safe='')}/points/count",
            json={"exact": True},
        )
        self._raise(response, "count Qdrant gallery points")
        return int(response.json().get("result", {}).get("count", 0))

    def delete_collection(self, collection: str) -> None:
        response = self.http.delete(f"{self.base_url}/collections/{quote(collection, safe='')}")
        self._raise(response, "delete incomplete Qdrant gallery collection")

    def upsert(self, collection: str, points: list[dict[str, Any]]) -> None:
        response = self.http.put(
            f"{self.base_url}/collections/{quote(collection, safe='')}/points",
            params={"wait": "true"},
            json={"points": points},
        )
        self._raise(response, "upsert Qdrant gallery points")

    def query(
        self,
        vector: list[float],
        limit: int = 100,
        *,
        identity_id: str | None = None,
    ) -> list[dict[str, Any]]:
        request: dict[str, Any] = {
            "query": vector,
            "limit": limit,
            "with_payload": True,
            "with_vector": False,
        }
        if identity_id is not None:
            request["filter"] = {
                "must": [
                    {
                        "key": "identity_id",
                        "match": {"value": identity_id},
                    }
                ]
            }
        response = self.http.post(
            f"{self.base_url}/collections/{quote(self.alias, safe='')}/points/query",
            json=request,
        )
        self._raise(response, "query Qdrant gallery")
        payload = response.json()
        points = payload.get("result", {}).get("points", [])
        if not isinstance(points, list):
            raise TraceUpstreamError("Qdrant gallery query returned invalid points")
        return points

    def alias_target(self) -> str | None:
        response = self.http.get(f"{self.base_url}/aliases")
        self._raise(response, "read Qdrant aliases")
        aliases = response.json().get("result", {}).get("aliases", [])
        for item in aliases if isinstance(aliases, list) else []:
            if isinstance(item, dict) and item.get("alias_name") == self.alias:
                return str(item.get("collection_name"))
        return None

    def switch_alias(self, collection: str) -> None:
        current = self.alias_target()
        actions: list[dict[str, Any]] = []
        if current:
            actions.append({"delete_alias": {"alias_name": self.alias}})
        actions.append({"create_alias": {"collection_name": collection, "alias_name": self.alias}})
        response = self.http.post(f"{self.base_url}/collections/aliases", json={"actions": actions})
        self._raise(response, "switch Qdrant gallery alias")

    @staticmethod
    def _raise(response: httpx.Response, action: str) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise TraceUpstreamError(f"Cannot {action}: HTTP {response.status_code} {response.text}") from exc


class S3GalleryStore:
    def __init__(
        self,
        *,
        endpoint_url: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str,
    ) -> None:
        import boto3

        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
        )

    def ensure_bucket(self) -> None:
        names = {item["Name"] for item in self.client.list_buckets().get("Buckets", [])}
        if self.bucket not in names:
            self.client.create_bucket(Bucket=self.bucket)

    def put(self, key: str, content: bytes, content_type: str) -> None:
        self.client.upload_fileobj(BytesIO(content), self.bucket, key, ExtraArgs={"ContentType": content_type})

    def get(self, key: str) -> tuple[bytes, str]:
        response = self.client.get_object(Bucket=self.bucket, Key=key)
        return response["Body"].read(), str(response.get("ContentType") or "image/jpeg")

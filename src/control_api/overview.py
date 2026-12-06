from __future__ import annotations

from collections.abc import Callable
from typing import Any
import urllib.parse

from src.control_api.clients import ControlUpstreamError, HttpClient
from src.control_api.config import ControlSettings


class OverviewService:
    def __init__(self, settings: ControlSettings, client: HttpClient | None = None) -> None:
        self.settings = settings
        self.client = client or HttpClient()

    def services(self) -> list[dict[str, Any]]:
        definitions: list[tuple[str, str, Callable[[], Any]]] = [
            (
                "MLflow",
                self.settings.public_mlflow_url,
                lambda: self.client.get_text(f"{self.settings.mlflow_url}/health"),
            ),
            (
                "Prometheus",
                self.settings.public_prometheus_url,
                lambda: self.client.get_text(f"{self.settings.prometheus_url}/-/ready"),
            ),
            (
                "Qdrant",
                self.settings.public_qdrant_url,
                lambda: self.client.get_json(
                    f"{self.settings.qdrant_url}/collections/{self.settings.qdrant_collection}"
                ),
            ),
            (
                "Triton",
                self.settings.public_triton_url,
                lambda: self.client.get_text(
                    f"{self.settings.triton_url}/v2/models/{self.settings.triton_model}/ready"
                ),
            ),
            (
                "Inference API",
                self.settings.public_inference_api_url,
                lambda: self.client.get_json(f"{self.settings.inference_api_url}/ready"),
            ),
        ]
        results = [self._probe(name, url, probe) for name, url, probe in definitions]
        results.extend(
            [
                {"name": "Grafana", "status": "LINK", "url": self.settings.public_grafana_url},
                {"name": "MinIO", "status": "LINK", "url": self.settings.public_minio_url},
                {
                    "name": "GitHub Actions",
                    "status": "LINK",
                    "url": self.settings.public_github_actions_url,
                },
            ]
        )
        return results

    def overview(self) -> dict[str, Any]:
        services = self.services()
        model = self._safe_json(f"{self.settings.inference_api_url}/model-info")
        serving_release = str(model.get("release_id") or "")
        collection = self._safe_json(
            f"{self.settings.qdrant_url}/collections/{self.settings.qdrant_collection}"
        )
        registry_champion = self._registry_champion()
        qdrant_alias_target = self._qdrant_alias_target()
        alignment = self._alignment(
            model,
            registry_champion=registry_champion,
            qdrant_alias_target=qdrant_alias_target,
        )
        drift = self._drift(serving_release)
        ready_count = sum(item["status"] == "READY" for item in services)
        checked_count = sum(item["status"] != "LINK" for item in services)
        return {
            "services": {"ready": ready_count, "checked": checked_count, "items": services},
            "model": model,
            "collection": collection.get("result", collection),
            "alignment": alignment,
            "drift": drift,
        }

    def _drift(self, serving_release: str = "") -> dict[str, Any]:
        try:
            state_response = self.client.prometheus_query(
                self.settings.prometheus_url, "reid_embedding_drift_state"
            )
            state_results = state_response.get("data", {}).get("result", [])
            sample = self._release_sample(state_results, serving_release)
            if sample is not None:
                labels = sample.get("metric", {})
                raw_state = str(labels.get("state", "")).upper()
                if raw_state in {"PASS", "DRIFT", "INSUFFICIENT_DATA"}:
                    current = self._prometheus_value(
                        "reid_embedding_drift_current_samples", serving_release
                    )
                    minimum = self._prometheus_value(
                        "reid_embedding_drift_minimum_samples", serving_release
                    )
                    drift_release = self._metric_release(labels)
                    return {
                        "status": "STABLE" if raw_state == "PASS" else raw_state,
                        "detected": (
                            True
                            if raw_state == "DRIFT"
                            else False if raw_state == "PASS" else None
                        ),
                        "labels": labels,
                        "release_id": drift_release or None,
                        "matches_serving_release": bool(
                            serving_release and drift_release == serving_release
                        ),
                        "current_samples": int(current) if current is not None else None,
                        "minimum_samples": int(minimum) if minimum is not None else None,
                    }
            response = self.client.prometheus_query(
                self.settings.prometheus_url, "reid_embedding_drift_detected"
            )
            results = response.get("data", {}).get("result", [])
            sample = self._release_sample(results, serving_release)
            if sample is None:
                return {"status": "NO_DATA", "detected": None}
            value = sample.get("value", [None, None])
            labels = sample.get("metric", {})
            drift_release = self._metric_release(labels)
            return {
                "status": "DRIFT" if float(value[1]) == 1.0 else "STABLE",
                "detected": float(value[1]) == 1.0,
                "labels": labels,
                "release_id": drift_release or None,
                "matches_serving_release": bool(
                    serving_release and drift_release == serving_release
                ),
            }
        except (ControlUpstreamError, TypeError, ValueError, IndexError):
            return {"status": "UNAVAILABLE", "detected": None}

    def _prometheus_value(self, query: str, serving_release: str = "") -> float | None:
        response = self.client.prometheus_query(self.settings.prometheus_url, query)
        results = response.get("data", {}).get("result", [])
        sample = self._release_sample(results, serving_release)
        if sample is None:
            return None
        value = sample.get("value", [None, None])
        return float(value[1])

    def _registry_champion(self) -> str | None:
        if not self.settings.registry_model_name:
            return None
        query = urllib.parse.urlencode(
            {
                "name": self.settings.registry_model_name,
                "alias": self.settings.registry_champion_alias,
            }
        )
        payload = self._safe_json(
            f"{self.settings.mlflow_url}/api/2.0/mlflow/registered-models/alias?{query}"
        )
        version = payload.get("model_version", payload)
        if not isinstance(version, dict):
            return None
        tags = self._tags(version.get("tags"))
        return tags.get("release.id") or tags.get("release_id")

    def _qdrant_alias_target(self) -> str | None:
        payload = self._safe_json(f"{self.settings.qdrant_url}/aliases")
        aliases = payload.get("result", {}).get("aliases", [])
        for item in aliases if isinstance(aliases, list) else []:
            if (
                isinstance(item, dict)
                and item.get("alias_name") == self.settings.qdrant_collection
            ):
                target = item.get("collection_name")
                return str(target) if target else None
        return None

    def _alignment(
        self,
        model: dict[str, Any],
        *,
        registry_champion: str | None,
        qdrant_alias_target: str | None,
    ) -> dict[str, Any]:
        serving_release = str(model.get("release_id") or "")
        runtime_collection = str(model.get("qdrant_collection") or "")
        checks = {
            "registry_champion": bool(
                serving_release
                and registry_champion
                and registry_champion == serving_release
            ),
            "qdrant_alias": bool(
                runtime_collection
                and qdrant_alias_target
                and qdrant_alias_target == runtime_collection
            ),
        }
        known = {
            "registry_champion": bool(registry_champion),
            "qdrant_alias": bool(qdrant_alias_target and runtime_collection),
        }
        status = (
            "MISMATCH"
            if any(known[name] and not checks[name] for name in checks)
            else "ALIGNED"
            if serving_release and all(known.values()) and all(checks.values())
            else "UNKNOWN"
        )
        return {
            "status": status,
            "serving_release": serving_release or None,
            "registry_champion": registry_champion,
            "runtime_collection": runtime_collection or None,
            "qdrant_alias": self.settings.qdrant_collection,
            "qdrant_alias_target": qdrant_alias_target,
            "triton_model": model.get("model_name") or self.settings.triton_model,
            "triton_model_version": model.get("model_version"),
            "checks": checks,
            "known": known,
        }

    @staticmethod
    def _metric_release(labels: Any) -> str:
        if not isinstance(labels, dict):
            return ""
        return str(labels.get("release_id") or labels.get("source_release") or "")

    @classmethod
    def _release_sample(cls, results: Any, serving_release: str) -> dict[str, Any] | None:
        if not isinstance(results, list) or not results:
            return None
        if serving_release:
            for sample in results:
                if (
                    isinstance(sample, dict)
                    and cls._metric_release(sample.get("metric")) == serving_release
                ):
                    return sample
        return next((sample for sample in results if isinstance(sample, dict)), None)

    @staticmethod
    def _tags(value: Any) -> dict[str, str]:
        if isinstance(value, dict):
            return {str(key): str(item) for key, item in value.items()}
        if isinstance(value, list):
            return {
                str(item.get("key")): str(item.get("value"))
                for item in value
                if isinstance(item, dict) and item.get("key") is not None
            }
        return {}

    def _safe_json(self, url: str) -> dict[str, Any]:
        try:
            return self.client.get_json(url)
        except ControlUpstreamError as exc:
            return {"status": "UNAVAILABLE", "error": str(exc)}

    @staticmethod
    def _probe(name: str, url: str, probe: Callable[[], Any]) -> dict[str, Any]:
        try:
            detail = probe()
            return {"name": name, "status": "READY", "url": url, "detail": detail}
        except ControlUpstreamError as exc:
            return {"name": name, "status": "UNAVAILABLE", "url": url, "error": str(exc)}

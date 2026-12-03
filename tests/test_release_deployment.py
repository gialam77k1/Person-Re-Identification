from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.release_deployment import (
    ReleaseError,
    build_image_reference,
    build_compose_environment,
    canonical_yaml_checksum,
    historical_git_checksum,
    materialize_serving_bundle,
    production_runtime_environment,
    resolve_monitoring_storage_path,
    rollback,
    runtime_snapshot_record,
    select_rollback_record,
    validate_candidate,
    validate_image_reference,
    verify_release_alignment,
    write_deployment_state,
    write_pending_state,
    write_production_runtime_environment,
)


class ReleaseDeploymentTest(unittest.TestCase):
    def make_candidate(self, root: Path, status: str = "PASS") -> tuple[Path, Path]:
        artifact = root / "model.bin"
        artifact.write_bytes(b"model")
        checksum = hashlib.sha256(b"model").hexdigest()
        artifact_entry = {
            "role": "onnx_graph",
            "repository_path": str(artifact),
            "sha256": checksum,
        }
        manifest = {
            "release": {
                "release_id": "market1501-vit-bnneck:v1",
                "status": "validated" if status == "PASS" else "rejected",
            },
            "source": {"git_commit": "a" * 40},
            "validation": {"status": status},
            "files": [artifact_entry],
        }
        report = {
            "release_id": "market1501-vit-bnneck:v1",
            "status": status,
            "passed": status == "PASS",
            "failed_checks": [] if status == "PASS" else ["quality_rank1"],
            "validated_artifacts": [artifact_entry],
        }
        manifest_path = root / "manifest.json"
        report_path = root / "report.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return report_path, manifest_path

    def test_image_tag_contains_commit_and_release(self) -> None:
        image = build_image_reference("reid-api", "1ca60d8f00", "market1501-vit-bnneck:v1")
        self.assertEqual(image, "reid-api:1ca60d8-model-v1")
        validate_image_reference(image, "1ca60d8f00", "market1501-vit-bnneck:v1")
        with self.assertRaises(ReleaseError):
            validate_image_reference("reid-api:latest", "1ca60d8f00", "market1501-vit-bnneck:v1")

    def test_historical_contract_checksum_uses_release_git_commit(self) -> None:
        payload = b"historical-policy"
        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout=payload, stderr=b""
        )
        with patch("src.release_deployment.subprocess.run", return_value=completed) as run:
            checksum = historical_git_checksum("a" * 40, Path.cwd() / "configs/policy.yaml")

        self.assertEqual(checksum, hashlib.sha256(payload).hexdigest())
        self.assertEqual(
            run.call_args.args[0],
            ["git", "show", f"{'a' * 40}:configs/policy.yaml"],
        )

    def test_canonical_yaml_checksum_ignores_comments_and_layout(self) -> None:
        commented = b"schema: 1\n# policy note\nquality: {rank1: 0.8}\n"
        generated = b"schema: 1\nquality:\n  rank1: 0.8\n"

        self.assertEqual(
            canonical_yaml_checksum(commented),
            canonical_yaml_checksum(generated),
        )

    def test_compose_uses_absolute_host_path_for_triton_bind_mount(self) -> None:
        repository = Path.cwd() / "artifacts/pipeline/release/triton/model_repository"
        environment = build_compose_environment(
            {"KEEP": "value"},
            release_id="market1501-duke-vit-bnneck:v2",
            image="ghcr.io/example/reid-api:abc-model-v2",
            manifest_relative=Path("artifacts/pipeline/release/release/model_manifest.json"),
            triton_relative=Path("artifacts/pipeline/release/triton/model_repository"),
            triton_repository=repository,
            serving_artifacts_root=Path.cwd() / "runtime/artifacts",
            model_name="reid_embedding",
            model_version="2",
            qdrant_collection="reid_reference_active",
            monitoring_storage_path=Path.cwd() / "runtime/monitoring",
        )

        self.assertEqual(environment["KEEP"], "value")
        self.assertEqual(environment["RELEASE_RUNTIME_MANAGED"], "1")
        self.assertEqual(environment["RELEASE_ID"], "market1501-duke-vit-bnneck:v2")
        self.assertEqual(environment["TRITON_MODEL_REPOSITORY"], str(repository.resolve()))
        self.assertEqual(
            environment["SERVING_ARTIFACTS_ROOT"],
            str((Path.cwd() / "runtime/artifacts").resolve()),
        )
        self.assertFalse(Path(environment["API_TRITON_MODEL_REPOSITORY"]).is_absolute())
        self.assertEqual(environment["TRITON_MODEL_NAME"], "reid_embedding")
        self.assertEqual(environment["TRITON_MODEL_VERSION"], "2")
        self.assertEqual(environment["QDRANT_COLLECTION"], "reid_reference_active")
        self.assertEqual(
            environment["MONITORING_STORAGE_PATH"],
            str((Path.cwd() / "runtime/monitoring").resolve()),
        )

    def test_node_exporter_mount_is_canonical_monitoring_storage(self) -> None:
        inspected = json.dumps(
            [
                {
                    "Mounts": [
                        {
                            "Destination": "/textfile",
                            "Source": "/persistent/reid-monitoring/textfile",
                        }
                    ]
                }
            ]
        )
        with patch("src.release_deployment.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = inspected
            resolved = resolve_monitoring_storage_path("../ephemeral")

        self.assertEqual(resolved, Path("/persistent/reid-monitoring"))

    def test_production_runtime_overlay_is_release_agnostic(self) -> None:
        record = {
            "release_id": "person-reid:v4",
            "image": "ghcr.io/example/reid-api:abc-model-v4",
            "serving_artifacts_root": "/srv/releases/v4/artifacts",
            "persistent_triton_model_repository": "/srv/releases/v4/artifacts/triton",
            "triton_model_name": "reid_embedding",
            "triton_model_version": "4",
            "manifest": "artifacts/pipeline/person-reid-v4/release/model_manifest.json",
            "triton_model_repository": "artifacts/pipeline/person-reid-v4/triton/model_repository",
            "qdrant_collection": "reid_reference_person_reid_v4_digest",
        }

        environment = production_runtime_environment(record)

        self.assertEqual(environment["RELEASE_RUNTIME_MANAGED"], "1")
        self.assertEqual(environment["RELEASE_ID"], "person-reid:v4")
        self.assertEqual(environment["TRITON_MODEL_VERSION"], "4")
        self.assertEqual(
            environment["QDRANT_COLLECTION"], "reid_reference_person_reid_v4_digest"
        )

    def test_runtime_overlay_is_written_atomically_from_production_state(self) -> None:
        record = {
            "release_id": "person-reid:v5",
            "image": "ghcr.io/example/reid-api:def-model-v5",
            "serving_artifacts_root": "/srv/releases/v5/artifacts",
            "persistent_triton_model_repository": "/srv/releases/v5/artifacts/triton",
            "triton_model_name": "reid_embedding",
            "triton_model_version": "5",
            "manifest": "artifacts/pipeline/person-reid-v5/release/model_manifest.json",
            "triton_model_repository": "artifacts/pipeline/person-reid-v5/triton/model_repository",
            "qdrant_collection": "reid_reference_person_reid_v5_digest",
        }
        with tempfile.TemporaryDirectory() as directory:
            state_root = Path(directory)
            destination = write_production_runtime_environment(state_root, record)
            text = destination.read_text(encoding="utf-8")

            self.assertIn("RELEASE_ID=person-reid:v5\n", text)
            self.assertIn("TRITON_MODEL_VERSION=5\n", text)
            self.assertFalse((destination.parent / ".runtime.env.tmp").exists())

    def test_serving_bundle_survives_source_checkout_cleanup(self) -> None:
        artifacts_root = Path.cwd() / "artifacts"
        with tempfile.TemporaryDirectory(dir=artifacts_root) as source_directory:
            source = Path(source_directory)
            release_root = source / "pipeline" / "release-v2"
            triton = release_root / "triton" / "model_repository"
            manifest = release_root / "release" / "model_manifest.json"
            triton.mkdir(parents=True)
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"release": "v2"}\n', encoding="utf-8")
            (triton / "config.pbtxt").write_text("name: 'reid_embedding'\n", encoding="utf-8")

            with tempfile.TemporaryDirectory() as state_directory:
                persistent_artifacts, persistent_triton = materialize_serving_bundle(
                    Path(state_directory), release_root, manifest, triton
                )
                shutil.rmtree(release_root)
                self.assertTrue((persistent_triton / "config.pbtxt").is_file())
                self.assertTrue(
                    (
                        persistent_artifacts
                        / source.relative_to(artifacts_root)
                        / "pipeline/release-v2/release/model_manifest.json"
                    ).is_file()
                )

    def test_validation_gate_accepts_only_matching_pass_candidate(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            report, manifest = self.make_candidate(root)
            validate_candidate(report, manifest, "market1501-vit-bnneck:v1")
            with self.assertRaises(ReleaseError):
                validate_candidate(report, manifest, "market1501-vit-bnneck:v2")

            failed_report, failed_manifest = self.make_candidate(root, status="FAIL")
            with self.assertRaises(ReleaseError):
                validate_candidate(failed_report, failed_manifest, "market1501-vit-bnneck:v1")

    def test_deployment_state_keeps_previous_release(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_root = Path(directory)
            first = {"release_id": "model:v1", "image": "api:aaa-model-v1"}
            second = {"release_id": "model:v2", "image": "api:bbb-model-v2"}
            write_deployment_state(state_root, "staging", first)
            write_deployment_state(state_root, "staging", second)
            current = json.loads((state_root / "staging/current.json").read_text())
            previous = json.loads((state_root / "staging/previous.json").read_text())
            self.assertEqual(current, second)
            self.assertEqual(previous, first)
            self.assertTrue((state_root / "staging/current.dvc.lock").is_file())
            self.assertTrue((state_root / "staging/previous.dvc.lock").is_file())
            history = list((state_root / "staging/history").glob("*/record.json"))
            self.assertEqual(len(history), 2)

    def test_same_release_retry_does_not_overwrite_previous(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_root = Path(directory)
            first = {"release_id": "model:v1", "image": "api:aaa-model-v1"}
            second = {"release_id": "model:v2", "image": "api:bbb-model-v2"}
            write_deployment_state(state_root, "production", first)
            write_deployment_state(state_root, "production", second)
            write_deployment_state(state_root, "production", second | {"rollback": False})

            previous = json.loads(
                (state_root / "production/previous.json").read_text(encoding="utf-8")
            )
            self.assertEqual(previous["release_id"], "model:v1")

    def test_rollback_falls_back_to_latest_distinct_immutable_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_root = Path(directory)
            first = {
                "release_id": "model:v1",
                "image": "api:aaa-model-v1",
                "deployed_at": "2026-01-01T00:00:00+00:00",
            }
            second = {
                "release_id": "model:v2",
                "image": "api:bbb-model-v2",
                "deployed_at": "2026-02-01T00:00:00+00:00",
            }
            write_deployment_state(state_root, "production", first)
            write_deployment_state(state_root, "production", second)
            # Simulate legacy state corruption where a retry copied current into previous.
            (state_root / "production/previous.json").write_text(
                json.dumps(second), encoding="utf-8"
            )

            selected, lock = select_rollback_record(state_root, "production")

            self.assertEqual(selected["release_id"], "model:v1")
            self.assertEqual(lock.name, "dvc.lock")
            self.assertEqual(lock.parent.name.split("-")[0], "model")

    def test_rollback_uses_immutable_serving_bundle_without_dvc_pull(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts_root = root / "serving/deadbeef/artifacts"
            artifacts_root.mkdir(parents=True)
            previous_lock = root / "previous.dvc.lock"
            previous_lock.write_text("schema: '2.0'\n", encoding="utf-8")
            previous = {
                "release_id": "model:v17",
                "image": "api:abc-model-v17",
                "image_git_commit": "a" * 40,
                "manifest": "artifacts/releases/v17/release/model_manifest.json",
                "validation_report": "artifacts/releases/v17/release/validation_report.json",
                "triton_model_repository": "artifacts/releases/v17/triton/model_repository",
                "serving_artifacts_root": str(artifacts_root),
                "dvc_stage": "package_triton",
            }
            args = SimpleNamespace(state_root=str(root), environment="production")

            with (
                patch(
                    "src.release_deployment.select_rollback_record",
                    return_value=(previous, previous_lock),
                ),
                patch("src.release_deployment.subprocess.run") as run,
                patch("src.release_deployment.deploy", return_value=previous) as deploy,
            ):
                result = rollback(args)

            self.assertEqual(result["release_id"], "model:v17")
            run.assert_not_called()
            self.assertEqual(args.source_repository_root, str(artifacts_root.parent))
            self.assertEqual(args.deployment_lock, str(previous_lock))
            deploy.assert_called_once_with(args, is_rollback=True)

    def test_legacy_dvc_fallback_restores_checkout_lock_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout_lock = root / "dvc.lock"
            checkout_lock.write_text("current-lock\n", encoding="utf-8")
            previous_lock = root / "previous.dvc.lock"
            previous_lock.write_text("historical-lock\n", encoding="utf-8")
            previous = {
                "release_id": "model:v8",
                "dvc_stage": "package_triton",
            }
            args = SimpleNamespace(state_root=str(root), environment="production")

            with (
                patch("src.release_deployment.ROOT", root),
                patch(
                    "src.release_deployment.select_rollback_record",
                    return_value=(previous, previous_lock),
                ),
                patch(
                    "src.release_deployment.subprocess.run",
                    side_effect=subprocess.CalledProcessError(1, "dvc pull"),
                ),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    rollback(args)

            self.assertEqual(
                checkout_lock.read_text(encoding="utf-8"),
                "current-lock\n",
            )

    def test_failed_deployment_rolls_back_to_current_release(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_root = Path(directory)
            current = {"release_id": "model:v1", "image": "api:aaa-model-v1"}
            candidate = {"release_id": "model:v2", "image": "api:bbb-model-v2"}
            write_deployment_state(state_root, "production", current)
            write_pending_state(state_root, "production", candidate)
            selected, lock = select_rollback_record(state_root, "production")
            self.assertEqual(selected, current)
            self.assertEqual(lock, state_root / "production/current.dvc.lock")

    def test_release_alignment_requires_runtime_qdrant_and_registry_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_root = Path(directory)
            production = state_root / "production"
            production.mkdir()
            (production / "current.json").write_text(
                json.dumps(
                    {
                        "release_id": "model:v3",
                        "qdrant_collection": "collection-v3",
                        "qdrant_alias": "active",
                        "triton_model_name": "reid_embedding",
                        "triton_model_version": "3",
                    }
                ),
                encoding="utf-8",
            )
            responses = {
                "/ready": {"status": "ready"},
                "/model-info": {
                    "release_id": "model:v3",
                    "qdrant_collection": "collection-v3",
                    "model_name": "reid_embedding",
                    "model_version": "3",
                },
            }
            with (
                patch("src.release_deployment.api_json", side_effect=lambda _, endpoint: responses[endpoint]),
                patch("src.release_deployment.QdrantReleaseIndex") as qdrant_type,
                patch("src.release_deployment.registry_alias_release", return_value="model:v3"),
            ):
                qdrant_type.return_value.alias_target.return_value = "collection-v3"
                report = verify_release_alignment(
                    state_root,
                    "production",
                    "http://api",
                    "http://qdrant",
                    tracking_uri="http://mlflow",
                )

            self.assertEqual(report["status"], "SYNCHRONIZED")
            self.assertEqual(report["registry_release"], "model:v3")

    def test_release_alignment_rejects_registry_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_root = Path(directory)
            production = state_root / "production"
            production.mkdir()
            (production / "current.json").write_text(
                json.dumps(
                    {
                        "release_id": "model:v3",
                        "qdrant_collection": "collection-v3",
                        "qdrant_alias": "active",
                        "triton_model_name": "reid_embedding",
                        "triton_model_version": "3",
                    }
                ),
                encoding="utf-8",
            )
            responses = {
                "/ready": {"status": "ready"},
                "/model-info": {
                    "release_id": "model:v3",
                    "qdrant_collection": "collection-v3",
                    "model_name": "reid_embedding",
                    "model_version": "3",
                },
            }
            with (
                patch("src.release_deployment.api_json", side_effect=lambda _, endpoint: responses[endpoint]),
                patch("src.release_deployment.QdrantReleaseIndex") as qdrant_type,
                patch("src.release_deployment.registry_alias_release", return_value="model:v2"),
            ):
                qdrant_type.return_value.alias_target.return_value = "collection-v3"
                with self.assertRaisesRegex(ReleaseError, "MLflow alias champion"):
                    verify_release_alignment(
                        state_root,
                        "production",
                        "http://api",
                        "http://qdrant",
                        tracking_uri="http://mlflow",
                    )

    def test_runtime_snapshot_accepts_validated_local_bootstrap_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release_dir = root / "artifacts/pipeline/model-v1/release"
            release_dir.mkdir(parents=True)
            report, manifest = self.make_candidate(release_dir)
            report.rename(release_dir / "validation_report.json")
            manifest.rename(release_dir / "model_manifest.json")
            triton = root / "artifacts/pipeline/model-v1/triton/model_repository"
            triton.mkdir(parents=True)
            model_info = {
                "release_id": "market1501-vit-bnneck:v1",
                "git_commit": "a" * 40,
                "model_name": "reid_embedding",
                "model_version": "1",
            }
            inspected = {
                "Config": {
                    "Image": "person-reid/inference-api:bootstrap-v1",
                    "Env": [
                        "MODEL_MANIFEST_PATH=artifacts/pipeline/model-v1/release/model_manifest.json",
                        "API_TRITON_MODEL_REPOSITORY=artifacts/pipeline/model-v1/triton/model_repository",
                    ],
                }
            }
            with patch("src.release_deployment.ROOT", root):
                record = runtime_snapshot_record("production", model_info, inspected)

            self.assertEqual(record["release_id"], "market1501-vit-bnneck:v1")
            self.assertEqual(record["dvc_stage"], "package_triton")
            self.assertTrue(record["runtime_snapshot"])
            self.assertTrue(record["local_image"])


if __name__ == "__main__":
    unittest.main()

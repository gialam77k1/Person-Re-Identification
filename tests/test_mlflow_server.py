from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).parents[1] / "docker/mlflow/start_mlflow_server.py"
SPEC = importlib.util.spec_from_file_location("start_mlflow_server", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class MlflowServerTest(unittest.TestCase):
    def test_browser_and_compose_hosts_reach_fastapi_workers(self) -> None:
        environment = {
            "POSTGRES_USER": "mlflow",
            "POSTGRES_PASSWORD": "secret",
            "POSTGRES_DB": "mlflow",
            "MLFLOW_ARTIFACT_BUCKET": "artifacts",
        }
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(os, "execvp") as execvp,
        ):
            MODULE.main()

            allowed_hosts = os.environ["MLFLOW_SERVER_ALLOWED_HOSTS"].split(",")

        self.assertIn("localhost:5000", allowed_hosts)
        self.assertIn("127.0.0.1:5000", allowed_hosts)
        self.assertIn("mlflow:5000", allowed_hosts)
        self.assertIn("reid-mlflow:5000", allowed_hosts)
        command = execvp.call_args.args[1]
        self.assertEqual(
            command[command.index("--allowed-hosts") + 1],
            ",".join(allowed_hosts),
        )


if __name__ == "__main__":
    unittest.main()

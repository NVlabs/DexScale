"""Use DexScaleServer's managed scripts to supervise a learner on an admitted node."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import timedelta
from typing import Any

from torch.distributed import TCPStore  # pyright: ignore[reportPrivateImportUsage]

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.elastic.worker import LearnerConnection, job_store
from dex_scale.orchestration.types import LearnerInfo, ProcessStatus
from dex_scale.utils.env_info_sharing import EnvInfoSharing


class RemoteLearnerManager:
    """The node runs the existing LearnerManager; only supervision crosses hosts."""

    def __init__(self, server: str, settings: dict[str, Any]) -> None:
        self.client = DexScaleClient(server, timeout=5)
        self.settings = dict(settings)
        self.buffer_name = settings["buffer_name"]
        connection = LearnerConnection(**settings["elastic_connection"])
        self.worker_id = connection.worker_id
        self.script_name = f"{connection.run_id}_{connection.worker_id}"
        self.environment = EnvInfoSharing.try_load_env_info(connection.env_info_name)
        if self.environment is None:
            raise RuntimeError("The running job has not published its environment declarations")
        # The remote node's collectors are checked against what the cohort seeded from, not reconciled anew.
        self.metadata_seal = EnvInfoSharing.load_seal(connection.env_info_name)
        if self.metadata_seal is None:
            raise RuntimeError("The running job's learner has not sealed its collectors' env extras")
        self.settings["elastic_connection"] = {
            **settings["elastic_connection"],
            "env_info_name": f"{EnvInfoSharing.job_env_info_name(self.buffer_name, connection.run_id)}_environment",
        }
        self.control = job_store(
            TCPStore(
                connection.host,
                connection.port,
                is_master=False,
                timeout=timedelta(seconds=connection.timeout),
            ),
            connection.run_id,
        )
        self.info = LearnerInfo(
            gpu=settings["learner_gpus"][0], buffer_name=self.buffer_name, policy_name=f"{self.buffer_name}_policy"
        )
        self._script_status: dict[str, Any] | None = None
        self._checked_at = 0.0

    def start(self, output_callback: Callable | None = None) -> bool:
        response = self.client.run_script(
            "dex_scale.runners.elastic_learner",
            name=self.script_name,
            args=["--settings", json.dumps(self.settings), "--environment", json.dumps(self.environment),
                  "--metadata_seal", json.dumps(asdict(self.metadata_seal))],
        )
        process = response.get("process", response)
        if response.get("status") == "error" or process.get("name") != self.script_name:
            raise RuntimeError(f"Remote learner submission was not acknowledged: {response}")
        self.info.pid = process["pid"]
        self.info.status = ProcessStatus.STARTING
        return True

    def _process(self) -> dict[str, Any] | None:
        key = f"process/{self.worker_id}"
        return json.loads(self.control.get(key)) if self.control.check([key]) else None

    @staticmethod
    def _forgotten(response: dict[str, Any]) -> bool:
        """DexScaleServer answers a name it no longer supervises with an error envelope."""
        if response.get("status") != "error":
            return False
        return ("script" in response and response["script"] is None) or "not found" in str(
            response.get("message", "")
        ).lower()

    def _script(self) -> dict[str, Any]:
        if self._script_status is None or (
            self._script_status["running"] and time.monotonic() - self._checked_at >= 0.5
        ):
            try:
                response = self.client.script_status(self.script_name)
            except DexScaleClientError as error:
                if error.status_code != 404:
                    raise
                response = {"status": "error", "message": str(error), "script": None}
            script = response.get("script")
            if isinstance(script, dict) and type(script.get("running")) is bool:
                self._script_status = script
            elif self._forgotten(response):
                # A missing helper is no longer supervised; child exit is checked separately.
                self._script_status = {"running": False, "vanished": True}
            else:
                raise RuntimeError(f"Remote learner supervision is unavailable: {response}")
            self._checked_at = time.monotonic()
        return self._script_status

    def get_info(self) -> LearnerInfo:
        process = self._process()
        if process is not None:
            self.info.pid = process["pid"]
        return self.info

    def get_pid(self) -> int | None:
        return self.get_info().pid

    def set_status(self, status: ProcessStatus) -> None:
        self.info.status = status

    def is_alive(self) -> bool:
        process = self._process()
        return self._script()["running"] and (process is None or process["alive"])

    def get_exit_code(self) -> int | None:
        process = self._process()
        if process is not None and process["exit_code"] is not None:
            return process["exit_code"]
        return None if self._script()["running"] else 1

    def lifecycle_status(self) -> dict[str, Any]:
        process = self._process()
        if process is None:
            return {"state": "starting", "alive": self.is_alive(), "pid": self.get_pid(), "training_started": False}
        return process

    def request_experiment_stop(self) -> bool:
        self.control.set(f"request_stop/{self.worker_id}", "1")
        return True

    def wait_for_exit(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            helper_exited = not self._script()["running"]
            process = self._process()
            if helper_exited and process is not None and not process["alive"] and process["exit_code"] is not None:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def stop(self, sigint_timeout: float = 8.0, sigterm_timeout: float = 4.0) -> bool:
        try:
            self.control.set(f"stop/{self.worker_id}", json.dumps([sigint_timeout, sigterm_timeout]))
            if self.wait_for_exit(2 * sigint_timeout + sigterm_timeout + 3):
                return True
        except (DexScaleClientError, RuntimeError) as error:
            print(f"[Elastic] Cooperative stop failed on {self.client.server}; stopping its helper: {error}")
        try:
            try:
                response = self.client.stop_script(self.script_name)
            except DexScaleClientError as error:
                if error.status_code != 404:
                    raise
                self._script_status = {"running": False, "vanished": True}
            else:
                if response.get("status") != "success":
                    raise RuntimeError(f"Remote helper stop was not acknowledged: {response}")
                # DexScaleServer removes the script entry after acknowledging its exit.
                # The child record must independently confirm learner cleanup.
                self._script_status = {"running": False}
            return self.wait_for_exit(5.0)
        except (DexScaleClientError, RuntimeError) as error:
            print(f"[Elastic] Could not verify remote learner cleanup on {self.client.server}: {error}")
            return False

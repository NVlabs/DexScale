"""Server-owned launch transactions; client disconnects do not strand setup claims."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, JsonValue

from dex_scale.cluster.commands.launch import _validate_gpus
from dex_scale.cluster.commands.setup import fetch_asset_trees, run_setup
from dex_scale.cluster.config import ExperimentConfig

if TYPE_CHECKING:
    from dex_scale.server.server import DexScaleServer


class LaunchRequest(BaseModel):
    operation_id: UUID
    config: ExperimentConfig
    node_rank: int = Field(ge=0)
    run_name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")
    script_name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")
    args: list[str]
    env: dict[str, str] = {}
    skip_setup: bool = False
    boot_timeout: float = Field(default=600, ge=0, allow_inf_nan=False)


class LaunchRecord(BaseModel):
    operation_id: str
    digest: str
    instance: str
    run_name: str
    state: Literal["preparing", "submitted", "failed", "unknown"] = "preparing"
    message: str = "Launch is being prepared"
    http_status: int = 202
    process: dict[str, JsonValue] | None = None
    timings_s: dict[str, float] = {}

    def response(self) -> dict[str, JsonValue]:
        return {
            "status": "error" if self.http_status >= 400 else "success",
            "operation_id": self.operation_id,
            "run_name": self.run_name,
            "state": self.state,
            "message": self.message,
            "process": self.process,
            "timings_s": self.timings_s,
        }


class LaunchManager:
    """Serialize setup per server and journal acceptance before replying.

    An operation ID is never executed twice. After server death, an incomplete
    operation remains unknown rather than being replayed against live workers.
    The journal stores a request hash, not its environment or W&B credentials.
    """

    def __init__(self, server: DexScaleServer, port: int, *, directory: Path | None = None) -> None:
        self.server = server
        self.address = f"localhost:{port}"
        self.directory = directory or Path(f"/tmp/dex-scale-launches-{os.getuid()}/{port}")
        self._instance = uuid4().hex
        self._lock = threading.Lock()
        self._busy = False

    def _path(self, operation_id: UUID) -> Path:
        return self.directory / f"{operation_id.hex}.json"

    def _write(self, record: LaunchRecord) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self._path(UUID(record.operation_id))
        temporary = path.with_suffix(".tmp")
        temporary.write_text(record.model_dump_json())
        temporary.replace(path)

    def status(self, operation_id: UUID) -> LaunchRecord | None:
        path = self._path(operation_id)
        if not path.exists():
            return None
        record = LaunchRecord.model_validate_json(path.read_text())
        if record.instance != self._instance and record.state == "preparing":
            record.state = "unknown"
            record.http_status = 409
            record.message = "Server restarted during launch; inspect the job before submitting a new operation"
        return record

    def launch(self, request: LaunchRequest) -> tuple[dict[str, JsonValue], int]:
        digest = hashlib.sha256(request.model_dump_json(exclude={"config": {"hooks"}}).encode()).hexdigest()
        with self._lock:
            previous = self.status(request.operation_id)
            if previous is not None:
                if previous.digest != digest:
                    return {"status": "error", "message": "Operation ID already belongs to a different request"}, 409
                return previous.response(), previous.http_status
            if self._busy:
                return {"status": "error", "message": "Another launch is preparing on this server"}, 409
            for path in self.directory.glob("*.json"):
                if LaunchRecord.model_validate_json(path.read_text()).run_name == request.run_name:
                    return {
                        "status": "error",
                        "message": "Run name already has a launch operation; use its status",
                    }, 409
            record = LaunchRecord(
                operation_id=str(request.operation_id),
                digest=digest,
                instance=self._instance,
                run_name=request.run_name,
            )
            self._write(record)
            self._busy = True
        claimed = False
        submitting = False
        started = time.monotonic()
        try:
            node = request.config.get_per_node(request.node_rank)
            local_config = request.config.model_copy(update={"per_node": node})
            if not _validate_gpus(local_config, [self.address]):
                raise ValueError("GPU placement is invalid")
            record.timings_s["validation"] = time.monotonic() - started
            deadline = time.monotonic() + request.boot_timeout
            gpu_ids = sorted({int(gpu.rsplit(":", 1)[-1]) for gpu in node.rollout_gpus})
            while True:
                result = self.server.claim_workers(gpu_ids, request.run_name)
                unavailable = result["unavailable"]
                if not unavailable:
                    claimed = True
                    break
                if any(owner != "not_ready" for owner in unavailable.values()):
                    raise RuntimeError(f"Workers already claimed: {unavailable}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Workers still not ready: {unavailable}")
                time.sleep(min(remaining, 1.0))
            record.timings_s["claimed"] = time.monotonic() - started
            if not request.skip_setup:
                run_setup(local_config, [self.address], strict_paths=True)
            fetch_asset_trees(local_config, [self.address], request.run_name)
            record.timings_s["setup_complete"] = time.monotonic() - started
            submitting = True
            name = self.server.run_script(
                request.config.resolved_runner, args=request.args, name=request.script_name, env=request.env or None
            )
            if name != request.script_name:
                raise RuntimeError("Submission returned no matching process identity")
            record.process = self.server.get_script_status(name)
            if record.process is None:
                raise RuntimeError("Submitted process is not registered")
            record.state = "submitted"
            record.http_status = 200
            record.message = "Orchestrator started"
        except BaseException as exc:
            record.state = "unknown" if submitting else "failed"
            record.http_status = 500
            record.message = str(exc)
            from dex_scale.utils.event_journal import record_event
            record_event("launch_" + record.state, run=request.run_name, cause=str(exc))
            if claimed and not submitting:
                try:
                    self.server.release_workers(request.run_name)
                except Exception as cleanup_error:
                    record.state = "unknown"
                    record.message += f"; claim cleanup failed: {cleanup_error}"
            if not isinstance(exc, Exception):
                raise
        finally:
            record.timings_s["total"] = time.monotonic() - started
            try:
                self._write(record)
            finally:
                with self._lock:
                    self._busy = False
        return record.response(), record.http_status

"""Local lifecycle control for one node of a distributed learner.

The cluster command coordinates prepare, stop, start and complete across nodes.
This endpoint reserves one operation at a time; status never waits for training.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import socketserver
import struct
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dex_scale.cluster.config import DepsConfig
from dex_scale.elastic.topology import validate_learner_target
from dex_scale.utils.task_reload import validate_reload_modules

if TYPE_CHECKING:
    from dex_scale.orchestration.base_orchestrator import BaseOrchestrator

CONTROL_DIRECTORY = Path("/tmp/dex_scale_control")
_MAX_MESSAGE = 65536
PHASES = frozenset({"prepare", "stop", "start", "complete", "abort"})
# Collector admission shares the orchestrator's control channel; it never touches learner membership.
ROLLOUT_ACTIONS = frozenset({"rollout_add", "rollout_remove", "rollout_replace", "rollout_status", "rollout_operation"})
# Collector mutations are journaled by operation id: a client whose reply was lost (timeout, a refused
# connection while the server was busy) polls `rollout_operation` or re-sends the same id, and the
# mutation is not repeated after a lost reply.
_JOURNAL_LIMIT = 256


def validate_rollout_target(gpu: Any) -> None:
    if not isinstance(gpu, str) or not re.fullmatch(r"cuda:\d+", gpu):
        raise ValueError("gpu must be a device string like cuda:N")


def control_path(pid: int) -> Path:
    """The local endpoint of a managed orchestrator process."""
    if type(pid) is not int or pid < 1:
        raise ValueError("orchestrator PID must be a positive integer")
    return CONTROL_DIRECTORY / f"{pid}.sock"


def validate_command(action: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate wire fields before discovery or any lifecycle mutation."""
    if not isinstance(action, str) or action not in PHASES | {"status", "modify", "resize"} | ROLLOUT_ACTIONS:
        raise ValueError(f"unknown learner control action: {action!r}")
    if not isinstance(payload, dict):
        raise ValueError("learner control payload must be a JSON object")
    allowed = {"operation_id"} if action in PHASES else set()
    if action == "modify":
        allowed = {"operation_id", "experiment", "checkpoint", "restore_training_state", "generations", "wait_seconds"}
    if action == "prepare":
        allowed |= {"intent", "expected_generation", "checkpoint", "fresh_start", "learner_config"}
    if action == "resize":
        allowed = {"operation_id", "gpus", "expected_generation", "server", "shrink", "collectors", "task"}
    if action == "rollout_add":
        allowed = {"operation_id", "task", "gpu", "per_task_args", "wait_seconds", "server", "asset_trees"}
    if action == "rollout_remove":
        allowed = {"operation_id", "gpu", "worker_id", "server"}
    if action == "rollout_replace":
        allowed = {"operation_id", "gpu", "worker_id", "server", "reload_modules", "wait_seconds", "deps_config"}
    if action == "rollout_operation":
        allowed = {"operation_id"}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unknown learner control field(s): {sorted(unknown)}")
    if action in PHASES | {"modify", "resize", "rollout_add", "rollout_remove", "rollout_replace", "rollout_operation"}:
        operation = payload.get("operation_id")
        if not isinstance(operation, str) or not operation or len(operation) > 128:
            raise ValueError("operation_id must be a non-empty string of at most 128 characters")
        if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in operation):
            raise ValueError("operation_id must contain only letters, digits, hyphens and underscores")
    if action == "modify":
        wait = payload.get("wait_seconds", 120.)
        if type(wait) not in (int, float) or not math.isfinite(wait) or not 0 < wait <= 1800:
            raise ValueError("wait_seconds must be in (0, 1800]")
        if not isinstance(payload.get("experiment"), dict) or not isinstance(payload.get("generations"), dict):
            raise ValueError("modify requires resolved experiment and cohort generations")
        if type(payload.get("restore_training_state", False)) is not bool:
            raise ValueError("restore_training_state must be boolean")
        if payload.get("checkpoint") is not None and not isinstance(payload["checkpoint"], str):
            raise ValueError("checkpoint must be a path")
        if payload.get("restore_training_state") and not payload.get("checkpoint"):
            raise ValueError("restore_training_state requires checkpoint")
    if action == "resize":
        if "gpus" not in payload:
            raise ValueError("resize requires gpus: the learner GPUs to add or remove")
        validate_learner_target(payload.get("server"), payload["gpus"], payload.get("shrink", False))
        generation = payload.get("expected_generation")
        if not isinstance(generation, str) or not generation:
            raise ValueError("resize requires expected_generation from learner status")
        collectors = payload.get("collectors")
        if collectors is not None:
            if not isinstance(collectors, list) or not collectors:
                raise ValueError("collectors must be a nonempty list of cuda:N devices on the new node")
            for gpu in collectors:
                validate_rollout_target(gpu)
            if len(set(collectors)) != len(collectors):
                raise ValueError("collectors must not repeat a device")
            if payload.get("shrink"):
                raise ValueError("collectors are admitted with a node's first learner, not on shrink")
        task = payload.get("task")
        if task is not None and (not isinstance(task, str) or not task.strip() or "/" in task):
            raise ValueError("task must be a registered task name")
    if action in ("rollout_add", "rollout_remove", "rollout_replace") and payload.get("server") is not None:
        # A collector on another node of the job: that node's DexScaleServer address.
        validate_learner_target(payload["server"], [payload.get("gpu") or "cuda:0"])
    if action == "rollout_add":
        validate_rollout_target(payload.get("gpu"))
        task = payload.get("task")
        if not isinstance(task, str) or not task.strip() or "/" in task:
            raise ValueError("rollout_add requires task: a registered task name")
        extra = payload.get("per_task_args", [])
        if not isinstance(extra, list) or not all(isinstance(token, str) and token for token in extra):
            raise ValueError("per_task_args must be a list of non-empty override tokens")
        wait = payload.get("wait_seconds", 0)
        if type(wait) not in (int, float) or not math.isfinite(wait) or not 0 <= wait <= 1800:
            raise ValueError("wait_seconds must be in [0, 1800]")
        trees = payload.get("asset_trees", {})
        if not isinstance(trees, dict) or not all(
            isinstance(tree, str) and tree and isinstance(root, str) and root for tree, root in trees.items()
        ):
            raise ValueError("asset_trees must map tree names to pinned roots (ExperimentConfig.asset_trees)")
    if action in ("rollout_remove", "rollout_replace"):
        worker = payload.get("worker_id")
        if (payload.get("gpu") is None) == (worker is None):
            raise ValueError(f"{action} takes exactly one of gpu or worker_id")
        if worker is not None and (type(worker) is not int or worker <= 0):
            raise ValueError("worker_id must be a positive integer")
        if payload.get("gpu") is not None:
            validate_rollout_target(payload["gpu"])
    if action == "rollout_replace":
        if "deps_config" in payload:
            DepsConfig.model_validate(payload["deps_config"])
            if not payload.get("reload_modules"):
                raise ValueError("deps_config requires explicit reload_modules")
        if "reload_modules" in payload:
            validate_reload_modules(payload["reload_modules"])
        wait = payload.get("wait_seconds", 90.0)
        if type(wait) not in (int, float) or not math.isfinite(wait) or not 0 <= wait <= 1800:
            raise ValueError("wait_seconds must be in [0, 1800]")
    if action == "prepare":
        intent = payload.get("intent")
        if not isinstance(intent, str) or intent not in {"stop", "start", "restart"}:
            raise ValueError("intent must be 'stop', 'start' or 'restart'")
        generation = payload.get("expected_generation")
        if generation is not None and (not isinstance(generation, str) or not generation):
            raise ValueError("expected_generation must be a non-empty string or null")
        if intent == "stop":
            if {"checkpoint", "fresh_start", "learner_config"}.intersection(payload):
                raise ValueError("stop does not take checkpoint, fresh_start or learner_config")
        else:
            checkpoint = payload.get("checkpoint")
            fresh = payload.get("fresh_start", False)
            if type(fresh) is not bool:
                raise ValueError("fresh_start must be a boolean")
            if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint.strip()):
                raise ValueError("checkpoint must be a non-empty path or null")
            if (checkpoint is not None) == fresh:
                raise ValueError("start/restart requires either checkpoint or fresh_start=true")
            config = payload.get("learner_config")
            if config is not None and (not isinstance(config, str) or not config.strip()):
                raise ValueError("learner_config must be a non-empty path or null")
    return dict(payload)


def request_control(pid: int, action: str, *, timeout: float = 1000.0, **payload: Any) -> dict[str, Any]:
    """Send once to a live managed process; a timeout does not cancel its work."""
    data = {"action": action, **validate_command(action, payload)}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(control_path(pid)))
        peer_pid, _, _ = struct.unpack("3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if peer_pid != pid:
            raise RuntimeError(f"control endpoint PID {peer_pid} does not match managed PID {pid}")
        client.sendall(json.dumps(data).encode() + b"\n")
        with client.makefile("rb") as stream:
            reply = stream.readline(_MAX_MESSAGE + 1)
        if not reply.endswith(b"\n") or len(reply) > _MAX_MESSAGE:
            raise RuntimeError("incomplete or oversized orchestrator control reply")
        result = json.loads(reply)
        if not isinstance(result, dict) or type(result.get("ok")) is not bool:
            raise RuntimeError("invalid orchestrator control reply")
        return result


@dataclass(frozen=True)
class _Operation:
    id: str
    intent: str
    phase: str
    checkpoint: str | None
    fresh_start: bool
    learner_config: str | None
    config_digest: str | None
    was_monitor_paused: bool


class LearnerControl:
    """Serve lifecycle commands while the orchestrator monitors its rollouts."""

    def __init__(self, orchestrator: BaseOrchestrator) -> None:
        self.orchestrator = orchestrator
        self._operation: _Operation | None = None
        self._last_resize: dict[str, str] | None = None
        self._active_command: str | None = None
        self._mutation = threading.Lock()
        self._journal: dict[str, dict[str, Any]] = {}
        self._journal_lock = threading.Lock()
        self._server: socketserver.ThreadingUnixStreamServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Bind a private local socket; remote access goes through DexScaleServer."""
        if self._server is not None:
            raise RuntimeError("orchestrator control is already running")
        path = control_path(os.getpid())
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        controller = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                self.request.settimeout(5.0)
                try:
                    raw = self.rfile.readline(_MAX_MESSAGE + 1)
                    if not raw:
                        return
                    if len(raw) > _MAX_MESSAGE or not raw.endswith(b"\n"):
                        raise ValueError("incomplete or oversized learner control request")
                    message = json.loads(raw)
                    if not isinstance(message, dict) or "action" not in message:
                        raise ValueError("learner control request requires action")
                    action = message.pop("action")
                    result = controller.execute(action, validate_command(action, message))
                except (ValueError, TypeError) as error:
                    result = {"ok": False, "status_code": 400, "error": str(error)}
                except Exception as error:
                    result = {"ok": False, "status_code": 500, "error": str(error)}
                try:
                    self.wfile.write(json.dumps(result).encode() + b"\n")
                except OSError:
                    # A timed-out caller can query status; never repeat a mutation.
                    pass

        server = socketserver.ThreadingUnixStreamServer(str(path), Handler)
        server.daemon_threads = True
        server.block_on_close = False
        path.chmod(0o600)
        self._server = server
        self._thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.1), daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop accepting requests; final shutdown cancels readiness waits."""
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        control_path(os.getpid()).unlink(missing_ok=True)
        self._server = self._thread = None

    def status(self) -> dict[str, Any]:
        status = self.orchestrator.learner_status()
        operation = self._operation
        status["operation"] = (
            self._last_resize
            if operation is None
            else {key: value for key, value in asdict(operation).items()
                  if key in {"id", "intent", "phase", "config_digest"}}
        )
        status["active_command"] = self._active_command
        return status

    def _journal_reply(self, record: dict[str, Any]) -> dict[str, Any]:
        """The outcome a caller gets for an operation id it already sent (or polls)."""
        operation = {k: record[k] for k in ("id", "action", "phase", "started", "finished")}
        if record["phase"] == "running":
            return {"ok": True, "operation": operation, "learner": self.status()}
        if record["phase"] == "complete":
            return {"ok": True, "operation": operation, "learner": self.status(), "rollout": record["rollout"],
                    "rollouts": self.orchestrator.rollout_status()}
        return {"ok": False, "operation": operation, "status_code": record["status_code"], "error": record["error"],
                "learner": self.status()}

    def _journal_open(self, operation_id: str, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        record = {"id": operation_id, "action": action, "phase": "running", "started": time.time(), "finished": None,
                  "payload": json.dumps(payload, sort_keys=True)}
        with self._journal_lock:
            self._journal[operation_id] = record
            while len(self._journal) > _JOURNAL_LIMIT:
                oldest = min(self._journal, key=lambda k: self._journal[k]["started"])
                if self._journal[oldest]["phase"] == "running":
                    break
                del self._journal[oldest]
        return record

    def _journal_close(self, record: dict[str, Any], **outcome: Any) -> None:
        with self._journal_lock:
            record.update(outcome, finished=time.time())

    def _known_rollout_operation(self, action: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        with self._journal_lock:
            record = self._journal.get(payload["operation_id"])
            if record is None:
                return None
            record = dict(record)
        if action != "rollout_operation" and (
            action != record["action"] or json.dumps(payload, sort_keys=True) != record["payload"]
        ):
            return {"ok": False, "status_code": 409, "error": "operation_id already belongs to a different command"}
        return self._journal_reply(record)

    def execute(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one cohort phase. A reservation survives between phase requests."""
        if action == "status":
            return {"ok": True, "learner": self.status()}
        if action == "rollout_status":
            return {"ok": True, "learner": self.status(), "rollouts": self.orchestrator.rollout_status()}
        journal_record = None
        if action in ("rollout_add", "rollout_remove", "rollout_replace", "rollout_operation"):
            known = self._known_rollout_operation(action, payload)
            if known is not None:
                return known
            if action == "rollout_operation":
                return {"ok": False, "status_code": 404, "error": "unknown or expired rollout operation id; do not automatically resubmit"}
        if not self._mutation.acquire(blocking=False):
            return {"ok": False, "status_code": 409, "error": "a learner command is still running",
                    "active_command": self._active_command}
        self._active_command = action
        try:
            if action in ("rollout_add", "rollout_remove", "rollout_replace"):
                known = self._known_rollout_operation(action, payload)
                if known is not None:
                    return known
                journal_record = self._journal_open(payload["operation_id"], action, payload)
            if action == "modify":
                if self._operation is not None:
                    raise RuntimeError("a learner lifecycle operation is reserved")
                result = self.orchestrator.modify_learner(payload)
                return {"ok": True, "learner": {**self.status(), "modification": result}}
            if action in ROLLOUT_ACTIONS:
                if self._operation is not None:
                    raise RuntimeError("a learner lifecycle operation is reserved")
                if action == "rollout_add":
                    rollout = self.orchestrator.add_rollout(
                        payload["task"], payload["gpu"], per_task_args=payload.get("per_task_args"),
                        wait_seconds=float(payload.get("wait_seconds", 0)), server=payload.get("server"),
                        asset_trees=payload.get("asset_trees"),
                    )
                elif action == "rollout_replace":
                    rollout = self.orchestrator.replace_rollout(
                        gpu=payload.get("gpu"), worker_id=payload.get("worker_id"), server=payload.get("server"),
                        reload_modules=payload.get("reload_modules"),
                        deps_config=payload.get("deps_config"), wait_seconds=float(payload.get("wait_seconds", 90)),
                    )
                else:
                    rollout = self.orchestrator.remove_rollout(
                        gpu=payload.get("gpu"), worker_id=payload.get("worker_id"), server=payload.get("server"))
                self._journal_close(journal_record, phase="complete", rollout=rollout)
                return self._journal_reply(journal_record)
            self._apply_phase(action, payload)
            self._active_command = None
            return {"ok": True, "learner": self.status()}
        except (ValueError, FileNotFoundError) as error:
            self._active_command = None
            return self._failed(journal_record, 400, str(error))
        except RuntimeError as error:
            self._active_command = None
            return self._failed(journal_record, 409, str(error))
        except Exception as error:  # noqa: BLE001 - the HTTP caller needs the cause, not a bare 500
            logging.getLogger(__name__).exception("learner %s failed", action)
            return self._failed(journal_record, 500, f"{type(error).__name__}: {error}")
        finally:
            self._active_command = None
            self._mutation.release()

    def _failed(self, record: dict[str, Any] | None, status_code: int, error: str) -> dict[str, Any]:
        if record is not None:
            self._journal_close(record, phase="failed", status_code=status_code, error=error)
        return {"ok": False, "status_code": status_code, "error": error, "learner": self.status()}

    def _apply_phase(self, action: str, payload: dict[str, Any]) -> None:
        owner = self.orchestrator
        operation = self._operation
        if action == "resize":
            if operation is not None:
                raise RuntimeError("A learner lifecycle operation is reserved")
            if payload["expected_generation"] != owner.learner_status()["generation"]:
                raise RuntimeError("Learner membership changed; query status before resizing")
            if self._last_resize is not None and self._last_resize["id"] == payload["operation_id"]:
                raise RuntimeError("This resize operation was already attempted; query status for its outcome")
            self._last_resize = {"id": payload["operation_id"], "intent": "resize", "phase": "running"}
            try:
                owner.resize(gpus=payload["gpus"], server=payload.get("server"), shrink=payload.get("shrink", False),
                             collectors=payload.get("collectors"), task=payload.get("task"))
            except BaseException:
                self._last_resize["phase"] = "failed"
                raise
            self._last_resize["phase"] = "complete"
            return
        if action == "prepare":
            if operation is not None:
                raise RuntimeError(f"learner operation {operation.id} is reserved; complete or abort it first")
            expected = payload.get("expected_generation")
            if expected is not None and expected != owner.learner_status()["generation"]:
                raise RuntimeError("learner generation changed; query status before retrying")
            checkpoint, fresh = payload.get("checkpoint"), payload.get("fresh_start", False)
            config = payload.get("learner_config")
            was_monitor_paused, config_digest = owner.prepare_learner_change(
                intent=payload["intent"], checkpoint=checkpoint, fresh_start=fresh, learner_config=config
            )
            self._operation = _Operation(
                payload["operation_id"], payload["intent"], "prepared", checkpoint, fresh,
                config, config_digest, was_monitor_paused
            )
            return
        if operation is None or operation.id != payload["operation_id"]:
            raise RuntimeError("learner operation does not match this node's reservation")
        if action == "abort":
            if operation.phase == "prepared":
                # The previous learner may finish naturally during preparation.
                # Release the reservation even then, leaving its rollouts waiting.
                learner = owner.learner_status()
                resume = (not operation.was_monitor_paused and learner["learner_alive"]
                          and learner["state"] == "ready")
                owner.finish_learner_change(resume=resume, abort=True)
            elif operation.phase != "stopped":
                # Other nodes may have failed to start. Stop this replacement
                # too before releasing the cohort's reservation for a retry.
                if not owner.stop_learner() or owner.learner_status()["state"] != "waiting":
                    raise RuntimeError("cannot abort until the learner confirms a clean client drain")
            self._operation = None
            return
        if action == "stop":
            if operation.phase != "prepared" or operation.intent not in {"stop", "restart"}:
                raise RuntimeError("stop requires a prepared stop or restart operation")
            self._operation = replace(operation, phase="stopping")
            try:
                if not owner.stop_learner() or owner.learner_status()["state"] != "waiting":
                    raise RuntimeError("learner did not confirm a clean client drain")
            except BaseException:
                self._operation = replace(operation, phase="failed")
                raise
            self._operation = replace(operation, phase="stopped")
            return
        if action == "start":
            prepared_start = operation.intent == "start" and operation.phase == "prepared"
            stopped_restart = operation.intent == "restart" and operation.phase == "stopped"
            if not (prepared_start or stopped_restart):
                raise RuntimeError("start requires a prepared start or stopped restart operation")
            self._operation = replace(operation, phase="starting")
            try:
                if not owner.start_replacement_learner(
                    checkpoint=operation.checkpoint, fresh_start=operation.fresh_start,
                    learner_config=operation.learner_config,
                    expected_learner_config_digest=operation.config_digest
                ):
                    raise RuntimeError("replacement learner did not become ready; rollouts remain waiting")
            except BaseException:
                self._operation = replace(operation, phase="failed")
                raise
            self._operation = replace(operation, phase="ready")
            return
        if action == "complete":
            required = "stopped" if operation.intent == "stop" else "ready"
            if operation.phase != required:
                raise RuntimeError(f"complete requires phase {required!r}")
            owner.finish_learner_change(resume=operation.intent != "stop")
            self._operation = None
            return
        raise ValueError(f"unknown learner phase: {action!r}")

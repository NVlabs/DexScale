"""Route learner controls to this server's live orchestrator subprocesses."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dex_scale.orchestration.control import control_path, request_control, validate_command
from dex_scale.utils.paths import project_root
from dex_scale.utils.run_names import script_run_name

if TYPE_CHECKING:
    from dex_scale.server.server import DexScaleServer


class LearnerControlError(RuntimeError):
    """A control request failed with an operator-facing HTTP status."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def validate_request(action: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the complete request before resolving or changing any process."""
    command = dict(payload)
    timeout = command.pop("timeout_seconds", 1000)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 1800:
        raise ValueError("timeout_seconds must be a finite number greater than 0 and at most 1800")
    return {"timeout": float(timeout), **validate_command(action, command)}


def _request(pid: int, action: str, **options: Any) -> dict[str, Any]:
    try:
        result = request_control(pid, action, **options)
    except TimeoutError as exc:
        raise LearnerControlError(
            f"Learner control for orchestrator PID {pid} timed out; check its status before retrying: {exc}",
            504,
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise LearnerControlError(f"Learner control for orchestrator PID {pid} is unavailable: {exc}", 503) from exc
    if not result["ok"]:
        raise LearnerControlError(result["error"], result["status_code"])
    return {key: value for key, value in result.items() if key != "ok"}


def control_learner(dex_server: DexScaleServer, name: str, action: str, **options: Any) -> dict[str, Any]:
    """Resolve an exact experiment, run or managed-script name and dispatch.

    Only live processes tracked by DexScaleServer are considered. A process must also
    answer through its own local control socket; a stale log or caller-provided
    PID cannot select an unrelated process.
    """
    matches = []
    for script in dex_server.list_scripts():
        if not script["running"] or not control_path(script["pid"]).exists():
            continue
        learner = _request(script["pid"], "status", timeout=2.0)["learner"]
        if name in (script["name"], learner["experiment_name"], learner["run_name"]):
            matches.append((script, learner))
    if not matches:
        raise LearnerControlError(f"No live managed experiment named {name!r} has learner controls", 404)
    if len(matches) != 1:
        names = [learner["run_name"] for _, learner in matches]
        raise LearnerControlError(f"Experiment {name!r} is ambiguous; select a unique run: {names}", 409)
    script, learner = matches[0]
    current = dex_server.get_script_status(script["name"])
    if current is None or not current["running"] or current["pid"] != script["pid"]:
        raise LearnerControlError("The managed orchestrator changed while resolving the request; retry status", 409)
    if action == "status":
        return {"learner": learner}
    return _request(script["pid"], action, **options)


def startup_status(dex_server: DexScaleServer, name: str) -> dict[str, Any]:
    """Report first-update confirmation for one exact managed orchestrator."""
    script = dex_server.get_script_status(name)
    if script is None:
        raise LearnerControlError(f"No managed script named {name!r}", 404)
    if script["running"]:
        learner = _request(script["pid"], "status", timeout=2.0)["learner"]
        if "training_started" not in learner:
            raise LearnerControlError("Orchestrator lacks startup confirmation; restart it with current dex-scale", 409)
        if learner.get("error"):
            return {"state": "failed", "error": learner["error"]}
        code = learner["learner_exit_code"]
        if learner["learner_pid"] is not None and code is not None and (code != 0 or not learner["training_started"]):
            return {"state": "failed", "error": f"Learner exited {code}; inspect dex_scale logs {name}"}
        return {"state": "training" if learner["training_started"] else "starting"}

    # A short job may finish between polls. Its final state preserves the
    # generation-scoped progress; an exited parent by itself proves no training.
    run_name = script_run_name(name)
    state: dict[str, Any] = {}
    if Path(run_name).name == run_name:
        path = project_root() / "logs" / "experiments" / run_name / "orchestrator.json"
        try:
            candidate = json.loads(path.read_text())
            if candidate.get("pid") == script["pid"] and candidate.get("name") == name:
                state = candidate
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    if script["return_code"] == 0 and state.get("learner", {}).get("training_started"):
        return {"state": "training"}
    return {"state": "failed", "error": script.get("error") or state.get("error")
            or f"Orchestrator exited {script['return_code']} without confirming a successful update"}

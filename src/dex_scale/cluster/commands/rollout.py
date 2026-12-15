"""Admit, remove and list collectors of a running job through its orchestrator."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Literal

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.commands.learner import _error_details, _print_error, _read_status
from dex_scale.utils.collector_deps import load_deps_config

RolloutAction = Literal["add", "remove", "replace", "status", "operation"]
# Answers that leave the outcome unknown: the orchestrator may have applied the mutation and lost the reply.
_UNCERTAIN_STATUS = (None, 502, 503, 504)


def _print_rollouts(rollouts: list[dict[str, Any]]) -> None:
    if not rollouts:
        print("No collectors.")
        return
    print(f"{'IDX':>3}  {'GPU':8s} {'STATUS':10s} {'RESTARTS':>8s}  {'WORKER':>7s}  TASK")
    for r in sorted(rollouts, key=lambda r: r["rollout_idx"]):
        print(
            f"{r['rollout_idx']:>3}  {r['gpu']:8s} {r['status']:10s} {r.get('restart_count', 0):>8}  "
            f"{r['worker_id']:>7}  {r['task']}"
        )


def _resolve_operation(client: DexScaleClient, run_name: str, payload: dict[str, Any], deadline: float,
                       *, first: dict[str, Any] | None = None, poll_seconds: float = 5.0) -> dict[str, Any] | DexScaleClientError:
    """Poll the orchestrator's journal for a mutation whose reply was lost or still running.

    Query only: an expired journal or restarted orchestrator cannot prove that the
    original mutation was never applied. Never replay a mutation to resolve uncertainty.
    """
    last: DexScaleClientError | None = None
    response = first
    while True:
        if response is not None and response.get("rollout") is not None:
            return response
        if response is not None and (response.get("operation") or {}).get("phase") == "failed":
            return DexScaleClientError(response.get("error", "operation failed"), client.server, response.get("status_code"))
        if time.monotonic() >= deadline:
            return last or DexScaleClientError(f"operation {payload['operation_id']} still running at the deadline", client.server, 504)
        time.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                continue
            response = client.learner_control(
                run_name, "rollout_operation", {"operation_id": payload["operation_id"]},
                timeout_seconds=min(15.0, remaining),
            )
            last = None
        except DexScaleClientError as error:
            if error.status_code not in _UNCERTAIN_STATUS:
                return error  # Unknown/expired journal entries do not establish non-acceptance.
            last, response = error, None


def run_rollout(
    action: RolloutAction,
    name: str,
    servers: list[str],
    *,
    gpu: str | None = None,
    task: str | None = None,
    per_task_args: list[str] | None = None,
    asset_trees: dict[str, str] | None = None,
    worker_id: int | None = None,
    reload_modules: list[str] | None = None,
    config_path: str | None = None,
    wait_seconds: float = 90.0,
    json_output: bool = False,
    timeout_seconds: float = 120.0,
    server: str | None = None,
    operation_id: str | None = None,
) -> int:
    """``--servers`` names the job's coordinator node; ``--server`` places the collector on another
    node of the job (one that runs a learner of it), where it writes into that node's allocation."""
    if action not in ("add", "remove", "replace", "status", "operation"):
        raise ValueError(f"Unknown rollout action: {action!r}")
    deps = None
    if config_path is not None:
        if action != "replace" or not reload_modules:
            raise ValueError("--config requires rollout replace with explicit --reload_modules")
        deps = load_deps_config(config_path).model_dump(mode="json")
    if action == "operation" and not operation_id:
        raise ValueError("rollout operation requires operation_id")
    if not servers:
        return _print_error("No servers found; pass --servers host:port.", json_output)
    matches: list[tuple[DexScaleClient, dict[str, Any]]] = []
    errors = []
    for address in dict.fromkeys(servers):
        client = DexScaleClient(address)
        try:
            learner = _read_status(client.learner_status(name), address, name)
        except DexScaleClientError as error:
            if error.status_code != 404:
                errors.append(_error_details(error))
        else:
            matches.append((client, learner))
    if errors:
        return _print_error("Could not resolve the job on every selected server; no changes made.", json_output, errors)
    if not matches:
        return _print_error(f"No active experiment or run exactly named {name!r} was found.", json_output)
    if len(matches) != 1:
        return _print_error(
            "The job runs on several of the selected servers; collectors are node-local, "
            "so name the one node with --servers. No changes made.",
            json_output,
        )
    client, status = matches[0]
    # A finished resize stays in `operation` as a record (phase complete/failed); only a live
    # reservation blocks collector changes, and the orchestrator re-checks that itself (409).
    operation = status.get("operation")
    reserved = operation is not None and operation.get("phase") not in ("complete", "failed")
    if action in ("add", "remove", "replace") and (not status["learner_alive"] or status["state"] != "ready" or reserved):
        return _print_error(
            "The learner must be ready with no reserved lifecycle operation. No changes made.", json_output
        )

    payload: dict[str, Any] = {}
    if action == "operation":
        payload = {"operation_id": operation_id}
    else:
        operation_id = None
    if action == "add":
        operation_id = uuid.uuid4().hex
        payload = {"operation_id": operation_id, "task": task, "gpu": gpu, "wait_seconds": wait_seconds}
        if per_task_args is not None:
            payload["per_task_args"] = list(per_task_args)
        if asset_trees:
            payload["asset_trees"] = dict(asset_trees)
        if server is not None:
            payload["server"] = server
        timeout_seconds = max(timeout_seconds, wait_seconds + 30.0)
    elif action in ("remove", "replace"):
        operation_id = uuid.uuid4().hex
        payload = {"operation_id": operation_id}
        if worker_id is not None:
            payload["worker_id"] = worker_id
        else:
            payload["gpu"] = gpu
        if server is not None:
            payload["server"] = server
    if action == "replace":
        if deps is not None:
            payload["deps_config"] = deps
        payload["wait_seconds"] = wait_seconds
        if reload_modules is not None:
            payload["reload_modules"] = list(reload_modules)
        timeout_seconds = max(timeout_seconds, wait_seconds + 60.0)
    deadline = time.monotonic() + timeout_seconds
    try:
        response = client.learner_control(
            status["run_name"], f"rollout_{action}", payload, timeout_seconds=timeout_seconds
        )
    except DexScaleClientError as error:
        if action in ("add", "remove", "replace") and error.status_code in _UNCERTAIN_STATUS:
            # The reply was lost, not the request: the orchestrator journals it by id, so poll the outcome. The
            # first call may have consumed the whole timeout (a removal under the monitor lock ran >120 s live), so
            # the poll gets its own budget instead of inheriting an already-expired deadline.
            deadline = time.monotonic() + max(60.0, timeout_seconds)
            response = _resolve_operation(client, status["run_name"], payload, deadline)
            error = response if isinstance(response, DexScaleClientError) else None
        if error is not None:
            verb = {"add": "admission", "remove": "removal", "replace": "replacement", "status": "status", "operation": "operation"}[action]
            return _print_error(
                f"Collector {verb} failed; query `rollout operation --operation_id {operation_id}` or `rollout status` before retrying.",
                json_output,
                [_error_details(error)],
                operation_id,
            )
    if action in ("add", "remove", "replace") and response.get("rollout") is None:
        # Journaled but still running when we last asked.
        response = _resolve_operation(client, status["run_name"], payload, deadline, first=response)
        if isinstance(response, DexScaleClientError):
            return _print_error("Collector operation still running or unreadable; query `rollout operation` later.",
                                json_output, [_error_details(response)], operation_id)
    rollouts = response.get("rollouts", [])
    if json_output:
        print(
            json.dumps(
                {
                    "status": "success",
                    "server": client.server,
                    "run_name": status["run_name"],
                    "operation_id": operation_id,
                    "operation": response.get("operation"),
                    "rollout": response.get("rollout"),
                    "rollouts": rollouts,
                }
            )
        )
        return 0
    if action == "operation":
        op = response.get("operation") or {}
        print(f"Operation {op.get('id')} {op.get('action')}: {op.get('phase')}")
        if response.get("rollout") is None:
            print(f"{status['run_name']} @ {client.server}")
            return 0
    if action in ("add", "operation") and (response.get("operation") or {}).get("action", "rollout_add") == "rollout_add":
        r = response["rollout"]
        print(
            f"Admitted collector idx={r['rollout_idx']} task={r['task']} on {r['gpu']} "
            f"(worker {r['worker_id']}) at {client.server}"
        )
    elif action == "replace" or (action == "operation" and
                                  (response.get("operation") or {}).get("action") == "rollout_replace"):
        r = response["rollout"]
        print(f"Replacement collector idx={r['rollout_idx']} task={r['task']} on {r['gpu']} "
              f"(worker {r['worker_id']}): {r['status']}; replay retained")
    elif action == "remove":
        r = response["rollout"]
        print(f"Removed collector idx={r['rollout_idx']} task={r['task']} on {r['gpu']} (worker {r['worker_id']})")
    print(f"{status['run_name']} @ {client.server}")
    _print_rollouts(rollouts)
    return 0

"""Operator controls for an experiment's learner, separate from final teardown."""

from __future__ import annotations

import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.elastic.topology import validate_learner_target


def _read_status(response: dict, server: str, name: str) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise DexScaleClientError("Server returned invalid learner JSON", server)
    if response.get("status") != "success":
        raise DexScaleClientError(response.get("message", "Invalid learner response"), server)
    learner = response.get("learner")
    if not isinstance(learner, dict):
        raise DexScaleClientError("Server returned no learner status", server)
    if name not in (learner.get("experiment_name"), learner.get("run_name")):
        raise DexScaleClientError(f"Server returned a different experiment for {name!r}", server)
    required = {"run_name", "experiment_name", "restart_supported", "generation", "state", "learner_pid",
                "learner_alive", "monitor_paused", "rollout_stage", "operation", "node_rank", "node_world_size"}
    if (not required <= learner.keys() or not isinstance(learner["restart_supported"], bool)
            or any(not isinstance(learner[key], str) or not learner[key]
                   for key in ("experiment_name", "run_name"))):
        raise DexScaleClientError("Server returned incomplete learner status", server)
    operation = learner["operation"]
    if operation is not None and (not isinstance(operation, dict) or not {"id", "intent", "phase"} <= operation.keys()):
        raise DexScaleClientError("Server returned invalid lifecycle operation status", server)
    return learner


def _print_error(message: str, json_output: bool, errors: list[dict] | None = None,
                 operation_id: str | None = None) -> int:
    if json_output:
        response = {"status": "error", "message": message}
        if errors:
            response["errors"] = errors
        if operation_id is not None:
            response["operation_id"] = operation_id
        print(json.dumps(response))
    else:
        print(f"Error: {message}", file=sys.stderr)
        for error in errors or []:
            print(f"  {error['server']}: {error['message']}", file=sys.stderr)
        if operation_id is not None:
            print(f"  Operation ID: {operation_id}", file=sys.stderr)
    return 1


def _error_details(error: DexScaleClientError) -> dict:
    return {"server": error.server, "message": error.payload.get("message", str(error)),
            "status_code": error.status_code}


def _check_cohort(matches: list[tuple[DexScaleClient, dict[str, Any]]]) -> str | None:
    learners = [status for _, status in matches]
    if len({status["run_name"] for status in learners}) != 1:
        return "The name matches different runs; use the exact run name and all of its --servers addresses."
    if any("elastic" in status for status in learners):
        return None if len(learners) == 1 else "An elastic job must have one coordinator; select its --servers address."
    sizes = [status["node_world_size"] for status in learners]
    ranks = [status["node_rank"] for status in learners]
    if any(type(size) is not int or size < 1 for size in sizes) or any(type(rank) is not int for rank in ranks):
        return "Server status lacks valid node_rank/node_world_size; update its lifecycle control support."
    if len(set(sizes)) != 1:
        return "Servers disagree about the experiment's node count."
    size = sizes[0]
    if len(ranks) != size or sorted(ranks) != list(range(size)):
        return (f"The complete learner cohort is required: expected node ranks 0..{size - 1}, "
                f"found {sorted(ranks)}. Pass every node's --servers address.")
    return None


def _phase(
    matches: list[tuple[DexScaleClient, dict[str, Any]]],
    phase: Literal["prepare", "stop", "start", "complete", "abort"],
    operation_id: str,
    timeout_seconds: float,
    prepare: dict[str, Any] | None = None,
) -> tuple[list[tuple[DexScaleClient, dict[str, Any]]], list[dict]]:
    """Finish every request in one phase before the next phase can begin."""
    def send(match: tuple[DexScaleClient, dict[str, Any]]) -> dict[str, Any]:
        client, status = match
        payload = {"operation_id": operation_id}
        if prepare is not None:
            payload.update(prepare, expected_generation=status["generation"])
        response = client.learner_control(status["run_name"], phase, payload, timeout_seconds=timeout_seconds)
        return _read_status(response, client.server, status["run_name"])

    if not matches:
        return [], []
    succeeded = []
    errors = []
    with ThreadPoolExecutor(max_workers=len(matches)) as executor:
        futures = [executor.submit(send, match) for match in matches]
        for (client, _), future in zip(matches, futures, strict=True):
            try:
                succeeded.append((client, future.result()))
            except DexScaleClientError as error:
                errors.append({**_error_details(error), "phase": phase})
    return succeeded, errors


def _check_prepared_configs(reserved: list[tuple[DexScaleClient, dict[str, Any]]]) -> list[dict]:
    """Compare validated contents, not the identical paths sent to each node."""
    digests = []
    errors = []
    for client, status in reserved:
        operation = status["operation"]
        digest = operation.get("config_digest") if operation is not None else None
        if not isinstance(digest, str) or not digest:
            errors.append({"server": client.server, "phase": "prepare", "status_code": None,
                           "message": "Prepared learner configuration has no valid content digest."})
        else:
            digests.append(digest)
    if not errors and len(set(digests)) != 1:
        errors = [{"server": client.server, "phase": "prepare", "status_code": None,
                   "message": "Learner configuration contents differ across nodes "
                              f"(digest {status['operation']['config_digest']})."}
                  for client, status in reserved]
    return errors


def run_learner(
    action: Literal["status", "stop", "start", "restart", "abort", "complete", "resize"],
    name: str,
    servers: list[str],
    *,
    json_output: bool = False,
    job_status: bool = False,
    timeout_seconds: float | None = None,
    checkpoint: str | None = None,
    fresh_start: bool = False,
    learner_config: str | None = None,
    operation_id: str | None = None,
    server: str | None = None,
    gpus: list[str] | None = None,
    shrink: bool = False,
    collectors: list[str] | None = None,
    task: str | None = None,
) -> int:
    """Control a complete learner cohort while leaving rollout scripts loaded.

    Every node validates and reserves an operation before any learner stops.
    Distributed peers stop and start concurrently. Partial failures release
    reservations, keep rollout scripts waiting, and never retry automatically.
    """
    if action not in ("status", "stop", "start", "restart", "abort", "complete", "resize"):
        raise ValueError(f"Unknown learner action: {action!r}")
    if action == "resize":
        if gpus is None:
            return _print_error("resize requires --gpus cuda:N [...] (and --server HOST:PORT for a remote target).", json_output)
        try:
            validate_learner_target(server, gpus, shrink)
        except ValueError as error:
            return _print_error(str(error), json_output)
        # Placement addresses are resolved by the coordinator, not the CLI host.
    if not servers:
        return _print_error("No servers found; pass --servers host:port.", json_output)
    if action in ("start", "restart") and bool(checkpoint) == bool(fresh_start):
        return _print_error("Choose --checkpoint PATH or --fresh_start.", json_output)
    if action in ("abort", "complete") and not operation_id:
        return _print_error(f"{action} requires --operation_id from status or the failed command.", json_output)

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
            # One live elastic coordinator is enough; stop searching once found.
            if action == "resize" and "elastic" in learner:
                break
    if errors:
        return _print_error("Could not resolve the learner on every selected server; no changes made.",
                            json_output, errors)
    if not matches:
        return _print_error(f"No active experiment or run exactly named {name!r} was found.", json_output)

    if action == "resize":
        if len(matches) != 1 or "elastic" not in matches[0][1]:
            return _print_error("Resize requires one live elastic job coordinator.", json_output)
        client, status = matches[0]
        operation_id = uuid.uuid4().hex
        try:
            response = client.learner_control(status["run_name"], "resize", {
                "operation_id": operation_id, "gpus": gpus,
                "shrink": shrink,
                "expected_generation": status["generation"],
                "server": None if server in (None, client.server) else server,
                **({"collectors": list(collectors)} if collectors else {}),
                **({"task": task} if task else {}),
            }, timeout_seconds=120.0 if timeout_seconds is None else timeout_seconds)
            matches = [(client, _read_status(response, client.server, name))]
        except DexScaleClientError as error:
            return _print_error("Learner resize failed or its outcome is uncertain; query learner status before retrying.",
                                json_output, [_error_details(error)], operation_id)
    elif action != "status":
        problem = _check_cohort(matches)
        if problem is None and any(not status["restart_supported"] for _, status in matches):
            problem = "At least one node does not support learner lifecycle control for this experiment."
        if problem is not None:
            return _print_error(problem + " No changes made.", json_output)
        if action == "start":
            active = [client.server for client, status in matches
                      if status["learner_alive"] or status["state"] != "waiting"]
            if active:
                return _print_error("Start requires every learner to have stopped and drained. "
                                    f"Not ready: {', '.join(active)}. Use 'learner stop' first, or "
                                    "'learner restart' to stop and start together. No changes made.", json_output)
        # NOTE: under the fleet barrier a start blocks for up to
        # rdzv_timeout + learner_ready_timeout + pg_timeout (6000 s at the defaults), which
        # this client cannot see - it knows no run's budgets. A start that runs past
        # --timeout is reported as an unknown transport outcome while it is still
        # legitimately 'starting'; docs/learner_lifecycle_design.md says to raise --timeout
        # to that sum for a multi-node start.
        timeout = timeout_seconds if timeout_seconds is not None else (1000.0 if action in ("start", "restart") else 120.0)
        if action in ("abort", "complete"):
            pending = []
            for client, status in matches:
                operation = status["operation"]
                if operation is None:
                    continue
                if operation["id"] != operation_id:
                    return _print_error(f"{client.server} has a different operation; no changes made.", json_output)
                pending.append((client, status))
            if action == "abort":
                changed = any(status["operation"]["phase"] != "prepared" for _, status in pending)
                resumed = any(status["operation"] is None and status["learner_alive"] and not status["monitor_paused"]
                              for _, status in matches)
                if changed and resumed:
                    return _print_error("Some peers already resumed after completion; aborting only the "
                                        "reserved peers would split the learner cohort. Use 'learner complete "
                                        "--operation_id' or stop the entire experiment. No changes made.",
                                        json_output, operation_id=operation_id)
            released, errors = _phase(pending, action, operation_id, timeout)
            released_by_server = {client.server: status for client, status in released}
            matches = [(client, released_by_server.get(client.server, status)) for client, status in matches]
            if errors:
                return _print_error(f"Some reservations could not {action}. Check learner status; "
                                    "an active local command must finish before recovery.", json_output,
                                    errors, operation_id)
        else:
            operation_id = str(uuid.uuid4())
            prepare = {"intent": action}
            if action in ("start", "restart"):
                if checkpoint is not None:
                    prepare["checkpoint"] = checkpoint
                else:
                    prepare["fresh_start"] = True
                if learner_config is not None:
                    prepare["learner_config"] = learner_config
            reserved, errors = _phase(matches, "prepare", operation_id, timeout, prepare)
            if not errors and action in ("start", "restart"):
                errors = _check_prepared_configs(reserved)
            if errors:
                _, cleanup_errors = _phase(reserved, "abort", operation_id, timeout)
                return _print_error("Learner preparation failed; no stop or start was issued. Check status "
                                    "before retrying; an uncertain prepare may still own a reservation. "
                                    "Release it with 'learner abort --operation_id'.", json_output,
                                    errors + cleanup_errors, operation_id)
            phases: list[Literal["stop", "start", "complete"]]
            if action == "stop":
                phases = ["stop", "complete"]
            elif action == "start":
                phases = ["start", "complete"]
            elif action == "restart":
                phases = ["stop", "start", "complete"]
            else:
                raise ValueError(f"Unsupported learner transition: {action!r}")
            for phase in phases:
                changed, errors = _phase(matches, phase, operation_id, timeout)
                if errors:
                    if phase == "complete":
                        return _print_error("Some completion acknowledgements failed. Other nodes may already "
                                            "have resumed; no abort was issued. Check learner status, then use "
                                            "'learner complete --operation_id' to release remaining ready "
                                            "reservations, or stop the entire experiment.",
                                            json_output, errors, operation_id)
                    _, cleanup_errors = _phase(matches, "abort", operation_id, timeout)
                    return _print_error(f"Learner {phase} failed. Loaded rollouts are retained where possible; "
                                        "the operation may still be running on a timed-out node. Check "
                                        "'dex_scale learner status' before retrying, and use 'learner abort "
                                        "--operation_id' to release an orphaned reservation.", json_output,
                                        errors + cleanup_errors, operation_id)
                matches = changed

    learners = [{**learner, "server": client.server} for client, learner in matches]
    if job_status:
        from dex_scale.cluster.commands.status import print_job_status

        problem = _check_cohort(matches)
        if problem is not None:
            return _print_error(problem, json_output)
        try:
            print_job_status(learners, json_output=json_output)
        except ValueError as error:
            return _print_error(str(error), json_output)
        return 0
    if json_output:
        response = {"status": "success", "learners": learners}
        if operation_id is not None:
            response["operation_id"] = operation_id
        print(json.dumps(response))
    else:
        for learner in learners:
            print(f"[{learner['server']}] {learner['run_name']}: {learner['state']} "
                  f"(node={learner['node_rank']}/{learner['node_world_size']}, "
                  f"learner_pid={learner['learner_pid']}, alive={learner['learner_alive']}, "
                  f"monitor_paused={learner['monitor_paused']}, "
                  f"rollout_stage={learner['rollout_stage']})")
            operation = learner["operation"]
            if operation is not None:
                print(f"  Operation {operation['id']}: {operation['intent']} / {operation['phase']}")
    return 0

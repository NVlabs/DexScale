"""Resolve an experiment locally and submit one coordinated live learner change."""
from __future__ import annotations

import json
from uuid import uuid4

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.commands.learner import _check_cohort, _print_error, _read_status
from dex_scale.cluster.helpers import load_config
from dex_scale.lifecycle.modification import experiment_snapshot


def run_modify(name: str, config: str, servers: list[str], *, checkpoint: str | None = None,
               restore_training_state: bool = False, timeout_seconds: float = 120.,
               json_output: bool = False) -> int:
    matches = []
    operation = None
    try:
        experiment = experiment_snapshot(load_config(config))
        for address in dict.fromkeys(servers):
            client = DexScaleClient(address)
            matches.append((client, _read_status(client.learner_status(name), address, name)))
        if not matches:
            return _print_error("Pass every learner node with --servers", json_output)
        problem = _check_cohort(matches)
        if problem:
            return _print_error(problem, json_output)
        if any(not status["learner_alive"] or status["state"] != "ready" or status["operation"] is not None
               or status["monitor_paused"] for _, status in matches):
            return _print_error("Every learner must be ready with no reserved lifecycle operation", json_output)
        operation = str(uuid4())
        request = {"operation_id": operation, "experiment": experiment, "checkpoint": checkpoint,
                   "wait_seconds": timeout_seconds,
                   "restore_training_state": restore_training_state,
                   "generations": {str(status["node_rank"]): status["generation"] for _, status in matches}}
        client, status = next(match for match in matches if match[1]["node_rank"] == 0)
        response = client.learner_control(status["run_name"], "modify", request, timeout_seconds=timeout_seconds)
        result = _read_status(response, client.server, status["run_name"])["modification"]
    except (DexScaleClientError, ValueError, OSError) as error:
        return _print_error(str(error), json_output, operation_id=operation)
    if json_output:
        print(json.dumps(result))
    elif result["ok"]:
        print(f"Learner modification {operation} applied at update {result['iteration']}: {result['changes']}")
    else:
        print("Learner modification rejected: " + "; ".join(result["errors"]))
    return 0 if result["ok"] else 1

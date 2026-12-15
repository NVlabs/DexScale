# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale sweep`` — run hyperparameter sweeps across cluster nodes.

Generates parameter combinations (grid/random) and dispatches trials to
servers in parallel. Each trial is a normal ``dex_scale launch`` with
``--set`` overrides. Metrics are logged to W&B by the learner — each trial
is its own W&B run grouped under the sweep name.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import threading
import time
from typing import Literal, TypedDict

from pydantic import JsonValue

from dex_scale.cluster.config import ExperimentConfig

_CLEANUP_TIMEOUT_S = 60.0


class _TrialError(TypedDict, total=False):
    error: str
    exit_code: int


class _TrialResult(_TrialError):
    trial: str
    status: Literal["failed", "completed"]
    params: dict[str, JsonValue]
    server_reusable: bool


def _wait_for_trial_cleanup(config: ExperimentConfig, server: str) -> str | None:
    """Wait for the server to confirm release, without forcing uncertain cleanup."""
    from dex_scale.cluster.client import DexScaleClient, DexScaleClientError

    gpu_ids = {str(int(gpu.split(":")[-1])) for gpu in config.get_per_node(0).rollout_gpus}
    client = DexScaleClient(server)
    deadline = time.monotonic() + _CLEANUP_TIMEOUT_S
    while True:
        try:
            response = client.get_claims()
            claims = response.get("claims")
            if (
                not isinstance(claims, dict)
                or response.get("status") == "error"
                or any(not isinstance(gpu, str) or not isinstance(owner, str) for gpu, owner in claims.items())
            ):
                return f"cleanup could not be confirmed: invalid worker claims response {response!r}"
            held = {gpu: owner for gpu, owner in claims.items() if gpu in gpu_ids}
            if not held:
                # Claim reconciliation checks descendants and idle workers, not just
                # the orchestrator exit that launch --wait observes.
                return None
            reason = f"GPUs still claimed: {held}"
        except DexScaleClientError as exc:
            reason = str(exc)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return f"cleanup could not be confirmed after {_CLEANUP_TIMEOUT_S:g}s: {reason}"
        time.sleep(min(2.0, remaining))


def _load_sweep_config(sweep_path: str) -> dict:
    """Load a sweep YAML config."""
    import yaml

    with open(sweep_path) as f:
        return yaml.safe_load(f)


def _generate_trials(sweep_config: dict, count: int) -> list[dict]:
    """Generate parameter combinations from a sweep config.

    Supports:
      - grid: exhaustive Cartesian product
      - random: random sampling from distributions
      - values: [1, 2, 3] — categorical
      - min/max with distribution — continuous sampling
      - value: X — fixed (single value)
    """
    params = sweep_config.get("parameters", {})
    method = sweep_config.get("method", "random")

    if method == "grid":
        # Build Cartesian product of all 'values' lists
        keys = []
        value_lists = []
        for key, spec in params.items():
            keys.append(key)
            if "values" in spec:
                value_lists.append(spec["values"])
            elif "value" in spec:
                value_lists.append([spec["value"]])
            else:
                # For grid, continuous params need discretization
                lo = spec.get("min", 0)
                hi = spec.get("max", 1)
                value_lists.append([lo, (lo + hi) / 2, hi])

        trials = []
        for combo in itertools.product(*value_lists):
            trials.append(dict(zip(keys, combo)))
            if len(trials) >= count:
                break
        return trials[:count]

    else:
        # random (or bayes — we treat as random; W&B bayes needs their API)
        trials = []
        for _ in range(count):
            trial = {}
            for key, spec in params.items():
                if "value" in spec:
                    trial[key] = spec["value"]
                elif "values" in spec:
                    trial[key] = random.choice(spec["values"])
                else:
                    lo = spec.get("min", 0)
                    hi = spec.get("max", 1)
                    dist = spec.get("distribution", "uniform")
                    if dist == "log_uniform_values":
                        trial[key] = math.exp(random.uniform(math.log(lo), math.log(hi)))
                    elif dist == "int_uniform":
                        trial[key] = random.randint(int(lo), int(hi))
                    else:
                        trial[key] = random.uniform(lo, hi)
            trials.append(trial)
        return trials


def _apply_trial_params(config: ExperimentConfig, params: dict, trial_name: str) -> ExperimentConfig:
    """Apply sweep trial parameters to an experiment config."""
    from dex_scale.cluster.helpers import apply_overrides

    overrides = [f"name={trial_name}"]
    for k, v in params.items():
        overrides.append(f"{k}={json.dumps(v) if not isinstance(v, str) else v}")
    return apply_overrides(config, overrides)


def _run_trial_on_server(
    base_config: ExperimentConfig,
    trial_params: dict[str, JsonValue],
    trial_idx: int,
    trial_name: str,
    server: str,
    sweep_name: str,
) -> _TrialResult:
    """Run a single trial on a server until its launch reports completion or failure.

    Launch status and worker cleanup are separate: a failed startup or terminal
    script can leave draining workers. Only confirmed release permits reuse.
    """
    from dex_scale.cluster.commands.launch import run_launch

    print(f"\n[Sweep] Trial {trial_idx}: {trial_name} on {server}")
    print(f"[Sweep]   Params: {trial_params}")

    try:
        config = _apply_trial_params(base_config, trial_params, trial_name)

        # Set W&B group to sweep name so all trials are grouped
        if config.wandb:
            data = config.model_dump()
            data["wandb"]["name"] = trial_name
            config = ExperimentConfig.model_validate(data)

    except Exception as e:
        print(f"[Sweep] Trial {trial_idx} failed: {e}")
        return {
            "trial": trial_name,
            "status": "failed",
            "params": trial_params,
            "error": str(e),
            "server_reusable": True,
        }

    result: _TrialResult = {
        "trial": trial_name,
        "status": "failed",
        "params": trial_params,
        "server_reusable": False,
    }
    try:
        rc = run_launch(config, [server], skip_setup=True, wait=True)
    except Exception as e:
        result["error"] = str(e)
        print(f"[Sweep] Trial {trial_idx} failed: {e}")
    else:
        if rc != 0:
            result["exit_code"] = rc
            print(f"[Sweep] Trial {trial_idx} failed with exit code {rc}: {trial_name}")
        else:
            result["status"] = "completed"

    cleanup_error = _wait_for_trial_cleanup(config, server)
    result["server_reusable"] = cleanup_error is None
    if cleanup_error:
        result["status"] = "failed"
        result["error"] = f"{result['error']}; {cleanup_error}" if "error" in result else cleanup_error
        print(f"[Sweep] Retiring {server} from this sweep: {cleanup_error}")
    elif result["status"] == "completed":
        print(f"[Sweep] Trial {trial_idx} completed: {trial_name}")
    return result


def run_sweep(
    config: ExperimentConfig,
    servers: list[str],
    sweep_config: dict,
    count: int = 10,
) -> int:
    """Run a hyperparameter sweep across cluster nodes.

    Generates parameter combinations, then dispatches trials to servers
    in parallel. Each server runs one trial at a time and is reused only after
    its worker claims are released. Unconfirmed cleanup retires that server.

    Returns:
        0 when every trial completed, 1 when any trial failed.
    """
    if (config.wandb and config.wandb.run_id) or "wandb.run_id" in sweep_config.get("parameters", {}):
        raise ValueError("sweeps cannot share an explicit wandb.run_id; omit it so each trial has its own identity")
    if not servers:
        raise ValueError("sweeps require at least one unique server")
    if len(set(servers)) != len(servers):
        raise ValueError("sweeps cannot use duplicate servers; list each server once")
    method = sweep_config.get("method", "random")
    metric = sweep_config.get("metric", {})
    params = sweep_config.get("parameters", {})
    sweep_name = f"{config.name}_sweep"

    print()
    print("=== DexScale Sweep ===")
    print(f"  Base config : {config.name}")
    print(f"  Servers     : {len(servers)}")
    print(f"  Method      : {method}")
    print(f"  Metric      : {metric.get('name', '—')} ({metric.get('goal', '—')})")
    print(f"  Trials      : {count}")
    print(f"  Parallel    : {min(count, len(servers))}")
    print(f"  Parameters  : {list(params.keys())}")
    print()

    # Generate all trials upfront
    trials = _generate_trials(sweep_config, count)
    print(f"[Sweep] Generated {len(trials)} trial configurations")

    # Server pool
    available = list(servers)
    retired: set[str] = set()
    pool_changed = threading.Condition()
    results: list[_TrialResult] = []

    def acquire() -> str | None:
        with pool_changed:
            while not available and len(retired) < len(servers):
                pool_changed.wait()
            return available.pop(0) if available else None

    def release(server: str, reusable: bool) -> None:
        with pool_changed:
            if reusable:
                available.append(server)
            else:
                retired.add(server)
            pool_changed.notify_all()

    # Dispatch trials using threads
    threads = []

    def _dispatch(idx: int, trial_params: dict[str, JsonValue]) -> None:
        trial_name = f"{sweep_name}_{idx}"

        server = acquire()
        if server is None:
            results.append(
                {
                    "trial": trial_name,
                    "status": "failed",
                    "params": trial_params,
                    "server_reusable": False,
                    "error": "not launched: no servers with confirmed cleanup remain",
                }
            )
            return

        reusable = False
        try:
            result = _run_trial_on_server(
                config,
                trial_params,
                idx,
                trial_name,
                server,
                sweep_name,
            )
            results.append(result)
            reusable = result["server_reusable"]
        finally:
            release(server, reusable)

    for idx, trial_params in enumerate(trials):
        t = threading.Thread(target=_dispatch, args=(idx, trial_params))
        t.start()
        threads.append(t)
        # Stagger launches slightly to avoid thundering herd
        time.sleep(2)

    # Wait for all to finish
    for t in threads:
        t.join()

    # Summary
    completed = sum(1 for r in results if r["status"] == "completed")
    failed = [r for r in results if r["status"] == "failed"]

    print()
    print("=== Sweep Complete ===")
    print(f"  Completed : {completed}/{len(trials)}")
    if failed:
        print(f"  Failed    : {len(failed)}")
        for r in failed:
            reason = f"exit code {r['exit_code']}" if "exit_code" in r else r["error"]
            if "exit_code" in r and "error" in r:
                reason += f"; {r['error']}"
            print(f"    {r['trial']}: {reason}")
    print()
    print("Results in W&B — filter by group or run name prefix:")
    print(f"  Run prefix: {sweep_name}_*")
    if config.wandb:
        print(f"  Project: {config.wandb.project}")
    print()
    # A trial whose thread raised before reporting has no result: it did not complete.
    return 0 if completed == len(trials) else 1

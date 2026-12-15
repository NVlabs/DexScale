# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale logs`` — tail an experiment's stdout / stderr on each server."""

from __future__ import annotations

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.output import print_status
from dex_scale.cluster.run_names import resolve_cluster_run
from dex_scale.utils.run_names import matches_run

# Warnings gymnasium prints on every import; noise in an error tail.
GYM_NOISE = (
    "gymnasium.farama.org",
    "Gym has been unmaintained",
    "Please upgrade to Gymnasium",
)


def filter_gym_noise(lines: list[str]) -> list[str]:
    return [line for line in lines if line and not any(n in line for n in GYM_NOISE)]


def run_logs(name: str, servers: list[str], *, tail: int = 50, stderr: bool = False, workers: bool = False) -> int:
    try:
        selection = resolve_cluster_run(name, {server: DexScaleClient(server, timeout=10) for server in servers},
                                        newest=True)
    except (DexScaleClientError, ValueError) as exc:
        print(f"Cannot resolve logs for {name!r}: {exc}")
        return 1
    stream = "stderr" if stderr else "stdout"
    failed = bool(selection.failures)
    for server, error in selection.failures:
        print(f"[{server}] Cannot read logs: {error}")
    run_name = selection.run_name
    for server, client, scripts in selection.inventory:
        matching = [script["name"] for script in scripts if matches_run(script["name"], run_name)]
        # Multiple ranks on one server have separate logs; display every rank.
        for script_name in matching or [run_name]:
            if not _show_logs(client, server, script_name, run_name, servers=servers, tail=tail,
                              stream=stream, stderr=stderr, workers=workers):
                failed = True
    return int(failed or not selection.inventory)


def _show_logs(client: DexScaleClient, server: str, script_name: str, run_name: str, *,
               servers: list[str], tail: int, stream: str, stderr: bool, workers: bool) -> bool:
    if len(servers) > 1:
        print(f"\n{'='*60}\n[{server}] {script_name}\n{'='*60}")
    try:
        resp = client.script_logs(script_name, tail=tail, stream=stream)
        if resp.get("status") == "error":
            raise DexScaleClientError(resp.get("message", "Log request failed"), server)
        for line in resp.get("lines", []):
            print(line)
    except DexScaleClientError as e:
        print(f"  No {stream} logs: {e}")
        return False
    success = True
    if workers:
        try:
            worker_response = client.worker_logs(script_name, tail=tail, stream=stream)
            for worker in worker_response["workers"]:
                print(f"\n--- Worker {worker['slot']} {stream} (shared slot; may include other jobs) ---")
                for line in worker["lines"]:
                    print(line)
        except DexScaleClientError as exc:
            print(f"  Worker logs unavailable: {exc}")
            success = False
    if stderr:
        return success
    try:
        err_resp = client.script_logs(script_name, tail=20, stream="stderr")
        err_lines = filter_gym_noise(err_resp.get("lines", []))
        if err_lines:
            print_status("\n\033[31m--- stderr ---\033[0m")
            for line in err_lines:
                print(f"  {line}")
    except DexScaleClientError:
        pass
    try:
        state = client.server_state()
        for job in state.get("active_jobs", []):
            if job.get("run_name", job.get("name")) != run_name:
                continue
            for r in job.get("rollouts", []):
                if r.get("error"):
                    print_status(f"\n\033[31m--- Rollout error ({r.get('task','?')} on {r.get('gpu','?')}) ---\033[0m")
                    for line in r["error"].strip().splitlines()[-5:]:
                        print(f"  {line}")
    except DexScaleClientError:
        pass
    return success

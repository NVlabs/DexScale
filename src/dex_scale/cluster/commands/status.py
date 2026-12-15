# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale status`` — unified view across all DexScaleServer nodes."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional, TypedDict

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.config import ExperimentConfig
from dex_scale.cluster.output import print_status


class _ServerPlacement(TypedDict):
    server: str
    learner_gpus: list[str]
    rollout_gpus: list[str]


def print_job_status(learners: list[dict[str, Any]], *, json_output: bool) -> None:
    """Render a validated job cohort from live orchestrator status responses.

    Elastic membership comes from its coordinator; fixed jobs require every
    participating server. Rollout placement reflects active requests, including
    starting workers, rather than the configured pool of available GPUs.

    Raises:
        ValueError: The placement response is invalid or incomplete.
    """
    placements: dict[str, _ServerPlacement] = {}
    for learner in learners:
        address = learner["server"]
        if "rollout_gpus" not in learner:
            raise ValueError(f"{address} does not report live rollout placement; update its DexScale build.")
        placements[address] = {
            "server": address,
            "learner_gpus": [],
            "rollout_gpus": learner["rollout_gpus"],
        }
        if "elastic" in learner:
            # The embedded coordinator is named "local" in membership records.
            elastic = learner["elastic"]
            if not isinstance(elastic, dict) or not isinstance(elastic.get("servers"), dict):
                raise ValueError(f"{address} returned invalid elastic server placement")
            for server, gpus in elastic["servers"].items():
                if not isinstance(server, str) or not server:
                    raise ValueError(f"{address} returned invalid elastic server placement")
                if not isinstance(gpus, list):
                    raise ValueError(f"{server} returned invalid learner_gpus")
                server = address if server == "local" else server
                if server not in placements:
                    placements[server] = {"server": server, "learner_gpus": [], "rollout_gpus": []}
                placements[server]["learner_gpus"].extend(gpus)
        else:
            if "learner_gpus" not in learner:
                raise ValueError(f"{address} returned no learner placement")
            placements[address]["learner_gpus"] = learner["learner_gpus"]
    for placement in placements.values():
        for field in ("learner_gpus", "rollout_gpus"):
            gpus = placement[field]
            if not isinstance(gpus, list) or any(not isinstance(gpu, str) for gpu in gpus):
                raise ValueError(f"{placement['server']} returned invalid {field}")

    first = learners[0]
    if json_output:
        print(
            json.dumps(
                {
                    "status": "success",
                    "experiment_name": first["experiment_name"],
                    "run_name": first["run_name"],
                    "servers": list(placements.values()),
                }
            )
        )
        return
    print(first["run_name"])
    rows = [("SERVER", "LEARNER GPUS", "ROLLOUT GPUS")]
    rows.extend(
        (row["server"], ", ".join(row["learner_gpus"]) or "-", ", ".join(row["rollout_gpus"]) or "-")
        for row in placements.values()
    )
    widths = [max(len(row[column]) for row in rows) for column in range(3)]
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip())


def _query_server(server: str) -> tuple[str, Optional[dict], Optional[str]]:
    """Query a single server. Returns (server, data, error)."""
    try:
        client = DexScaleClient(server, timeout=30)
        data = client.server_state()
        return server, data, None
    except DexScaleClientError as e:
        return server, None, str(e)
    except Exception as e:
        return server, None, str(e)


def _format_dep(dep: dict) -> str:
    name = dep["path"].rstrip("/").split("/")[-1]
    branch = dep.get("branch", "?")
    commit = dep.get("commit", "?")
    return f"{name}@{branch}#{commit}"


def _dep_matches(dep: dict, config: ExperimentConfig) -> Optional[bool]:
    """Check if a live dep matches the experiment config."""
    for cdep in config.deps:
        dep_name = dep["path"].rstrip("/").split("/")[-1]
        cdep_name = cdep.path.rstrip("/").split("/")[-1]
        if dep_name == cdep_name:
            return dep.get("branch") == cdep.branch
    return None  # dep not in config


def run_status(servers: list[str], config: Optional[ExperimentConfig] = None):
    print()
    print("=== Cluster Status ===")
    print()

    busy = 0
    starting = 0
    idle = 0
    unknown = 0

    # Query all servers in parallel
    results: list[tuple[str, Optional[dict], Optional[str]]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(servers))) as pool:
        futures = {pool.submit(_query_server, s): s for s in servers}
        for f in as_completed(futures):
            results.append(f.result())

    # Sort by original server order
    server_order = {s: i for i, s in enumerate(servers)}
    results.sort(key=lambda r: server_order.get(r[0], 999))

    for server, data, err in results:
        if err or data is None:
            print_status(f"[{server}]  \033[31m? unknown (control-plane query failed)\033[0m")
            if err:
                print(f"  Error   : {err}")
            print()
            unknown += 1
            continue

        workers_total = data.get("workers_total", 0)
        workers_avail = data.get("workers_available", 0)
        workers_starting = data.get("workers_starting", max(0, workers_total - workers_avail))
        workers_busy = data.get("workers_busy", 0)
        deps = data.get("deps", [])
        jobs = data.get("active_jobs", [])
        scripts = data.get("running_scripts", [])
        claims = data.get("worker_claims", {})

        # Deduplicate jobs by run_name (unique per launch)
        seen_jobs = set()
        unique_jobs = []
        for j in jobs:
            key = j.get("run_name") or j.get("experiment_name") or j.get("name")
            if key not in seen_jobs:
                seen_jobs.add(key)
                unique_jobs.append(j)
        jobs = unique_jobs

        # Build per-job GPU claim map
        job_gpus = {}  # job_name -> [gpu_ids]
        for gpu_id, job_name in claims.items():
            job_gpus.setdefault(job_name, []).append(gpu_id)

        if jobs or claims or scripts or workers_busy:
            status_str = "\033[32m✓ busy\033[0m"
            server_state = "busy"
            busy += 1
        elif workers_starting or workers_avail < workers_total:
            status_str = "\033[33m⟳ starting\033[0m"
            server_state = "starting"
            starting += 1
        else:
            status_str = "\033[34m✓ idle\033[0m"
            server_state = "idle"
            idle += 1

        print_status(f"[{server}]  {status_str}")

        layout = data.get("gpu_layout")
        if layout:
            print(f"  GPUs    : {layout['summary']}")

        # Show each active job
        if jobs:
            for ji, j in enumerate(jobs):
                if ji > 0:
                    print()
                exp_name = j.get("experiment_name", j.get("name", "?"))
                gpus = job_gpus.get(exp_name, [])
                task_counts = j.get("task_rollout_counts", {})
                task_lines = [f"{t} ({c} rollout{'s' if c != 1 else ''})" for t, c in task_counts.items()]

                print(f"  Job     : {exp_name}" + (f"  [GPUs {gpus}]" if gpus else ""))
                run_name = j.get("run_name")
                if run_name:
                    print(f"  Run     : {run_name}")
                print(f"  Learner : {j.get('learner_name', '?')}")
                print(f"  Rollout : {j.get('rollout_name', '?')}")
                if task_lines:
                    print(f"  Tasks   : {task_lines[0]}")
                    for tl in task_lines[1:]:
                        print(f"            {tl}")
                print(f"  Envs    : {j.get('total_envs', 0)} total ({j.get('envs_per_rollout', 0)}/rollout)")
                metrics = j.get("metrics", {})
                wandb_url = metrics.get("wandb_url")
                if wandb_url:
                    print(f"  W&B     : {wandb_url}")

        # Show claimed-but-not-yet-active jobs (starting up)
        claimed_without_job = {name for name in job_gpus if name not in seen_jobs}
        for name in claimed_without_job:
            gpus = job_gpus[name]
            print(f"  Job     : {name}  [GPUs {gpus}]  (starting...)")

        # Show scripts without claims (shouldn't happen normally)
        if not jobs and not claims and scripts:
            print(f"  Scripts : {', '.join(scripts)}")

        if not jobs and not claims and not scripts:
            if server_state == "starting":
                print("  Tasks   : (starting)")
            elif workers_busy:
                print("  Tasks   : (worker busy)")
            else:
                print("  Tasks   : (idle)")

        claimed_count = len(claims)
        if claimed_count > 0:
            print(f"  Workers : {claimed_count} claimed / {workers_total} total")
        else:
            worker_parts = [f"{workers_avail}/{workers_total} ready"]
            if workers_busy:
                worker_parts.append(f"{workers_busy} busy")
            if workers_starting:
                worker_parts.append(f"{workers_starting} starting")
            print(f"  Workers : {', '.join(worker_parts)}")

        camera_slots = [f"{w['gpu']}:{w['worker_index']}" for w in data.get("workers_detail", [])
                        if w.get("kit_cameras_enabled") is True]
        if camera_slots:
            print(f"  Kit cameras : {', '.join(camera_slots)}")

        if deps:
            dep_strs = []
            for d in deps:
                s = _format_dep(d)
                if config:
                    match = _dep_matches(d, config)
                    if match is True:
                        s += "  \033[32m[match]\033[0m"
                    elif match is False:
                        s += "  \033[31m[mismatch]\033[0m"
                dep_strs.append(s)
            print_status(f"  Deps    : {dep_strs[0]}")
            for ds in dep_strs[1:]:
                print_status(f"            {ds}")

        print()

    # Summary
    total = len(results)
    print("---")
    print_status(
        f"{total} servers  |  \033[32m{busy} busy\033[0m  |  "
        f"\033[33m{starting} starting\033[0m  |  "
        f"\033[34m{idle} idle\033[0m  |  "
        f"\033[31m{unknown} unknown\033[0m"
    )
    print()

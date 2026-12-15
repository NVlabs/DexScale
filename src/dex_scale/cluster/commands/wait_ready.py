# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale wait_ready`` — block until each server's worker pool is booted.

The dex server answers ``/health`` the instant its HTTP API binds, but its
worker subprocesses (each loading Isaac Sim) take much longer to come up. A
scripted launch — CI, an OSMO single-job workflow — must wait for the *workers*,
not just the HTTP port, or the rollout script lands on a pool that isn't there
yet. This polls ``/pool/status`` until every pool has its desired workers
healthy (or ``--min_workers`` of them), then exits 0; on timeout it exits 1.
"""
from __future__ import annotations

import time
from typing import Optional

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.output import print_status


def _pool_ready(pool_status: dict, min_workers: Optional[int]) -> tuple[bool, str]:
    """(ready, human-detail) for one server's ``/pool/status`` payload.

    Gates on each worker's ``is_ready`` — the server's own "can accept a rollout"
    flag (is_healthy AND queue dirs initialized AND status idle/busy; see
    ``DexScaleServer.get_worker_pool_status``). The payload is the *old format*:
    ``{"running": bool, "gpu_pools": {<gpu_id>: {"desired_count", "workers": [...]}}}``.
    """
    if not pool_status.get("running"):
        return False, "pool not running"
    gpu_pools = pool_status.get("gpu_pools", {})
    if not gpu_pools:
        return False, "no pools registered yet"
    # Match the launch GPU-picker (DexScaleServer._idle_ready_worker_gpus): a worker
    # is placeable when it's is_ready (healthy + queue dirs initialized + idle/busy)
    # AND specifically idle. So "wait_ready returns" == "launch can place a job".
    def _placeable(w):
        return w.get("is_ready") and w.get("status") == "idle" and not w.get("is_busy", False)

    ready_total = 0
    for gpu_id, pool in gpu_pools.items():
        ready = sum(1 for w in pool.get("workers", []) if _placeable(w))
        ready_total += ready
        if min_workers is None and ready < pool.get("desired_count", 0):
            return False, f"gpu {gpu_id}: {ready}/{pool.get('desired_count')} ready"
    if min_workers is not None and ready_total < min_workers:
        return False, f"{ready_total}/{min_workers} workers ready"
    return True, f"{ready_total} worker(s) ready"


def run_wait_ready(
    servers: list[str],
    timeout: float = 600.0,
    min_workers: Optional[int] = None,
    poll_interval: float = 5.0,
) -> int:
    """Poll until every server's pool is ready. Returns a process exit code."""
    deadline = time.monotonic() + timeout
    pending = list(servers)
    print(f"Waiting for {len(servers)} server(s) to boot (timeout {int(timeout)}s)...")
    while True:
        still_pending = []
        for server in pending:
            try:
                resp = DexScaleClient(server, timeout=10).pool_status()
                ready, detail = _pool_ready(resp.get("pool", {}), min_workers)
            except DexScaleClientError as e:
                ready, detail = False, str(e)
            if ready:
                print_status(f"  \033[32m✓\033[0m {server}: {detail}")
            else:
                still_pending.append((server, detail))
        pending = [s for s, _ in still_pending]
        if not pending:
            print("All servers ready.")
            return 0
        # Show why we're still waiting (so a stuck boot is never a silent hang).
        for server, detail in still_pending:
            print(f"  … {server}: {detail}")
        if time.monotonic() >= deadline:
            print_status("\033[31mTimeout — not ready.\033[0m")
            return 1
        time.sleep(poll_interval)

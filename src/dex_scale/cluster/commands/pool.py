# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale pool`` — worker-pool status / start / stop / restart across servers."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.output import print_status

ACTIONS = ("start", "stop", "restart")


def _pool_call(server: str, action: str, timeout: int) -> tuple[str, bool, str, float]:
    """POST /pool/<action> on a single server. Returns (server, ok, message, elapsed_s)."""
    t0 = time.perf_counter()
    try:
        client = DexScaleClient(server, timeout=timeout)
        getattr(client, f"pool_{action}")()
        return server, True, f"{action}ed" if action != "stop" else "stopped", time.perf_counter() - t0
    except DexScaleClientError as e:
        return server, False, str(e), time.perf_counter() - t0
    except Exception as e:
        return server, False, f"unexpected error: {e}", time.perf_counter() - t0


def run_pool_action(servers: list[str], action: str, timeout: int = 600) -> int:
    """Start / stop / restart every server's worker pool in parallel.

    A restart blocks on the server until the pool reports ready (Isaac
    Sim warmup ~3-5 min), so we fan out with ThreadPoolExecutor so total
    wall time ≈ slowest server instead of sum.

    Returns 0 if every server succeeded, 1 otherwise.
    """
    if action not in ACTIONS:
        raise ValueError(f"unknown pool action {action!r}; expected one of {ACTIONS}")
    print()
    print(f"=== Worker pool {action} on {len(servers)} server(s) (parallel) ===")
    for s in servers:
        print(f"  - {s}")
    print()

    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=len(servers)) as ex:
        futures = {ex.submit(_pool_call, s, action, timeout): s for s in servers}
        for fut in as_completed(futures):
            server, ok, msg, elapsed = fut.result()
            if ok:
                print_status(f"  \033[32m✓\033[0m {server}  ({elapsed:.1f}s)  {msg}")
            else:
                print_status(f"  \033[31m✗\033[0m {server}  ({elapsed:.1f}s)  {msg}")
                failures.append((server, msg))

    print()
    if failures:
        print(f"=== {action} failed on {len(failures)}/{len(servers)} server(s) ===")
        return 1
    print(f"=== {action} complete on all {len(servers)} server(s) ===")
    return 0


def run_pool_status(servers: list[str], timeout: int = 30) -> int:
    """Print each server's per-GPU worker pool. Returns 1 if any server is unreachable."""
    rc = 0
    for server in servers:
        try:
            pool = DexScaleClient(server, timeout=timeout).pool_status()
        except DexScaleClientError as e:
            print_status(f"{server}: \033[31munreachable\033[0m ({e})")
            rc = 1
            continue
        print(f"{server}: pool {pool.get('status', '?')}")
        for gpu_id, gpu in sorted(pool.get("pools", {}).items()):
            workers = gpu.get("workers", [])
            ready = sum(1 for w in workers if w.get("status") in ("idle", "busy"))
            print(f"  GPU {gpu_id}: {ready}/{gpu.get('desired_count', len(workers))} ready")
            for w in workers:
                print(f"    pid={w.get('pid')} port={w.get('port')} status={w.get('status')}")
    return rc

"""Acceptance with a real elastic-agent style store: a 3-rank gloo world where
one rank arrives LATER than the process-group timeout (lane C, 2026-09-12, in
miniature).

* Without the barrier the fast ranks' ``init_process_group`` store rendezvous
  times out.
* With the barrier every rank first publishes readiness on the store the
  parent serves at MASTER_ADDR:MASTER_PORT (exactly what torchrun's agent
  does, and the store ``env://`` init then connects to), waits with the long
  deadline, and the process group forms in milliseconds under the same tight
  pg timeout. This is the only test that proves the store path end to end.

CPU only (gloo), subprocess ranks, ~10 s.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

WORLD = 3
PG_TIMEOUT_S = 2.0       # tight, like a production pg timeout
LATE_S = 4.0             # the slow env-family node: arrives after the pg timeout
BARRIER_DEADLINE_S = 30  # the barrier's own long deadline


def _rank_main(rank: int, port: int, use_barrier: bool, q):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    os.environ.update({
        "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
        "RANK": str(rank), "WORLD_SIZE": str(WORLD),
        "TORCHELASTIC_RUN_ID": "t", "TORCHELASTIC_RESTART_COUNT": "0",
        # Like torchrun: workers use the AGENT's store; rank 0 must not bind its own.
        "TORCHELASTIC_USE_AGENT_STORE": "True",
    })
    try:
        if rank == WORLD - 1:
            time.sleep(LATE_S)
        if use_barrier:
            from dex_scale.lifecycle.startup_barrier import StartupBarrier
            b = StartupBarrier.from_torchrun_env(rank=rank, world_size=WORLD, run_id="t", poll_s=0.05)
            b.mark_ready()
            b.wait_all(time.monotonic() + BARRIER_DEADLINE_S, log=lambda m: None)
        t0 = time.monotonic()
        dist.init_process_group("gloo", init_method="env://", rank=rank, world_size=WORLD,
                                timeout=timedelta(seconds=PG_TIMEOUT_S))
        x = torch.ones(1) * (rank + 1)
        dist.all_reduce(x)
        dist.destroy_process_group()
        q.put((rank, "ok", float(x), time.monotonic() - t0))
    except Exception as e:  # noqa: BLE001
        q.put((rank, "err", type(e).__name__, str(e)[:160]))


def _run(use_barrier: bool):
    # The parent plays torchrun's elastic agent: it serves the store the workers use.
    store = dist.TCPStore("127.0.0.1", 0, WORLD + 1, is_master=True, wait_for_workers=False)
    port = store.port
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_rank_main, args=(r, port, use_barrier, q)) for r in range(WORLD)]
    for p in ps:
        p.start()
    results = {}
    deadline = time.monotonic() + 60
    while len(results) < WORLD and time.monotonic() < deadline:
        try:
            r = q.get(timeout=1.0)
            results[r[0]] = r
        except Exception:  # noqa: BLE001
            pass
    for p in ps:
        p.join(timeout=10)
    for p in ps:
        if p.is_alive():
            p.kill()
    del store
    return results


def test_without_barrier_fast_ranks_die_at_pg_timeout():
    res = _run(use_barrier=False)
    assert len(res) == WORLD, res
    fast = [res[r] for r in range(WORLD - 1)]
    assert all(r[1] == "err" for r in fast), res
    assert any("timeout" in (r[3] or "").lower() or "Timeout" in r[2] for r in fast), res


def test_with_barrier_all_ranks_train_under_the_same_pg_timeout():
    res = _run(use_barrier=True)
    assert len(res) == WORLD, res
    assert all(res[r][1] == "ok" for r in range(WORLD)), res
    assert all(abs(res[r][2] - 6.0) < 1e-6 for r in range(WORLD))   # 1+2+3 all-reduced
    assert max(res[r][3] for r in range(WORLD)) < PG_TIMEOUT_S, res  # rendezvous after the barrier is fast

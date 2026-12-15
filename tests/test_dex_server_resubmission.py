"""End-to-end regression test for dex_server resubmission.

Reproduces the 2026-06-05 failure: a second training script submitted
to a long-running ``dex_scale serve`` server after the first one
exited cleanly fails at the ``torch.distributed.run`` c10d rendezvous
layer (port 29500 still held by the first run's TCPStore).

Test shape (mirrors prod exactly):

  1. Spawn ``dex_scale serve`` with 1 worker on each of 2 GPUs
     (matching the prod ``dex_server_run.yaml`` topology).
  2. Wait for HTTP ``/pool/status`` ready + 2 workers registered.
  3. POST ``/run`` with a Cartpole orchestrator + 3 iterations.
  4. Poll ``/scripts/<name>`` until the orchestrator's underlying
     ``dex_scale.runners.single_task_orchestrator`` process exits.
  5. POST ``/run`` AGAIN with the SAME task — this is where the
     regression triggers.
  6. Assert run 2's process exits cleanly and the learner emitted at
     least one ``[<N>/<M>]`` training iteration line (the TCPStore
     failure aborts before the first iter).

Notes for future:
  - Cartpole-Direct-v0 chosen because it's the smallest Isaac Lab task
    that exercises the full dex_rl + buffer + IPC + torchrun stack.
    Each run takes ~60-90s of which ~40s is Isaac Sim warmup.
  - ``--max_iterations 3`` keeps each run under ~90s total. The test
    isn't a learning-quality check; it's an orchestration smoke test.
  - Two GPUs are required: one learner rank per GPU is the minimum
    config that actually goes through ``torch.distributed.run`` (the
    failing path). Single-GPU bypasses torchrun entirely.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
import torch

from dex_scale.cluster.commands.wait_ready import run_wait_ready


# ---------------------------------------------------------------------
# Test config — tuned for fastest E2E coverage of the failing path.
# ---------------------------------------------------------------------
_TASK = "Isaac-Cartpole-Direct"
_TOTAL_ENVS = 1024
_ENVS_PER_ROLLOUT = 512
_MAX_ITERATIONS = 3                # enough that learner emits iter lines
_POOL_READY_TIMEOUT = 300.0        # workers + Isaac Sim warmup (IL3 boots in ~90-120s)
_RUN_TIMEOUT = 300.0               # per-submission training timeout


def _free_port() -> int:
    """Get an OS-assigned free port for ``--http_port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _http_get_json(url: str, timeout: float = 5.0) -> dict | None:
    """GET ``url`` and parse JSON. Returns ``None`` on connection error
    so callers can poll without exception spam."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None


def _http_post_json(url: str, body: dict, timeout: float = 30.0) -> dict:
    """POST JSON; raises on HTTP error (any 4xx/5xx is a test failure)."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _wait_for_pool_ready(http_port: int, *, want_workers: int,
                          deadline: float) -> None:
    """Block until the pool can actually take a job.

    Delegates to the readiness check the launch path and CI use, so passing
    here means the same thing it means to ``dex_scale launch``: workers are
    booted, idle and placeable.
    """
    timeout = max(deadline - time.time(), 0.0)
    if run_wait_ready([f"localhost:{http_port}"], timeout=timeout,
                      min_workers=want_workers) != 0:
        raise TimeoutError(
            f"Pool not ready after {_POOL_READY_TIMEOUT}s "
            f"(expected {want_workers} workers)")


def _submit_orchestrator(
    http_port: int,
    *,
    name: str,
    run_name: str,
) -> str:
    """POST ``/run`` and return the dex_server-assigned process name."""
    body = {
        "script_path": "dex_scale.runners.single_task_orchestrator",
        "args": [
            "--learner", "dex_rl",
            "--rollout", "dex_rl",
            "--task", _TASK,
            "--total_envs", str(_TOTAL_ENVS),
            "--envs_per_rollout", str(_ENVS_PER_ROLLOUT),
            "--seed", "42",
            "--learner_gpu", "cuda:0",
            "--learner_gpu", "cuda:1",
            "--rollout_gpu", "cuda:0",
            "--rollout_gpu", "cuda:1",
            "--run_name", run_name,
            "--experiment_name", "resub_test",
            # Both are required downstream; one horizon across both rollouts.
            "--capacity_slots", str(_TOTAL_ENVS),
            "--learner_batch_slots", str(_TOTAL_ENVS),
            "--task_args", f"num_updates={_MAX_ITERATIONS}",
            # Talks back to the same dex_server for rollout dispatch.
            "--dex_server_port", str(http_port),
        ],
        "name": name,
        "show_output": False,
    }
    resp = _http_post_json(
        f"http://127.0.0.1:{http_port}/run", body, timeout=30.0)
    proc = resp.get("process") or {}
    process_name = proc.get("name") or name
    return process_name


def _wait_for_script_exit(http_port: int, process_name: str,
                           deadline: float) -> dict:
    """Poll ``/scripts/<name>`` until the process is no longer running.
    Returns the final status dict for assertion."""
    base = f"http://127.0.0.1:{http_port}"
    last_status: dict = {}
    while time.time() < deadline:
        status = _http_get_json(f"{base}/scripts/{process_name}")
        if status:
            last_status = status
            running = status.get("running")
            if running is False:
                return status
        time.sleep(3.0)
    raise TimeoutError(
        f"Script {process_name!r} did not exit within {_RUN_TIMEOUT}s. "
        f"Last status: {last_status}")


def _fetch_logs(http_port: int, process_name: str) -> str:
    """Pull stdout+stderr for the named script — used in failure
    messages so the regression is debuggable from the test output."""
    base = f"http://127.0.0.1:{http_port}"
    blob = _http_get_json(f"{base}/scripts/{process_name}/logs")
    if not blob:
        return "<logs unavailable>"
    return (blob.get("stdout", "") + "\n--- stderr ---\n"
            + blob.get("stderr", ""))


# ---------------------------------------------------------------------
# The actual test
# ---------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.slow
def test_dex_server_back_to_back_submissions():
    """Two consecutive POST /run submissions to the same long-running
    dex_server must both complete successfully.

    Failure shape on regression (matches 2026-06-05 log):
        Run 2's learner log contains
        ``RendezvousConnectionError`` or
        ``TCPStore.cpp:138 ... recvValueWithTimeout failed``
        and exits before emitting any ``[N/M]`` iter line.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if torch.cuda.device_count() < 2:
        pytest.skip("Need at least 2 GPUs (one learner rank each)")

    http_port = _free_port()
    pool_proc: subprocess.Popen | None = None

    try:
        # ---- Step 1: Start the worker pool (the prod dex_server) ----
        pool_cmd = [
            sys.executable, "-m", "dex_scale.runners.worker_pool",
            "--gpus", "0:1", "1:1",
            "--http_port", str(http_port),
        ]
        pool_proc = subprocess.Popen(
            pool_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        # ---- Step 2: Wait for the pool's HTTP API + workers ----
        deadline = time.time() + _POOL_READY_TIMEOUT
        _wait_for_pool_ready(http_port, want_workers=2, deadline=deadline)

        # ---- Step 3: Run 1 — cold start ----
        proc1 = _submit_orchestrator(
            http_port,
            name="run1",
            run_name="resub_run1",
        )
        status1 = _wait_for_script_exit(
            http_port, proc1,
            deadline=time.time() + _RUN_TIMEOUT,
        )
        rc1 = status1.get("exit_code", -1)
        log1 = _fetch_logs(http_port, proc1)
        assert rc1 == 0, (
            f"Run 1 failed (rc={rc1}) — NOT the regression under test "
            f"(this is the cold-start path). Investigate baseline "
            f"orchestrator setup.\n--- logs ---\n{log1[-3000:]}")
        # Sanity: learner emitted at least one training iter line.
        assert "/3]" in log1 or "1/3" in log1, (
            f"Run 1 didn't reach any training iteration. Log tail:\n"
            f"{log1[-2000:]}")

        # ---- Step 4: Run 2 — RESUBMISSION (where prod failed) ----
        proc2 = _submit_orchestrator(
            http_port,
            name="run2",
            run_name="resub_run2",
        )
        status2 = _wait_for_script_exit(
            http_port, proc2,
            deadline=time.time() + _RUN_TIMEOUT,
        )
        rc2 = status2.get("exit_code", -1)
        log2 = _fetch_logs(http_port, proc2)

        # Detect the exact failure markers from the 2026-06-05 log.
        rendezvous_failed = (
            "RendezvousConnectionError" in log2
            or "recvValueWithTimeout failed" in log2
        )
        assert rc2 == 0, (
            f"RESUBMISSION REGRESSION: run 2 exited rc={rc2} "
            f"(rendezvous_markers={rendezvous_failed}). "
            f"This matches the 2026-06-05 dex_server failure — "
            f"a prior run's c10d store on master_port {29500} "
            f"is not being released before the next torchrun starts. "
            f"Fix in `LearnerManager`: pick a fresh port per "
            f"submission or wait for the prior store to fully exit.\n"
            f"--- run 2 log tail ---\n{log2[-3000:]}")
        assert "/3]" in log2 or "1/3" in log2, (
            f"Run 2 process exited 0 but never reached an iteration. "
            f"Log tail:\n{log2[-2000:]}")

    finally:
        # ---- Cleanup: terminate the worker pool ----
        if pool_proc and pool_proc.poll() is None:
            pool_proc.terminate()
            try:
                pool_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pool_proc.kill()
                pool_proc.wait()

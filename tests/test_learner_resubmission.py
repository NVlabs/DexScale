"""Regression test for orchestrator-driven learner resubmission.

Reproduces the failure observed on 2026-06-05: a second training script
submitted to the same long-running ``dex_server`` after the first one
exited cleanly fails at the ``torch.distributed.run`` c10d rendezvous
layer with::

    [W TCPStore.cpp:138] [c10d] recvValueWithTimeout failed
        on SocketImpl(fd=3, addr=[localhost]:<X>, remote=[localhost]:29500):
        Failed to recv, got 0 bytes. Connection was likely closed.
    torch.distributed.elastic.rendezvous.api.RendezvousConnectionError:
        The connection to the C10d store has failed.

Root cause shape: the first run's TCPStore listening on
``master_port`` (default 29500) is reachable from the second run's
torchrun agent (so it tries to connect as a client instead of becoming
the new server), but the server-side handle is in an unusable state
and returns 0 bytes. This breaks resubmission against the same
``LearnerManager`` ``master_port`` regardless of why the prior store
lingered (kernel TIME_WAIT, leaked daemon process, etc).

The test directly exercises that contract using a trivial gloo
init_process_group entrypoint — no Isaac Sim, no NCCL, no GPU. Two
sequential `torch.distributed.run` invocations against the same
``rdzv_endpoint`` + ``rdzv_id``; both must exit cleanly.

If this test fails after the second run with a TCPStore /
RendezvousConnectionError, the production resubmission path is
broken — the fix is either picking a fresh ``master_port`` per
submission in :class:`LearnerManager`, or ensuring the prior store
is reliably torn down before the next run starts.
"""

from __future__ import annotations

import os
import socket
import subprocess
import textwrap
from pathlib import Path

import pytest

from dex_scale.orchestration.learner_manager import LearnerManager


def _free_port() -> int:
    """Bind a transient socket to grab an OS-assigned free port.

    Closes immediately — the port is then free for the test to bind.
    Race-y in principle (another process could claim the port between
    close and reuse) but acceptable for a local pytest run.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _write_trivial_entrypoint(tmp_path: Path) -> Path:
    """Write a tiny script that exercises the same c10d init path as
    the real learner without Isaac Sim or NCCL.

    ``init_process_group(backend="gloo")`` hits the same rendezvous
    machinery as the production NCCL path — the failure mode being
    tested is in the c10d store handshake, upstream of the backend
    selection.
    """
    script = tmp_path / "_resub_entrypoint.py"
    script.write_text(
        textwrap.dedent("""
        import os
        import torch.distributed as dist

        dist.init_process_group(backend="gloo")
        # Force one synchronous collective so the rendezvous actually
        # completes its handshake rather than just opening the socket.
        dist.barrier()
        rank = int(os.environ.get("RANK", "0"))
        print(f"[entrypoint] rank={rank} init+barrier ok", flush=True)
        dist.destroy_process_group()
    """).strip()
        + "\n"
    )
    return script


def _torchrun(
    *,
    entrypoint: Path,
    rdzv_endpoint: str,
    rdzv_id: str,
    nproc: int = 2,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess:
    """Run the production launch command with a CPU collective entrypoint."""
    master_addr, master_port = rdzv_endpoint.rsplit(":", 1)
    manager = LearnerManager(
        task="cpu-probe",
        envs_per_rollout=1,
        learner_gpus=[f"cuda:{rank}" for rank in range(nproc)],
        logdir=str(entrypoint.parent),
        buffer_name="resub-probe",
        experiment_name=rdzv_id,
        distributed=True,
        rank=0,
        world_size=1,
        master_addr=master_addr,
        master_port=int(master_port),
    )
    cmd = manager._build_command()
    runner = cmd.index("dex_scale.runners.learner")
    cmd[runner - 1 :] = [str(entrypoint)]
    cmd[cmd.index("--rdzv_conf") + 1] = "timeout=30"
    cmd[cmd.index("--redirects") + 1] = "0"
    cmd[cmd.index("--tee") + 1] = "0"
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "GLOO_SOCKET_IFNAME": "lo"},
    )


@pytest.mark.integration
def test_learner_rendezvous_supports_resubmission(tmp_path: Path):
    """Two consecutive torchrun invocations against the same endpoint
    + same rdzv_id must both succeed. This is the contract the
    production dex_server resubmission flow relies on — each new
    /run request spawns a fresh LearnerManager whose torchrun args
    re-use ``master_port`` (default 29500) and the experiment name as
    ``rdzv_id``.

    Failure shape if this regresses (matches the 2026-06-05 log)::

        run 2 stderr contains:
          - "TCPStore.cpp" + "recvValueWithTimeout failed"
          - "RendezvousConnectionError"
    """
    entrypoint = _write_trivial_entrypoint(tmp_path)
    # Use a fresh port (not 29500) so the test is hermetic — a port
    # held by some other process on the dev box would otherwise make
    # this test flaky in a way that is NOT the regression under test.
    port = _free_port()
    rdzv_endpoint = f"localhost:{port}"
    # Same rdzv_id across runs — matches production where
    # experiment_name (e.g. "ant_training") is the rdzv_id and stays
    # constant across resubmissions of the same experiment.
    rdzv_id = "resub_test"

    # --- Run 1: cold start — this torchrun agent becomes the c10d store server.
    result1 = _torchrun(
        entrypoint=entrypoint,
        rdzv_endpoint=rdzv_endpoint,
        rdzv_id=rdzv_id,
    )
    assert result1.returncode == 0, (
        f"Run 1 failed unexpectedly (rc={result1.returncode}). "
        f"This is NOT the regression under test — investigate the "
        f"baseline torchrun setup.\n"
        f"--- stdout ---\n{result1.stdout}\n--- stderr ---\n{result1.stderr}"
    )

    # --- Run 2: resubmission — this is where the regression triggers.
    result2 = _torchrun(
        entrypoint=entrypoint,
        rdzv_endpoint=rdzv_endpoint,
        rdzv_id=rdzv_id,
    )

    # Detect the exact failure shape from the production log so the
    # diagnosis is unambiguous when this test catches the regression.
    rendezvous_broken = (
        "RendezvousConnectionError" in result2.stderr
        or "recvValueWithTimeout failed" in result2.stderr
        or "TCPStore" in result2.stderr
        and "failed" in result2.stderr.lower()
    )
    assert result2.returncode == 0, (
        f"Run 2 (resubmission) failed (rc={result2.returncode}). "
        f"Rendezvous-broken markers found: {rendezvous_broken}. "
        f"This matches the 2026-06-05 dex_server resubmission failure: "
        f"the prior run's c10d store at {rdzv_endpoint} was not torn "
        f"down before the second run attached. Fix is in "
        f"`LearnerManager` — pick a fresh master_port per submission, "
        f"or ensure the prior store exits before the next run starts.\n"
        f"--- run 2 stdout ---\n{result2.stdout}\n"
        f"--- run 2 stderr (tail) ---\n{result2.stderr[-2000:]}"
    )

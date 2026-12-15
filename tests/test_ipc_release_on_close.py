"""IPC ref-counter release on TensorStore.close().

The creator-side close() must release and unlink the producer's CUDA IPC
ref-counter shm (/dev/shm/torch_<pid>_*) with no warning, and be idempotent
(the buffer's unlink() re-enters close()).
"""

import glob
import multiprocessing as mp
import os
import subprocess
import sys
from multiprocessing.connection import Connection
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from dex_scale.replay_buffers import StorageTensorSpec, TensorStore


def _producer_shms() -> set[str]:
    return set(glob.glob(f"/dev/shm/torch_{os.getpid()}_*"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + /dev/shm")
def test_close_releases_producer_refcounter(capsys: pytest.CaptureFixture[str]) -> None:
    torch.cuda.init()
    before = _producer_shms()

    tm = TensorStore("test_ipc_release", timesteps=4, num_slots=8, device="cuda:0", create=True)
    tm.create_core_tensors(obs_shape=(32,), action_shape=(8,))
    tm.create_extra_tensors([StorageTensorSpec(name="value", shape=(1,), dtype="float32")])
    tm.enable_cuda_ipc()

    tm.close()
    assert "Failed to release IPC handle" not in capsys.readouterr().out
    # This tm leaves no producer ref-counter shm behind (order-independent:
    # prior tests' shms stay in `before`, so the subset check ignores them).
    assert _producer_shms() <= before, "close() leaked a producer ref-counter shm"

    tm.close()  # unlink() re-enters close(); must not warn or double-release
    assert "Failed to release IPC handle" not in capsys.readouterr().out


def _replace_imported_clients(name: str) -> None:
    torch.cuda.set_device(0)
    for _ in range(3):
        client = TensorStore(name, timesteps=4, num_slots=8, device="cuda:0", create=False)
        try:
            client.attach_via_ipc()
            assert tuple(client.get_core_tensor("observations").shape) == (4, 8, 32)
        finally:
            client.close()


def _hold_imported_client(name: str, pipe: Connection) -> None:
    torch.cuda.set_device(0)
    client = TensorStore(name, timesteps=4, num_slots=8, device="cuda:0", create=False)
    try:
        client.attach_via_ipc()
        pipe.send("attached")
        command = pipe.recv()
        if command == "verify":
            torch.testing.assert_close(
                client.get_core_tensor("observations"), torch.full((4, 8, 32), 9.0, device="cuda:0")
            )
            pipe.send("verified")
            command = pipe.recv()
        assert command == "close"
    finally:
        client.close()
        pipe.close()


def _concurrent_clients(name: str, owner: TensorStore) -> None:
    context = mp.get_context("spawn")
    pipes = [context.Pipe() for _ in range(2)]
    processes = [context.Process(target=_hold_imported_client, args=(name, child)) for _, child in pipes]
    try:
        for process, (_, child) in zip(processes, pipes, strict=True):
            process.start()
            child.close()
        for parent, _ in pipes:
            assert parent.poll(20), "client did not attach"
            assert parent.recv() == "attached"
        pipes[0][0].send("close")
        processes[0].join(20)
        assert processes[0].exitcode == 0
        owner.get_core_tensor("observations").fill_(9)
        torch.cuda.synchronize()
        pipes[1][0].send("verify")
        assert pipes[1][0].poll(20), "surviving client did not read the updated payload"
        assert pipes[1][0].recv() == "verified"
        pipes[1][0].send("close")
        processes[1].join(20)
        assert processes[1].exitcode == 0
    finally:
        for process, (parent, _) in zip(processes, pipes, strict=True):
            if process.is_alive():
                process.terminate()
            process.join(10)
            parent.close()


def _reusable_export_process(scenario: str) -> None:
    """Check final cleanup inside a fresh producer, including interpreter exit."""
    torch.cuda.set_device(0)
    before = _producer_shms()
    name = f"test_ipc_reattach_release_{uuid4().hex}"
    owner = TensorStore(name, timesteps=4, num_slots=8, device="cuda:0")
    owner.create_core_tensors(obs_shape=(32,), action_shape=(8,))
    owner.enable_cuda_ipc()
    try:
        if scenario == "sequential":
            client = mp.get_context("spawn").Process(target=_replace_imported_clients, args=(name,))
            try:
                client.start()
                client.join(30)
                assert client.exitcode == 0, "sequential IPC clients did not close cleanly"
            finally:
                if client.is_alive():
                    client.terminate()
                client.join(10)
        elif scenario == "concurrent":
            _concurrent_clients(name, owner)
        else:
            raise ValueError(scenario)
    finally:
        owner.close()
        owner.close()
        Path(f"/tmp/{name}_cuda_handles.pkl").unlink(missing_ok=True)
    assert _producer_shms() <= before, "reattachment leaked producer IPC counter shared memory"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + /dev/shm")
@pytest.mark.parametrize("scenario", ["sequential", "concurrent"])
def test_repeated_attachments_release_producer_without_exit_warning(scenario: str) -> None:
    # The CUDA IPC warning is emitted during interpreter shutdown, after pytest
    # capture ends. A fresh producer also makes shared-memory cleanup observable.
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from test_ipc_release_on_close import _reusable_export_process; _reusable_export_process(sys.argv[1])",
            scenario,
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Producer process has been terminated" not in completed.stderr, completed.stderr
    assert "Failed to release IPC handle" not in completed.stdout, completed.stdout

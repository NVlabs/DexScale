"""Fresh Python job processes from a persistent CPU-only Torch forkserver."""

from __future__ import annotations

import multiprocessing as mp
import os
import runpy
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.reduction import DupFd
from typing import IO, Protocol

WARM_ENV = "DEX_SCALE_WARM_LEARNERS"
COLD_ENV = "DEX_SCALE_COLD_LEARNERS"


class _DetachableFD(Protocol):
    def detach(self) -> int: ...


def _detach_fd(descriptor: _DetachableFD) -> int:
    return descriptor.detach()


@dataclass
class _PassFD:
    fd: int

    def __reduce__(self) -> tuple[Callable[[_DetachableFD], int], tuple[_DetachableFD]]:
        # Reduce while Process.start is serializing: DupFd then uses the
        # forkserver's descriptor transfer, not a separate resource-share server.
        return _detach_fd, (DupFd(self.fd),)


def _watch_creator(owner_fd: int | None = None) -> None:
    creator = mp.parent_process()
    if creator is None:
        raise RuntimeError("Warm child has no creator sentinel")

    def watch() -> None:
        wait([creator.sentinel] if owner_fd is None else [creator.sentinel, owner_fd])
        os.kill(os.getpid(), signal.SIGKILL)

    threading.Thread(target=watch, name="job-creator", daemon=True).start()


def prepare_job_environment(env: Mapping[str, str], owner_fd: int | None = None) -> None:
    """Apply job-specific environment before any CUDA or task imports."""
    os.environ.clear()
    os.environ.update(env)
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("Warm learner inherited an initialized CUDA runtime")
    threads = env.get("MKL_NUM_THREADS") or env.get("OMP_NUM_THREADS")
    if threads is not None:
        torch.set_num_threads(int(threads))
    _watch_creator(owner_fd)


def _run_python(
    command: list[str],
    env: dict[str, str],
    cwd: str,
    paths: list[str],
    stdout_fd: int,
    stderr_fd: int,
    ready: Connection,
    new_session: bool,
    owner_fd: int | None,
) -> None:
    from dex_scale.utils.job_processes import register_current_job, unregister_current_job
    from dex_scale.utils.learner_preload import PRELOAD_PID

    if PRELOAD_PID == os.getpid():
        raise RuntimeError("Warm jobs require a preloaded learner broker")

    if new_session:
        os.setsid()
    for target, descriptor in ((1, stdout_fd), (2, stderr_fd)):
        os.dup2(descriptor, target)
        os.close(descriptor)
    # The forkserver's Python streams are buffered for its own environment.
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
    sys.stderr.reconfigure(line_buffering=True, write_through=True)
    os.chdir(cwd)
    sys.path[:] = paths
    prepare_job_environment(env, owner_fd)
    register_current_job()
    ready.send(True)
    ready.close()
    try:
        if command[1] == "-m":
            sys.argv = [command[2], *command[3:]]
            runpy.run_module(command[2], run_name="__main__", alter_sys=True)
        else:
            sys.argv = command[1:]
            runpy.run_path(command[1], run_name="__main__")
    finally:
        unregister_current_job()


def _preload_ready(pipe: Connection) -> None:
    from dex_scale.utils.learner_preload import PRELOAD_PID

    pipe.send(PRELOAD_PID)
    pipe.close()


def warm_learner_imports(timeout: float = 120.0) -> int:
    """Start/preload once at serve time, before rollouts compete for CPU."""
    mp.set_forkserver_preload(["dex_scale.utils.learner_preload"])
    context = mp.get_context("forkserver")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_preload_ready, args=(send,))
    try:
        process.start()
        send.close()
        if not receive.poll(timeout):
            raise TimeoutError("Timed out preloading learner Torch imports")
        preload_pid = receive.recv()
        if preload_pid == process.pid:
            raise RuntimeError("A forkserver was already running without the learner preload; restart DexScaleServer")
        process.join(timeout)
        if process.exitcode != 0:
            raise RuntimeError(f"Learner preload probe exited with {process.exitcode}")
        return preload_pid
    finally:
        if process.pid is not None and process.is_alive():
            process.kill()
            process.join()
        receive.close()
        send.close()
        process.close()


class WarmProcess:
    """The process operations used by DexScaleServer and LearnerManager.

    Each job has a new PID, session, environment and fresh module state. Only the
    forkserver's CPU Torch imports survive. Control waits observe real process
    exit; they cannot mistake a reusable worker's idle state for an IPC drain.
    """

    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str],
        cwd: str | None = None,
        stdout: IO[str] | int = subprocess.PIPE,
        stderr: IO[str] | int = subprocess.PIPE,
        start_new_session: bool = True,
        owner_fd: int | None = None,
    ) -> None:
        if command[0] != sys.executable or len(command) < 2:
            raise ValueError("Warm processes require the current Python interpreter")
        self.args = command
        self.stdout: IO[str] | None = None
        self.stderr: IO[str] | None = None
        self._returncode: int | None = None
        context = mp.get_context("forkserver")
        receive, send = context.Pipe(duplex=False)
        child_fds = []
        self._process = None
        try:
            descriptors = []
            for name, stream in (("stdout", stdout), ("stderr", stderr)):
                if stream == subprocess.PIPE:
                    read_fd, write_fd = os.pipe()
                    setattr(self, name, os.fdopen(read_fd, "r", encoding="utf-8", errors="replace"))
                    child_fds.append(write_fd)
                    descriptors.append(_PassFD(write_fd))
                else:
                    descriptors.append(_PassFD(stream if isinstance(stream, int) else stream.fileno()))
            paths = list(dict.fromkeys([*env.get("PYTHONPATH", "").split(os.pathsep), *sys.path]))
            self._process = context.Process(
                target=_run_python,
                args=(
                    command,
                    env,
                    cwd or os.getcwd(),
                    paths,
                    *descriptors,
                    send,
                    start_new_session,
                    None if owner_fd is None else _PassFD(owner_fd),
                ),
            )
            self._process.start()
            self.pid = self._process.pid
            send.close()
            if not receive.poll(120.0):
                self._process.kill()
                self._process.join()
                raise TimeoutError("Warm Python child did not finish process setup")
            if receive.recv() is not True:
                raise RuntimeError("Warm child returned an invalid readiness response")
        except BaseException:
            if self._process is not None:
                if self._process.pid is not None and self._process.is_alive():
                    self._process.kill()
                    self._process.join()
                self._process.close()
            for stream in (self.stdout, self.stderr):
                if stream is not None:
                    stream.close()
            raise
        finally:
            receive.close()
            send.close()
            for descriptor in child_fds:
                os.close(descriptor)

    def poll(self) -> int | None:
        if self._returncode is None:
            code = self._process.exitcode
            if code is not None:
                self._returncode = code
                self._process.join()
                self._process.close()
        return self._returncode

    @property
    def returncode(self) -> int | None:
        return self.poll()

    def wait(self, timeout: float | None = None) -> int:
        if self.poll() is None:
            self._process.join(timeout)
        code = self.poll()
        if code is None:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return code

    def send_signal(self, sig: int) -> None:
        if self.poll() is None:
            os.kill(self.pid, sig)

    def terminate(self) -> None:
        self.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.send_signal(signal.SIGKILL)

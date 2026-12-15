"""Track job descendants across reparenting and torchrun process groups."""

import json
import os
import time
from pathlib import Path

import psutil

JOB_TOKEN_ENV = "DEX_SCALE_JOB_TOKEN"


def _registry() -> Path:
    return Path(f"/tmp/dex-scale-job-processes-{os.getuid()}")


def register_current_job() -> None:
    """Record forkserver children whose updated environment is absent from /proc.

    PID birth time fences reuse. Registration precedes any job/CUDA imports, so
    ordinary server cleanup can find warm children after creator death as well.
    """
    token = os.environ.get(JOB_TOKEN_ENV)
    if not token:
        return
    directory = _registry()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    process = psutil.Process()
    path = directory / f"{process.pid}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"pid": process.pid, "created": process.create_time(), "token": token}))
    temporary.replace(path)


def unregister_current_job() -> None:
    (_registry() / f"{os.getpid()}.json").unlink(missing_ok=True)


def job_processes(token: str) -> list[psutil.Process]:
    """Find live processes carrying this server-assigned job identity."""
    if not token:
        raise ValueError("Job token must not be empty")
    result = []
    for process in psutil.process_iter():
        try:
            if process.pid == os.getpid() or process.uids().real != os.getuid():
                continue
            if process.status() == psutil.STATUS_ZOMBIE:
                continue
            if process.environ().get(JOB_TOKEN_ENV) == token:
                result.append(process)
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            continue
    seen = {process.pid for process in result}
    for path in _registry().glob("*.json"):
        try:
            record = json.loads(path.read_text())
            process = psutil.Process(record["pid"])
            if process.create_time() != record["created"] or process.status() == psutil.STATUS_ZOMBIE:
                path.unlink(missing_ok=True)
                continue
            if (record["token"] == token and process.pid != os.getpid() and process.pid not in seen
                    and process.uids().real == os.getuid()):
                result.append(process)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            path.unlink(missing_ok=True)
        except (FileNotFoundError, psutil.AccessDenied):
            continue
    return result


def stop_job_processes(token: str, timeout: float = 4.0) -> bool:
    """Terminate token-owned survivors; rescan to catch children spawned during exit."""
    for force in (False, True):
        deadline = time.monotonic() + timeout
        while True:
            processes = job_processes(token)
            if not processes:
                return True
            for process in processes:
                try:
                    if force:
                        process.kill()
                    else:
                        process.terminate()
                except psutil.NoSuchProcess:
                    pass
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            psutil.wait_procs(processes, timeout=min(remaining, 0.1))
    return not job_processes(token)

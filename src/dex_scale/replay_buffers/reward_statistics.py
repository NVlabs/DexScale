"""Node-local cumulative reward snapshots, independent of replay allocations.

Files live with experiment artifacts, not an allocation's disposable IPC files.
A collector owns one UUID for its environment lifetime. Atomic replacement and a
sequence check make retries idempotent. Only local learner rank zero contributes
this node's snapshot to the global learner collective. No per-step file I/O.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import socket
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import torch
from dex_rl.core.reward_statistics import RewardStatisticsSource, combine_reward_moments


def statistics_directory(config: dict) -> Path:
    if not all(config.get(key) for key in ("logdir", "run_name", "buffer_name")):
        raise ValueError("collector reward statistics require logdir, run_name and buffer_name")
    # Node-local ownership also holds when the artifact directory is shared by hosts.
    node = hashlib.sha256(f"{socket.gethostname()}:{config['buffer_name']}".encode()).hexdigest()[:24]
    return Path(config["logdir"]) / config["run_name"] / "collector_reward_statistics" / node


class RewardStatisticsStore(RewardStatisticsSource):
    def __init__(self, directory: Path, *, session_id: str, descriptor: dict, owner: bool = True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.owner = owner
        self._last_count = 0.0
        self._read_lock = threading.Lock()
        header = {"version": 1, "session_id": session_id, "statistics": descriptor}
        with self._lock():
            path = self.directory / "manifest.json"
            if path.exists():
                if json.loads(path.read_text()) != header:
                    raise ValueError("collector reward statistics configuration/session mismatch")
            else:
                self._write(path, header)

    @contextmanager
    def _lock(self):
        with (self.directory / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _write(self, path: Path, value: dict) -> None:
        # A reader sees either whole version, never a partly written JSON document.
        fd, name = tempfile.mkstemp(dir=self.directory, prefix=".pending-")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(value, stream, allow_nan=False)
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def publish(self, collector: str, sequence: int, moments: torch.Tensor, *, task: int) -> None:
        if len(collector) != 32 or any(c not in "0123456789abcdef" for c in collector):
            raise ValueError("collector must be a UUID hex incarnation")
        values = moments.detach().cpu().tolist()
        if (
            len(values) != 4
            or not all(math.isfinite(v) for v in values)
            or values[0] < 0
            or values[2] < 0
            or values[3] < 0
            or sequence < 0
        ):
            raise ValueError("invalid collector reward moments")
        record = {"sequence": sequence, "task": task, "moments": values}
        path = self.directory / f"{collector}.json"
        with self._lock():
            if path.exists():
                previous = json.loads(path.read_text())
                if sequence < previous["sequence"]:
                    return  # A late retry cannot replace newer cumulative statistics.
                if sequence == previous["sequence"]:
                    if record != previous:
                        raise ValueError("conflicting reward snapshot for the same sequence")
                    return
                if values[0] < previous["moments"][0] or task != previous["task"]:
                    raise ValueError("collector statistics reset without a new incarnation")
            self._write(path, record)

    def read(self) -> torch.Tensor:
        with self._read_lock:
            return self._read_snapshot()

    def _read_snapshot(self) -> torch.Tensor:
        total = torch.zeros(4, dtype=torch.float64)
        if not self.owner:
            return total
        # Atomic files preserve individual snapshots; no global stop-the-world
        # snapshot is required. A concurrent publication appears now or next read.
        for path in sorted(self.directory.glob("*.json")):
            if path.name == "manifest.json":
                continue
            values = json.loads(path.read_text())["moments"]
            row = torch.tensor(values, dtype=torch.float64)
            if row.shape != (4,) or not torch.isfinite(row).all() or (row[[0, 2, 3]] < 0).any():
                raise ValueError(f"invalid reward statistics in {path.name}")
            total = combine_reward_moments(total, row)
        if float(total[0]) < self._last_count:
            raise RuntimeError("collector reward statistics history disappeared during the experiment")
        self._last_count = float(total[0])
        return total

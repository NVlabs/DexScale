"""Bounded per-slot worker logs, including native stdout and stderr."""

from __future__ import annotations

import json
import logging
import re
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import BinaryIO, TextIO

from pydantic import JsonValue


def capture_stream(pipe: BinaryIO, path: Path, console: TextIO, *, max_bytes: int = 5 * 1024 * 1024) -> None:
    """Tee a process pipe, retaining two rotations; bound even unterminated lines."""
    handler = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=2, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
    except OSError as exc:
        print(f"[WorkerPool] Cannot record {path}: {exc}", file=console, flush=True)
    try:
        for chunk in iter(lambda: pipe.readline(65536), b""):
            text = chunk.decode("utf-8", errors="replace")
            try:
                console.write(text)
                console.flush()
            except (OSError, ValueError):
                pass  # A disconnected console must not block the worker's pipe.
            if handler is not None:
                handler.emit(logging.LogRecord("worker", logging.INFO, "", 0, text.rstrip("\n"), (), None))
    finally:
        pipe.close()
        if handler is not None:
            handler.close()


def tail_worker_log(directory: Path, gpu: int, worker_index: int, stream: str, tail: int) -> list[str]:
    """Read bounded tails across rotations in chronological order."""
    if stream not in ("stdout", "stderr") or not 1 <= tail <= 10000 or gpu < 0 or worker_index < 0:
        raise ValueError("Require stdout/stderr, nonnegative GPU/worker index, and tail between 1 and 10000")
    path = directory / f"gpu{gpu}_worker{worker_index}.{stream}.log"
    lines: deque[str] = deque(maxlen=tail)
    for suffix in (".2", ".1", ""):
        try:
            with Path(str(path) + suffix).open() as source:
                lines.extend(line.rstrip("\n") for line in source)
        except FileNotFoundError:
            continue  # Rotation can rename a file while a tail request is reading.
    return list(lines)


def experiment_worker_logs(
    log_root: Path, script_name: str, *, worker_directory: Path, tail: int, stream: str
) -> list[dict[str, JsonValue]]:
    """Resolve worker slots from the saved experiment, including completed jobs.

    Slot logs span jobs and respawns. They are diagnostic tails, not an archive of
    one experiment; the caller must label them accordingly.
    """
    if not re.fullmatch(r"[\w.-]+", script_name) or script_name in (".", ".."):
        raise ValueError("Invalid script name")
    run_name = re.sub(r"_rank\d+$", "", script_name)
    state = json.loads((log_root / "experiments" / run_name / "orchestrator.json").read_text())
    slots = set()
    for rollout in state["rollouts"]:
        index = rollout.get("worker_index")
        if index is None:
            raise ValueError("Experiment has no saved worker indices; restart with updated dex-scale to record them")
        slots.add((int(rollout["gpu"].split(":")[-1]), int(index)))
    return [
        {"slot": f"{gpu}:{index}", "lines": tail_worker_log(worker_directory, gpu, index, stream, tail)}
        for gpu, index in sorted(slots)
    ]

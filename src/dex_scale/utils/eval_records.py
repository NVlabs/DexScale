# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Per-run evaluation records — the file contract between the evaluator script,
``/server/state`` and the dashboard.

Layout under a run directory (``<logdir>/<run_name>``)::

    eval/eval.json          {"schema_version": 1, "records": [...]}, oldest first
    eval/clips/<name>.mp4   clips a record references by bare file name

``metrics.json`` keeps its single writer (learner rank 0); evaluations land in
their own file so the two never race. Appends take a file lock because an
on-demand evaluation may overlap a scheduled one.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
EVAL_DIRNAME = "eval"
EVAL_FILENAME = "eval.json"
CLIPS_DIRNAME = "clips"

# dex-rl CheckpointManager periodic names: last_<run>_ep_<update>_rew_<r>.pth
_PERIODIC_ITERATION = re.compile(r"_ep_(\d+)_rew_")


@dataclass
class EvalRecord:
    """One completed (or failed) evaluation of one checkpoint."""

    record_id: str
    checkpoint: str
    iteration: int | None
    task: str
    num_envs: int
    num_episodes: int
    env_steps: int
    elapsed_s: float
    ep_rew_mean: float | None
    ep_len_mean: float | None
    info_means: dict[str, float]
    success_key: str | None
    success_rate: float | None
    clips: list[str]
    wandb_logged: bool
    status: str = "ok"
    error: str | None = None
    worker: dict[str, Any] | None = None
    timestamp: float = field(default_factory=time.time)
    #: "evaluation" (statistics) or "clip" (recorder segment, no headline metric).
    kind: str = "evaluation"
    policy_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def eval_dir(run_dir: str | os.PathLike) -> Path:
    return Path(run_dir) / EVAL_DIRNAME


def clips_dir(run_dir: str | os.PathLike) -> Path:
    return eval_dir(run_dir) / CLIPS_DIRNAME


def eval_file(run_dir: str | os.PathLike) -> Path:
    return eval_dir(run_dir) / EVAL_FILENAME


def new_record_id(iteration: int | None) -> str:
    """Unique per record: concurrent scheduled and on-demand evaluations share seconds."""
    stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    return f"iter{iteration}_{stamp}" if iteration is not None else f"eval_{stamp}"


def checkpoint_iteration(path: str | os.PathLike) -> int | None:
    """Training update baked into a dex-rl periodic checkpoint name, else None."""
    match = _PERIODIC_ITERATION.search(Path(path).name)
    return int(match.group(1)) if match else None


def find_latest_checkpoint(run_dir: str | os.PathLike) -> tuple[str, int | None] | None:
    """Newest periodic checkpoint under ``<run_dir>/nn`` as ``(path, iteration)``.

    ``final_checkpoint.txt`` exists only after a completed run, so the live
    pointer is the newest ``last_*.pth`` by modification time.
    """
    nn_dir = Path(run_dir) / "nn"
    if not nn_dir.is_dir():
        return None
    # Iteration breaks mtime ties: checkpoints written within one filesystem timestamp
    # granule must still resolve to the newest one.
    candidates = sorted(nn_dir.glob("last_*.pth"), key=lambda p: (p.stat().st_mtime, checkpoint_iteration(p) or -1))
    if not candidates:
        return None
    newest = candidates[-1]
    return str(newest), checkpoint_iteration(newest)


def read_eval_records(run_dir: str | os.PathLike) -> list[dict[str, Any]]:
    """All records, oldest first; an absent file is an empty history."""
    path = eval_file(run_dir)
    if not path.exists():
        return []
    with open(path) as f:
        payload = json.load(f)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {payload.get('schema_version')!r} != {SCHEMA_VERSION}")
    return list(payload.get("records") or [])


def append_eval_record(run_dir: str | os.PathLike, record: EvalRecord | dict[str, Any]) -> Path:
    """Append one record atomically (lock, read-modify-write, tmp + rename)."""
    entry = record.to_dict() if isinstance(record, EvalRecord) else dict(record)
    directory = eval_dir(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = eval_file(run_dir)
    lock_path = directory / (EVAL_FILENAME + ".lock")
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            records = read_eval_records(run_dir)
            records.append(entry)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "records": records}, indent=1))
            os.replace(tmp, path)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return path


def eval_summary(run_dir: str | os.PathLike) -> dict[str, Any] | None:
    """What ``/server/state`` embeds per run: latest record plus a compact history.

    None when the run has never been evaluated, so consumers can hide the section.
    """
    records = read_eval_records(run_dir)
    if not records:
        return None
    evaluations = [r for r in records if r.get("kind", "evaluation") != "clip"]
    latest = evaluations[-1] if evaluations else None
    with_clips = [r for r in records if r.get("clips")]
    latest_clip = with_clips[-1] if with_clips else None
    history = [
        {
            "record_id": r.get("record_id"),
            "iteration": r.get("iteration"),
            "success_rate": r.get("success_rate"),
            "ep_rew_mean": r.get("ep_rew_mean"),
            "status": r.get("status", "ok"),
            "timestamp": r.get("timestamp"),
        }
        for r in evaluations
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "count": len(evaluations),
        "clip_count": len(records) - len(evaluations),
        "latest": latest,
        "history": history,
        "clips": list(latest_clip.get("clips") or []) if latest_clip else [],
        "latest_clip": (
            {
                "record_id": latest_clip.get("record_id"),
                "policy_version": latest_clip.get("policy_version"),
                "timestamp": latest_clip.get("timestamp"),
            }
            if latest_clip
            else None
        ),
        "success_key": latest.get("success_key") if latest else None,
    }

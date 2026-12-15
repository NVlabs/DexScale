# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""On-demand clip requests and the recorder's cadence rule.

Requests are small JSON files under ``<run_dir>/eval/record_requests``; the CLI, the
DexScaleServer route and the dashboard write them, the dormant recorder consumes them
oldest first. Kept free of simulator imports so hosts and tests can use it anywhere.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from dex_scale.utils import eval_records

REQUESTS_DIRNAME = "record_requests"


def clip_due(version: int, last_recorded: int | None, every_versions: int) -> bool:
    """First attach records immediately; afterwards every ``every_versions`` policy versions."""
    if last_recorded is None:
        return True
    return version - last_recorded >= every_versions


def requests_dir(run_dir: str | Path) -> Path:
    return eval_records.eval_dir(run_dir) / REQUESTS_DIRNAME


def write_record_request(run_dir: str | Path, *, video_length: int | None = None, note: str | None = None) -> Path:
    """Queue an on-demand clip."""
    if video_length is not None and video_length <= 0:
        raise ValueError(f"video_length must be positive, got {video_length}")
    directory = requests_dir(Path(run_dir).resolve())
    if directory.resolve() != directory:
        raise ValueError("recorder request directory points outside its selected run directory")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1e6):06d}"
    path = directory / f"{stamp}.json"
    payload: dict[str, Any] = {"requested_at": time.time()}
    if video_length is not None:
        payload["video_length"] = int(video_length)
    if note:
        payload["note"] = note
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)
    return path


def take_record_request(run_dir: str | Path) -> dict[str, Any] | None:
    """Pop the oldest pending request, or None."""
    directory = requests_dir(run_dir)
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            bad = path.with_suffix(".bad")
            path.replace(bad)
            print(f"[Recorder] ignoring unreadable record request {path.name} ({exc!r}); kept as {bad.name}")
            continue
        path.unlink(missing_ok=True)
        payload["request_file"] = path.name
        return payload
    return None


def park_failed_request(run_dir: str | Path, request: dict[str, Any], error: BaseException) -> Path:
    """Keep an operator's request whose clip failed, with the error, under ``failed/``."""
    directory = requests_dir(run_dir) / "failed"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (request.get("request_file") or f"request_{int(time.time())}.json")
    path.write_text(json.dumps({**request, "error": repr(error)}, indent=2))
    return path


def pending_requests(run_dir: str | Path) -> int:
    directory = requests_dir(run_dir)
    return len(list(directory.glob("*.json"))) if directory.is_dir() else 0

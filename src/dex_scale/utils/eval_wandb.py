# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Log evaluation metrics and clips into a run's training W&B run from another process.

The learner (rank 0) writes ``<run_dir>/wandb_url.txt``; evaluators and the clip
recorder resume that run by id and log ``Eval/*`` rows keyed by ``update`` so they
chart against training. Clips go in as ``Eval/Video/<clip stem>``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_WANDB_URL = re.compile(r"https?://[^/]+/(?P<entity>[^/]+)/(?P<project>[^/]+)/runs/(?P<run_id>[^/?#]+)")


def wandb_run_ref(run_dir: str | Path) -> tuple[str, str, str] | None:
    """``(entity, project, run_id)`` from the learner's ``wandb_url.txt``, else None."""
    url_file = Path(run_dir) / "wandb_url.txt"
    if not url_file.exists():
        return None
    url = url_file.read_text().strip()
    match = _WANDB_URL.search(url)
    if not match:
        raise ValueError(f"{url_file}: unrecognized W&B URL {url!r}")
    return match.group("entity"), match.group("project"), match.group("run_id")


class TrainingRunAttachment:
    """A second writer on the training run; init on first log, finish on close."""

    def __init__(self, ref: tuple[str, str, str]) -> None:
        self._ref = ref
        self._run = None

    @classmethod
    def from_run_dir(cls, run_dir: str | Path) -> TrainingRunAttachment | None:
        ref = wandb_run_ref(run_dir)
        return cls(ref) if ref is not None else None

    def log(self, payload: dict[str, Any], clips: list[Path] = (), *, fps: int = 30) -> None:
        import wandb

        if self._run is None:
            entity, project, run_id = self._ref
            self._run = wandb.init(entity=entity, project=project, id=run_id, resume="allow", reinit=True)
        row = dict(payload)
        for clip in clips:
            row[f"Eval/Video/{Path(clip).stem}"] = wandb.Video(str(clip), fps=fps, format="mp4")
        self._run.log(row)

    def close(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None

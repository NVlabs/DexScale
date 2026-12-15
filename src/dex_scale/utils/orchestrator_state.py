"""Locate a running experiment's orchestrator state file (``logs/experiments/<run>/orchestrator.json``)."""

from __future__ import annotations

import glob
from pathlib import Path


def state_file(experiment_name: str) -> Path:
    """Exact run directory first, else the newest ``<experiment_name>_*`` run; the expected path if neither exists."""
    from dex_scale.utils.paths import project_root

    if not experiment_name or experiment_name in (".", "..") or any(
        char in experiment_name for char in ("/", "\\", "\0")
    ):
        raise ValueError("experiment name must be a single non-empty directory name")

    logs_dir = (project_root() / "logs" / "experiments").resolve()

    def checked_state_file(run_dir: Path) -> Path:
        resolved_run = run_dir.resolve()
        resolved_state = (run_dir / "orchestrator.json").resolve()
        if resolved_run != run_dir or resolved_run.parent != logs_dir or resolved_state.parent != resolved_run:
            raise ValueError("experiment state points outside its run directory")
        return resolved_state

    exact = checked_state_file(logs_dir / experiment_name)
    if exact.exists():
        return exact
    matches = sorted(
        logs_dir.glob(f"{glob.escape(experiment_name)}_*/orchestrator.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return checked_state_file(matches[0].parent) if matches else exact

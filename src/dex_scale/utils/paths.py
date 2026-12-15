"""Shared path utilities used across learners, rollouts and orchestration.

Single source of truth for "where does this run write its files."
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict


def project_root() -> Path:
    """Checkout root that ``logs/`` lives under (the parent of ``src/``)."""
    return Path(__file__).resolve().parents[3]


def checkout_import_root(checkout: str) -> str:
    """The directory ``add_path`` puts first on ``sys.path`` for a dependency checkout.

    ``<checkout>/src`` when it holds any regular package (a ``src/<name>/__init__.py``), else the
    checkout itself, without checking that anything there is importable. ``add_path`` names a
    checkout, not a package, so this rule cannot ask which package the caller wants: with
    packages in both places ``src/`` wins, and a ``src/`` holding only namespace packages or loose
    modules is not an import root. Where the package is known, ``start_dex_server.sh`` and
    ``revision_pins._import_root`` check for it by name.

    The package check, not ``src/`` merely existing, matters after a branch switch moves the
    package back to the checkout root: the untracked files left under ``src/`` (assets,
    ``__pycache__``) would otherwise make it a namespace of those leftovers.
    """
    src = Path(checkout) / "src"
    if src.is_dir() and any((child / "__init__.py").is_file() for child in src.iterdir()):
        return str(src)
    return checkout


def run_dir(config: Dict[str, Any]) -> str:
    """Resolve ``<logdir>/<run_name>`` from an algorithm config dict.

    Both :class:`Learner` and :class:`Rollout` need
    the same path — for the learner it's where the checkpoint manager
    writes ``nn/`` and ``configs/dex_rl_exp.yaml``; for the rollout
    it's the cross-process artifact-drop directory (so files written
    on the rollout side land where the learner-side
    :class:`UploadArtifactsDir` will pick them up).

    Defaults match the orchestrator's defaults: ``logs/experiments``
    for ``logdir``, the value of ``experiment_name`` or ``run`` for
    ``run_name``.
    """
    logdir = config.get("logdir") or "logs/experiments"
    name = (
        config.get("run_name")
        or config.get("experiment_name")
        or "run"
    )
    return os.path.join(logdir, name)

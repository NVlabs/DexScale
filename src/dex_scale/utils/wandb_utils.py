# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""W&B utility functions for DexScale learners."""

from __future__ import annotations

import glob
import os
import shutil
import time
from typing import Any, Dict, Optional

try:
    import wandb
except ImportError:
    wandb = None


def setup_wandb(
    project: str,
    entity: Optional[str],
    run_name: str,
    algorithm_config: dict[str, Any] | None = None,
    sync_tensorboard: bool = True,
    rank: int = 0,
    *,
    notes: Optional[str] = None,
    tags: Optional[list] = None,
    group: Optional[str] = None,
    replay_buffer_config: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
):
    """Initialize W&B. Only rank 0 initializes in distributed training.

    ``run_id`` pins the run identity: a relaunch under the same id rejoins that run
    (``resume="allow"``) instead of creating a new one.

    ``notes`` / ``tags`` / ``group`` populate the standard wandb.init
    fields of the same name — searchable / filterable in the wandb UI.
    Matches the field set on :class:`dex_scale.cluster.config.WandbConfig`
    and the dex_rl :class:`WandbLogger` for cross-layer consistency.

    ``replay_buffer_config`` is the dex_scale data-plane setup (buffer size,
    envs-per-rollout, sync strategy, GPU placement) — logged under a nested
    ``replay_buffer`` config key so a run's staleness/overlap regime is visible in
    the UI instead of buried in the raw launch argv.
    """
    if algorithm_config is None:
        raise TypeError("setup_wandb requires algorithm_config")
    if wandb is None:
        print("[Learner] wandb not installed, skipping W&B tracking")
        return

    if rank != 0:
        print(f"[Learner] Rank {rank}: Skipping W&B initialization (only rank 0 logs)")
        return

    # CI (or any caller) can surface extra run metadata as W&B *config*
    # columns by exporting DEX_WANDB_PARAM_<key> env vars — each becomes a
    # filterable/sortable config field (e.g. ci_branch, ci_commit,
    # dep_dex) instead of being buried in the notes blob. No-op
    # when none are set, so non-CI runs are unaffected.
    _prefix = "DEX_WANDB_PARAM_"
    _ci_params = {k[len(_prefix) :]: v for k, v in os.environ.items() if k.startswith(_prefix)}
    config = dict(algorithm_config)
    if replay_buffer_config:
        config["replay_buffer"] = replay_buffer_config
    if _ci_params:
        config.update(_ci_params)

    started = time.monotonic()
    wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        config=config,
        sync_tensorboard=sync_tensorboard,
        monitor_gym=True,
        notes=notes,
        tags=tags,
        group=group,
        settings=wandb.Settings(program="run_learner.py", disable_git=True),
        **({"id": run_id, "resume": "allow"} if run_id else {}),
    )
    # History row zero is startup, not an update. An explicit training axis
    # preserves iteration zero when the first real update arrives afterward.
    wandb.define_metric("Training/iteration")
    wandb.define_metric("*", step_metric="Training/iteration")
    wandb.define_metric("Startup/*", step_metric="Startup/elapsed_s")
    wandb.log({"Startup/state": "initialized", "Startup/elapsed_s": time.monotonic() - started}, commit=True)


def update_wandb_config(config: Optional[Dict[str, Any]], rank: int = 0):
    """Overlay ``config`` on the run config: values the framework resolved after
    :func:`setup_wandb` snapshotted the YAML, so ``allow_val_change`` for keys the
    snapshot already holds. Rank 0 only; no-op without a run or an overlay."""
    if wandb is None or rank != 0 or not config:
        return
    try:
        if wandb.run is None:
            return
        wandb.config.update(config, allow_val_change=True)
    except Exception as e:
        print(f"[Learner] Failed to update W&B config: {e}")


def log_to_wandb(metrics: Dict[str, float], step: int):
    """Log metrics to W&B if active."""
    if wandb is None:
        return
    try:
        if wandb.run is not None:
            wandb.log({"Training/iteration": step, **metrics})
    except Exception:
        pass


def get_wandb_url() -> Optional[str]:
    """URL of the active W&B run, or None when W&B is absent or not initialised."""
    if wandb is None or wandb.run is None:
        return None
    return wandb.run.url


def release_wandb_run() -> dict[str, str] | None:
    """Flush the current writer before another learner resumes the same run."""
    if wandb is None or wandb.run is None:
        return None
    identity = {"id": wandb.run.id, "project": wandb.run.project, "entity": wandb.run.entity}
    # Handoff cannot acknowledge success after a failed flush.
    wandb.run.finish()
    return identity


def resume_wandb_run(identity: dict[str, str]) -> None:
    """Adopt the previous learner's run without creating a second run identity."""
    if wandb is None:
        raise RuntimeError("Cannot resume the learner's W&B run: wandb is not installed")
    wandb.init(
        id=identity["id"],
        project=identity["project"],
        entity=identity["entity"],
        resume="must",
        sync_tensorboard=False,
        settings=wandb.Settings(program="run_learner.py", disable_git=True),
    )


def upload_run_config(logdir: str, run_name: str, rank: int = 0) -> bool:
    """Upload the orchestrator's full launch config to W&B as a run file.

    The orchestrator writes ``dex_scale_launch_config.yaml`` (every data-plane
    knob, GPU layout, seed, task_args it received) into ``logdir/run_name/``; the
    learner owns the W&B run, so it uploads that file here for complete provenance
    — no curated key list to drift. Rank 0 only; no-op if the file isn't there.
    """
    if wandb is None or rank != 0:
        return False
    try:
        if wandb.run is None:
            return False
    except Exception:
        return False
    src = os.path.join(logdir, run_name, "dex_scale_launch_config.yaml")
    if not os.path.isfile(src):
        return False
    try:
        wandb.save(src, base_path=os.path.dirname(src), policy="now")
        print(f"[Learner] Uploaded launch config to W&B: {os.path.basename(src)}")
    except Exception as e:
        print(f"[Learner] Failed to upload launch config to W&B: {e}")
        return False
    # The config mirror is a convenience for the W&B UI; the file above is the record. W&B
    # rejects nested artifact references (a `wandb-artifact://` checkpoint ref), so those
    # are stored as plain text, and a mirror failure never costs the file.
    try:
        import yaml

        with open(src) as source:
            launch_config = yaml.safe_load(source)
        wandb.config.update({"dex_scale": _plain_text_refs(launch_config)}, allow_val_change=True)
    except Exception as e:
        print(f"[Learner] Launch config uploaded as a file only; W&B config mirror failed: {e}")
    return True


_ARTIFACT_SCHEMES = ("wandb-artifact://", "wandb-client-artifact://")


def _plain_text_refs(value):
    """Recursively turn W&B artifact URIs into plain strings W&B's config accepts nested."""
    if isinstance(value, dict):
        return {k: _plain_text_refs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain_text_refs(v) for v in value]
    if isinstance(value, str) and value.startswith(_ARTIFACT_SCHEMES):
        return "ref:" + value
    return value


def upload_checkpoint(logdir: str, run_name: str, rank: int = 0):
    """Upload the latest checkpoint to W&B as a run file.

    Finds the latest ``last_*.pth`` in ``logdir/run_name/nn/`` and uploads
    as ``checkpoints/latest.pth``. One copy per run — no storage bloat.
    """
    if wandb is None or rank != 0:
        return
    try:
        if wandb.run is None:
            return
    except Exception:
        return

    nn_dir = os.path.join(logdir, run_name, "nn")
    if not os.path.isdir(nn_dir):
        return

    last = sorted(glob.glob(os.path.join(nn_dir, "last_*.pth")), key=os.path.getmtime)
    all_pth = sorted(glob.glob(os.path.join(nn_dir, "*.pth")), key=os.path.getmtime)
    ckpt_path = last[-1] if last else all_pth[-1] if all_pth else None
    if ckpt_path is None:
        return

    try:
        save_dir = os.path.join(wandb.run.dir, "checkpoints")
        os.makedirs(save_dir, exist_ok=True)
        dest = os.path.join(save_dir, "latest.pth")
        metadata = os.path.splitext(ckpt_path)[0] + "_meta.pkl"
        metadata_dest = os.path.splitext(dest)[0] + "_meta.pkl"
        if not os.path.isfile(metadata) and os.path.exists(metadata_dest):
            raise RuntimeError("Refusing to replace latest checkpoint without its matching metadata sidecar")
        if os.path.isfile(metadata):
            shutil.copy2(metadata, metadata_dest)
        shutil.copy2(ckpt_path, dest)
        if os.path.isfile(metadata):
            wandb.save(metadata_dest, base_path=wandb.run.dir, policy="now")
        wandb.save(dest, base_path=wandb.run.dir, policy="now")
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        print(f"[Learner] Uploaded checkpoint to W&B: {os.path.basename(ckpt_path)} ({size_mb:.1f}MB)")
    except Exception as e:
        print(f"[Learner] Failed to upload checkpoint to W&B: {e}")


def finish_wandb_sync():
    """Synchronously flush + close the W&B run. Call from learner
    on_shutdown so the upload completes inside the main-process
    lifetime (the orchestrator's process-alive check waits on it)."""
    if wandb is None:
        return
    try:
        if wandb.run is None:
            return
        wandb.run.finish()
        print("[Learner] ✓ W&B run finished (data synced)")
    except Exception as e:
        print(f"[Learner] Warning: error finishing W&B run: {e}")

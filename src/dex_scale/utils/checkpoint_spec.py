"""Checkpoint specs shared by the orchestrator runners, the learner, play/eval and the policy library."""

import fcntl
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dex_rl.utils.recovery import RecoveredBundle

WANDB_ARTIFACT_SCHEME = "wandb-artifact://"
#: dex-rl's run reference, ``wandb:<entity>/<project>/<run_id>[#best]``: the run's newest
#: uploaded checkpoint, resolved by ``dex_rl.utils.checkpoint.resolve_checkpoint``.
WANDB_RUN_SCHEME = "wandb:"
CACHE_ROOT_ENV = "DEX_SCALE_DEPS_ROOT"


def is_remote_checkpoint_spec(spec: str) -> bool:
    """True for specs the learner fetches itself, so no local file is expected at parse time."""
    return spec.startswith(WANDB_ARTIFACT_SCHEME) or spec.startswith(WANDB_RUN_SCHEME)


def own_run_checkpoint(entity: str, project: str, run_id: str, *, seed: int | None = None) -> "RecoveredBundle | None":
    """Return dex-rl's verified recovery bundle, or None on proven absence.

    The manifest pins the checkpoint and its sidecars together. Missing manifests,
    partial uploads and lookup failures must not silently become fresh starts.
    """
    from dex_rl.utils.logger import WandbConfig, effective_run_identity
    from dex_rl.utils.recovery import own_run_checkpoint as recover

    identity = effective_run_identity(WandbConfig(enabled=True, entity=entity, project=project, run_id=run_id))
    return recover(identity, seed=None if seed == -1 else seed)


def resolve_checkpoint_spec(spec: str, cache_root: str) -> str:
    """Turn a checkpoint spec into a local path.

    ``wandb-artifact://<entity>/<project>/<artifact>:<alias>/<file>`` resolves the alias to the
    artifact version it names now and downloads that version into
    ``<cache_root>/wandb_artifacts/by_identity/<entity>/<project>/<artifact>/<version>``, returning the file
    inside it; anything else is returned unchanged as a local path.

    Every learner rank of a node resolves the same spec at the same moment, and a sibling job may
    resolve the same alias after it moved. Each resolved version therefore gets its own immutable
    directory keyed by the artifact's full identity: the download runs once per node under an
    exclusive file lock, lands in a staging directory and is renamed into place, and a published
    directory is never removed or replaced, so its existence is its completeness, a rank never
    reads a sibling's half-written file, and a moved alias cannot pull a directory out from under
    a job that is still reading it.

    Raises:
        ValueError: If the artifact spec lacks the ``entity/project/name:alias/file`` shape, or the
            W&B client reports no version for the resolved artifact.
    """
    if spec.startswith(WANDB_RUN_SCHEME):
        # dex-rl owns run references and their per-node flock cache (``cache_root`` is not used).
        from dex_rl.utils.checkpoint import resolve_checkpoint

        return resolve_checkpoint(spec)
    if not spec.startswith(WANDB_ARTIFACT_SCHEME):
        return spec
    parts = spec[len(WANDB_ARTIFACT_SCHEME) :].split("/", 3)
    if len(parts) != 4 or ":" not in parts[2]:
        raise ValueError(
            f"checkpoint {spec!r} must look like {WANDB_ARTIFACT_SCHEME}<entity>/<project>/<artifact>:<alias>/<file>"
        )
    entity, project, name_alias, file_in_artifact = parts
    name = name_alias.split(":", 1)[0]
    import wandb

    artifact = wandb.Api().artifact(f"{entity}/{project}/{name_alias}")
    version = getattr(artifact, "version", None) or getattr(artifact, "id", None)
    if not version:
        raise ValueError(f"checkpoint {spec!r}: the W&B client reports no version for {entity}/{project}/{name_alias}")
    root_dir = Path(cache_root) / "wandb_artifacts" / "by_identity" / entity / project / name
    target = root_dir / str(version)
    final = target / file_in_artifact
    if final.is_file():  # published directories are immutable: present means complete
        return str(final)
    root_dir.mkdir(parents=True, exist_ok=True)
    with open(root_dir / f"{version}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if not final.is_file():
                staging = root_dir / f"{version}.partial-{os.getpid()}"
                shutil.rmtree(staging, ignore_errors=True)
                artifact.download(root=str(staging))
                os.replace(staging, target)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return str(final)


def default_cache_root() -> str:
    """Where remote checkpoints land for a caller without a deps root of its own: the learner's
    ``DEX_SCALE_DEPS_ROOT``, else ``/tmp``."""
    return os.environ.get(CACHE_ROOT_ENV, "/tmp")


def localize_checkpoint(spec: str) -> str:
    """``resolve_checkpoint_spec`` into the default cache.

    Local paths pass through unchanged; dex-rl ``wandb:`` run refs resolve through dex-rl's own
    downloader into its per-node cache. A frozen policy-library
    snapshot (``wandb-artifact://.../nn/<file>``) mirrors a run directory, so once it is on disk
    play, eval and replay pins find ``configs/dex_rl_exp.yaml`` and the launch config beside
    ``nn/`` exactly as they do for a local checkpoint.
    """
    return resolve_checkpoint_spec(spec, default_cache_root())

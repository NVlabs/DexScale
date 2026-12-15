# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Experiment configuration classes for DexScale cluster management.

Experiment files are Python modules that define a `config` variable:

    from dex_scale.cluster.config import ExperimentConfig, Dep, ...

    config = ExperimentConfig(
        name="kuka_depth_ddp",
        tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
        ...
    )

Configs are validated at import time and serialize to JSON for logging.
"""

from __future__ import annotations

import json
import os as _os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from dex_scale.utils.startup_budgets import (
    LEARNER_READY_TIMEOUT_S,
    PG_TIMEOUT_S,
    RDZV_TIMEOUT_S,
    STARTUP_TIMEOUT_S,
    budget,
)
from dex_scale.utils.storage_paths import (
    require_absolute_path,
    require_dataset_target,
    require_relative_path,
    require_single_dir_name,
    require_storage_uri,
)
from dex_scale.utils.surgery_metadata import ObsStatChoice


def _default_deps_root() -> str:
    """``deps_root`` default — honors ``$DEX_SCALE_DEPS_ROOT`` for local dev.

    A local CLI launching onto OSMO does not inherit the server's environment,
    so its fallback must match the workspace installed by start_dex_server.sh.
    Local workers use ``DEX_SCALE_DEPS_ROOT=/home/me/Development`` or an
    explicit ``--set deps_root=...`` override.
    """
    return _os.environ.get("DEX_SCALE_DEPS_ROOT", "/dex_ws")

from dex_scale.lifecycle import HookSpec


def _task_args_tokens(args: dict[str, object]) -> list[str]:
    """Preserve nulls inside CLI values consumed as YAML by the learner or rollout."""
    tokens = []
    for key, value in args.items():
        if value is None or isinstance(value, (dict, list)):
            rendered = json.dumps(value)
        else:
            rendered = str(value)
        tokens.append(f"{key}={rendered}")
    return tokens


def _check_dataset_name(name: str) -> str:
    require_single_dir_name(name, "Dataset name")
    return name


def _check_dataset_uri(uri: str) -> str:
    require_storage_uri(uri)
    return uri


def _check_dataset_target(target: str | None) -> str | None:
    if target is not None:
        require_dataset_target(target)
    return target


def _check_symlink_to(path: str | None) -> str | None:
    if path is not None:
        require_absolute_path(path, "symlink_to")
    return path


def _check_symlink_subpath(path: str | None) -> str | None:
    if path is not None:
        require_relative_path(path, "symlink_subpath")
    return path


class OsmoDataset(BaseModel):
    """An OSMO dataset that must be present on each DexScaleServer.

    Maps to a runtime ``osmo data download`` invocation. Use this
    for orphan datasets that aren't tied to a specific :class:`Dep`
    (e.g. shared task assets used by multiple experiments).

    For the common case where a dataset belongs to a single dep —
    e.g. ``my-dataset`` lives inside
    ``my-project/data/`` — use :class:`DepDataset` on
    the ``Dep`` instead. The relative-path form is shorter and
    refactor-safe.
    """

    name: str
    """Local dataset directory name, e.g. ``"my-dataset"``."""

    uri: str
    """Required storage URI for OSMO 6.4, e.g. ``s3://bucket/data/``.
    Service-side dataset names are not resolved by this CLI."""

    target: Optional[str] = None
    """Absolute parent directory on the remote. The download runner
    creates a ``<name>/`` directory inside, so the dataset itself lands
    at ``<target>/<name>/``. When ``None`` (default), inherits the
    parent :class:`ExperimentConfig`'s ``deps_root`` — the dataset
    lands alongside the deps. Override only when you need the data
    to live somewhere else."""

    symlink_to: Optional[str] = None
    """Absolute path on the remote where a symlink to the downloaded
    asset should be created, without ``..`` components. ``None`` skips the symlink step."""

    symlink_subpath: Optional[str] = None
    """Relative sub-path without ``..`` inside the downloaded dataset that ``symlink_to`` points
    at (e.g. ``"data"`` when the dataset wraps its
    useful content in a ``data/`` sub-folder). When
    ``None``, the symlink points at the dataset root."""

    _check_name = field_validator("name")(_check_dataset_name)
    _check_uri = field_validator("uri")(_check_dataset_uri)
    _check_target = field_validator("target")(_check_dataset_target)
    _check_link = field_validator("symlink_to")(_check_symlink_to)
    _check_subpath = field_validator("symlink_subpath")(_check_symlink_subpath)


class DepDataset(BaseModel):
    """An OSMO dataset attached to a specific :class:`Dep`.

    Sugar over :class:`OsmoDataset` for the common case where the
    symlink target lives **inside** the dep's tree. Instead of:

        OsmoDataset(
            symlink_to="/dex_ws/my-project/data/my-dataset",
            ...
        )

    you write:

        Dep(path="my-project", branch="release/1.0.0",
            osmo_datasets=[
                DepDataset(
                    name="my-dataset",
                    uri="s3://bucket/my-dataset/",
                    symlink_relative="data/my-dataset",
                    symlink_subpath="data",
                ),
            ])

    The ``<deps_root>/my-project/`` prefix comes from the parent
    Dep + the config's ``deps_root`` at resolve-time, so renaming the
    dep doesn't break the dataset's symlink path AND a local-dev
    ``--set deps_root=/home/me/dev`` routes both the dep AND the
    dataset to the same tree (no hardcoded ``/workspace``).
    """

    name: str
    """Local dataset directory name."""

    uri: str
    """Required storage URI — see :attr:`OsmoDataset.uri`."""

    symlink_relative: str
    """Symlink target relative to the parent Dep's resolved path, without ``..`` components.
    Combined with ``<deps_root>/<dep.path>`` to form the absolute
    symlink_to path."""

    symlink_subpath: Optional[str] = None
    """Sub-path inside the downloaded dataset — see
    :attr:`OsmoDataset.symlink_subpath`."""

    target: Optional[str] = None
    """Absolute parent directory for the download. When ``None``
    (default), inherits the parent :class:`ExperimentConfig`'s
    ``deps_root`` — i.e. the dataset lands alongside the dep on disk.
    Override only when you need the data to live somewhere else
    (e.g. a separate SSD for large assets)."""

    _check_name = field_validator("name")(_check_dataset_name)
    _check_uri = field_validator("uri")(_check_dataset_uri)
    _check_target = field_validator("target")(_check_dataset_target)
    _check_subpath = field_validator("symlink_subpath")(_check_symlink_subpath)

    @field_validator("symlink_relative")
    @classmethod
    def _check_relative(cls, path: str) -> str:
        require_relative_path(path, "symlink_relative")
        return path


class Dep(BaseModel):
    """A git dependency that must be installed on each DexScaleServer node."""

    path: str
    """Repo directory name (e.g. 'dex'). Resolved against deps_root."""

    repo: str = ""
    """Short repo name or full URL for cloning (optional)."""

    branch: str = "main"
    """Git branch to check out when no immutable commit is pinned."""

    commit: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{40}$")
    """Full commit SHA; checked out detached, independent of branch movement."""

    osmo_datasets: list[DepDataset] = []
    """OSMO datasets needed by this dep. Each becomes an
    ``osmo data download`` + ``ln -sfn`` step at setup time.
    Symlinks are anchored to this Dep's resolved path."""


class DepsConfig(BaseModel):
    """Existing task checkouts to update during collector replacement, without installs."""

    model_config = ConfigDict(extra="forbid")
    deps_root: str = Field(default_factory=_default_deps_root)
    deps: list[Dep] = Field(min_length=1)

    @field_validator("deps", mode="before")
    @classmethod
    def reject_unknown_dep_fields(cls, deps: list[Dep | dict[str, object]]) -> list[Dep | dict[str, object]]:
        if not isinstance(deps, list):
            raise ValueError("deps must be a list of Dep entries")
        for dep in deps:
            if isinstance(dep, dict) and set(dep) - set(Dep.model_fields):
                raise ValueError("Unknown dependency fields in DepsConfig")
        return deps

    @model_validator(mode="after")
    def validate_checkouts(self) -> DepsConfig:
        if not _os.path.isabs(self.deps_root):
            raise ValueError("deps_root must be an absolute path on the collector host")
        paths = []
        for dep in self.deps:
            if not dep.path or dep.osmo_datasets:
                raise ValueError("Replacement deps require a path and cannot install datasets")
            paths.append(_os.path.normpath(_os.path.join(self.deps_root, dep.path)))
        if len(set(paths)) != len(paths):
            raise ValueError("Replacement deps contain duplicate checkout paths")
        return self



class NodeSelectionMatch(BaseModel):
    """Auto-select nodes that match task/envs criteria."""

    mode: Literal["match"] = "match"
    task: str
    total_envs: int
    count: int
    fallback: Literal["setup", "fail"] = "setup"


@dataclass
class NodeConfig:
    """Per-node GPU + env layout for a training run.

    `colocated_gpus` is derived from the overlap between `rollout_gpus` and
    `learner_gpus` in `__post_init__`. Same GPU in both lists → that GPU hosts
    both a rollout worker and a learner DDP rank; SharedPolicy uses this
    set to enable IPC-aliasing instead of copy.
    """
    rollout_gpus: list[str]
    """GPU devices for rollout workers (e.g. ["cuda:0", "cuda:1", "cuda:2"])."""

    learner_gpus: list[str]
    """GPU devices for learner DDP ranks (e.g. ["cuda:3", "cuda:4"])."""

    envs_per_rollout: int
    """Environments per rollout worker."""

    replay_buffer: dict
    """The replay buffer, in units the experiment already knows:

        replay_buffer=dict(
            capacity_slots=81920,        # SLOTS (one slot = one env horizon); a multiple of
                                         #   envs_per_rollout (one worker's fill). One round =
                                         #   envs_per_rollout × len(rollout_gpus) slots:
                                         #   deeper pools allow more collection/update overlap.
            learner_read="zero_copy",    # | copy_out (release slots at the copy event)
            claim_locality="require",    # | prefer: a colocated writer waits for its own shard | falls through
            learner_batch_poll_interval_s=0.1,  # whole-horizon batch availability, per learner rank
            stale_timeout_s=60,          # writer-death reclaim
            metadata_lock_timeout_s=30,  # bound on the shared slot-table lock; a dead holder fails loud
            seed=None,                   # metadata draw RNG; None follows the run seed via Torch
        )

    The window layout lives in dex-rl's ``buffer.window_mode``, overridable
    through ``task_args["buffer.window_mode"]``. This block holds host mechanism.
    Replay rules — sampling, retention, flow_control,
    min_complete_slots — belong to the algorithm and live in ``algo_cfg.replay``
    (dex_rl YAML, overridable through ``task_args["algo_cfg.replay.*"]``); the
    learner publishes them with the buffer so writers run the same rules."""

    learner_batch_slots: int | None = None
    """Slots each learner rank consumes per iteration (one slot = one env horizon):
    required for a whole-horizon (slot-granular) algorithm, forbidden for a per-draw
    one, which sets ``algo_cfg.replay.min_complete_slots`` instead — validated where
    the algorithm's granularity is known, at learner start."""

    elastic: bool = False
    """Allow persistent membership changes; learner_gpus is the initial placement.

    capacity_slots is the initial node total. Each new learner adds a shard of
    that total divided by len(learner_gpus); surviving shards keep their size.
    learner_batch_slots remains per learner, so the global batch grows with n.
    """

    buffer_gpu: Optional[str] = None
    """Optional GPU override for replay buffer (defaults to learner_gpus[0] at use time)."""

    # Derived from replay_buffer in __post_init__ — the launch/orchestrator
    # plumbing reads these flat fields; the config surface is the dict above.
    capacity_slots: int = field(init=False, default=0)
    stale_timeout: Optional[float] = field(init=False, default=None)
    metadata_lock_timeout_s: Optional[float] = field(init=False, default=None)
    buffer_args: dict = field(init=False, default_factory=dict)

    rollout_policy_sync_strategy: Literal["auto", "alias", "copy"] = "auto"
    """*How* the rollout receives the learner's weights (transport). See
    docs/policy_sharing.md.
    - "alias": map the learner's weight storage directly over CUDA IPC —
      zero-copy, always current, cheapest when rollout+learner are colocated on
      one GPU. Exposes live storage, so it pairs with "shared", not "frozen".
    - "copy": hold independent inference tensors, refreshed on version bump.
      A "frozen" source guards the copy; copying live "shared" weights can
      overlap optimizer writes.
    - "auto" (default): alias if the rollout GPU is colocated with the learner's,
      else copy. ``learner_inference_policy="frozen"`` forces "copy"."""

    learner_inference_policy: Literal["shared", "frozen"] = "shared"
    """*Which* weights the rollout reads. See docs/policy_sharing.md.
    - "shared" (default): the learner's live training weights — freshest, no
      extra memory, but rollout inference races the optimizer.
    - "frozen": one published snapshot in separate storage, guarded against
      overwrite while rollouts copy it. Collection remains asynchronous.
      Forces "copy" transport; publish discipline is
      ``frozen_policy_publish``."""

    frozen_policy_publish: Literal["best_effort", "blocking"] = "best_effort"
    """Frozen-snapshot publish discipline (``learner_inference_policy="frozen"`` only).
    See docs/policy_sharing.md.
    "best_effort" (default): at publish the learner try-locks the frozen buffer; if a
    rollout is mid-read it skips publication and keeps training. "blocking" waits
    up to ``frozen_publish_drain_s`` for readers to drain before publishing, which
    can delay the learner loop; past that bound it skips like best_effort.
    Both modes wait for successful GPU snapshot copies; neither guarantees that
    every rollout consumes every published version."""

    frozen_publish_drain_s: float = 5.0
    """Seconds a "blocking" publish waits for snapshot readers to drain before it
    skips. A reader still inside its guard this long died there (the count is not
    robust to a rollout dying mid-copy), so waiting longer stalls every publish."""

    reload_modules: list[str] = field(default_factory=list)
    """Explicit task modules to reload before each submitted rollout starts."""

    rollout_stage: Literal["fresh", "reuse"] = "fresh"
    """How the incoming rollout starts. "fresh" (default) replaces the retained
    SimulationContext and USD stage before starting. "reuse" adopts a compatible
    context and stage, rebuilding environment objects; a cold worker or an
    incompatible build starts fresh. Both modes retain the successful rollout's
    simulation, stage and timeline while the worker waits for the next script."""

    p2p_queue_size: int = 100
    """Depth of the cross-GPU P2P copy queue — the communication channel between
    the sim (rollout) GPU and the replay-buffer (learner) GPU. The writer's copy
    process drains this queue; a deeper queue absorbs more in-flight copies before
    the writer has to wait. Default 100 is ample; raise it only if the P2P status
    line shows the queue pinned near full with rising Blocked/Dropped (writer
    outrunning the copy process, e.g. large image obs at high env counts)."""

    p2p_backpressure_timeout: float = 0.001
    """Seconds a writer waits for space in a full P2P copy queue before the write
    fails. The write raises rather than publishing a horizon with rows that were
    never written, so the rollout script exits and its claim is abandoned. Raise
    this (or p2p_queue_size) only when the P2P status line shows the queue pinned
    near full."""

    physics: str | dict[str, str] | None = None
    """Physics preset applied at environment construction; the task must declare it.
    A string selects it for every rollout on this node; a dict keyed by the pool
    slot ``"<gpu>:<worker_index>"`` selects per rollout. Unlisted slots and ``None``
    keep the task's own physics configuration. Every listed slot must belong to a
    discovered worker used by the run. ``dex_scale launch --physics`` overrides
    this field on every node after ``--set``. Worker startup does not select physics."""

    camera_renderer: str | dict[str, str] | None = None
    """Camera-sensor renderer selected at environment construction, in the same
    string/slot-map forms as ``physics``. Names match Isaac Lab: ``rtx``,
    ``isaacsim_rtx`` and ``newton_renderer``. Unlisted slots and ``None`` keep the
    task's own renderer. ``dex_scale launch --enable_cameras NAME`` overrides
    this field on every node after ``--set``. RTX needs a worker started with
    bare ``dex_scale serve --enable_cameras`` or a Kit viewport; Newton camera
    rendering does not. The knob is ``camera_renderer``, not ``renderer``: Isaac Lab's
    ``AppLauncher`` forwards a CLI key of that name to Kit as the RTX render mode."""

    colocated_gpus: tuple[str, ...] = field(init=False, default_factory=tuple)
    """GPUs that appear in both rollout_gpus and learner_gpus (read-only, computed in __post_init__)."""

    tasks: list[str] | None = None
    """Multi-task: the task each collector GPU runs, aligned with ``rollout_gpus``. ``None`` = the experiment's
    ``tasks`` list cycled over this node's collectors (the orchestrator default)."""

    def __post_init__(self):
        if type(self.elastic) is not bool:
            raise ValueError("NodeConfig.elastic must be a boolean")
        if not self.learner_gpus:
            raise ValueError("NodeConfig.learner_gpus must be non-empty")
        from dex_scale.utils.task_reload import validate_reload_modules
        validate_reload_modules(self.reload_modules)
        initial_learners = len(self.learner_gpus)
        if self.rollout_stage not in ("fresh", "reuse"):
            raise ValueError(f"NodeConfig.rollout_stage must be 'fresh' or 'reuse', got {self.rollout_stage!r}")
        if not isinstance(self.replay_buffer, dict):
            raise ValueError(
                "NodeConfig.replay_buffer must be a dict with at least "
                "{'capacity_slots': <slots>} — see the field docstring.")
        rb = dict(self.replay_buffer)
        if "window_mode" in rb:
            raise ValueError(
                "Set window_mode in dex-rl buffer.window_mode or "
                "task_args['buffer.window_mode'], not NodeConfig.replay_buffer.")
        try:
            capacity_slots = int(rb.pop("capacity_slots"))
        except KeyError:
            raise ValueError(
                "NodeConfig.replay_buffer is missing required key 'capacity_slots' "
                "(slots; one slot = one env horizon).") from None
        round_slots = self.envs_per_rollout * len(self.rollout_gpus)
        # Claims are one worker's fill, grid-aligned: the capacity must tile them.
        if capacity_slots < 1 or capacity_slots % self.envs_per_rollout:
            raise ValueError(
                f"replay_buffer['capacity_slots']={capacity_slots} must be a positive multiple of "
                f"envs_per_rollout={self.envs_per_rollout} (one round = {round_slots} slots; "
                f"a deeper pool allows more collection/update overlap).")
        self.capacity_slots = capacity_slots
        self.stale_timeout = rb.pop("stale_timeout_s", None)
        if self.stale_timeout is not None and not self.stale_timeout > 0:
            raise ValueError(
                f"replay_buffer['stale_timeout_s']={self.stale_timeout!r} must be > 0 seconds "
                "(a non-positive timeout would reclaim every FILLING claim at once).")
        self.metadata_lock_timeout_s = rb.pop("metadata_lock_timeout_s", None)
        if self.metadata_lock_timeout_s is not None and not self.metadata_lock_timeout_s > 0:
            raise ValueError(
                f"replay_buffer['metadata_lock_timeout_s']={self.metadata_lock_timeout_s!r} must be > 0 "
                "seconds (bound on the shared slot-table lock).")
        policy = {"retention", "flow_control", "min_complete_slots", "sampling"} & set(rb)
        if policy:
            raise ValueError(
                f"replay_buffer keys {sorted(policy)} are the algorithm's replay rules, not buffer "
                f"mechanism: set them in algo_cfg.replay (dex_rl YAML or task_args "
                f"'algo_cfg.replay.<key>') instead.")
        # Validate host settings before launch; algorithm replay plugins belong
        # to buffer assembly. round_slots carries the worker intake geometry.
        from dex_scale.replay_buffers.config import validate_buffer_mechanism
        rb["round_slots"] = round_slots
        validate_buffer_mechanism(**rb)
        self.buffer_args = rb
        if not (isinstance(self.p2p_queue_size, int) and not isinstance(self.p2p_queue_size, bool)
                and self.p2p_queue_size >= 1):
            raise ValueError(
                f"NodeConfig.p2p_queue_size={self.p2p_queue_size!r} must be a positive int "
                "(cross-GPU P2P copy-queue depth).")
        if not self.p2p_backpressure_timeout > 0:
            raise ValueError(
                f"NodeConfig.p2p_backpressure_timeout={self.p2p_backpressure_timeout!r} must be > 0 "
                "seconds (wait for space in a full P2P copy queue before the write fails).")
        if not self.frozen_publish_drain_s > 0:
            raise ValueError(
                f"NodeConfig.frozen_publish_drain_s={self.frozen_publish_drain_s!r} must be > 0 seconds "
                "(how long a blocking frozen publish waits for readers before skipping).")
        if self.learner_batch_slots is not None and self.learner_batch_slots <= 0:
            raise ValueError(
                f"NodeConfig.learner_batch_slots={self.learner_batch_slots} must be > 0 "
                f"(slots per learner rank per iteration).")
        # A rank draws its whole batch from its own shard; a batch larger than the
        # shard can never be assembled, so writers fill the buffer and then block
        # forever waiting for the learner to free slots it can never draw (deadlock).
        if self.learner_batch_slots is not None:
            slots_per_shard = self.capacity_slots // initial_learners
            if self.learner_batch_slots > slots_per_shard:
                raise ValueError(
                    f"NodeConfig.learner_batch_slots={self.learner_batch_slots} exceeds the per-shard "
                    f"capacity {slots_per_shard} (capacity_slots={self.capacity_slots} over "
                    f"{initial_learners} learner rank(s)): a rank can never assemble a batch "
                    f"larger than its shard holds, so writers fill the buffer and then deadlock "
                    f"waiting for the learner. Set learner_batch_slots <= {slots_per_shard} "
                    f"(== is lockstep) or raise capacity_slots.")
            # Whole-horizon batches must tile the writer's allocation grid; the
            # learner re-checks this at boot for standalone launches.
            # Each rank draws from its own shard in miniblocks of
            # min(batch, fill) slots, so the batch must tile a worker fill and the
            # shard must tile the miniblock; the rank count plays no part.
            block = min(self.learner_batch_slots, self.envs_per_rollout)
            if ((self.learner_batch_slots % self.envs_per_rollout and self.envs_per_rollout % self.learner_batch_slots)
                    or slots_per_shard % block):
                raise ValueError(
                    f"NodeConfig.learner_batch_slots={self.learner_batch_slots} must be a multiple or a whole "
                    f"sub-multiple of envs_per_rollout={self.envs_per_rollout} (one worker fill), and the "
                    f"per-rank shard of {slots_per_shard} slots must tile its {block}-slot miniblocks.")
        if len(set(self.learner_gpus)) != len(self.learner_gpus):
            raise ValueError(
                f"NodeConfig.learner_gpus has duplicates: {self.learner_gpus}. "
                f"Each learner DDP rank must bind to a unique GPU.")
        if self.elastic and self.capacity_slots % (initial_learners * self.envs_per_rollout):
            raise ValueError("Every elastic learner shard must hold whole collector horizons")
        if self.buffer_gpu is not None and self.buffer_gpu not in (self.rollout_gpus + self.learner_gpus):
            warnings.warn(
                f"NodeConfig.buffer_gpu={self.buffer_gpu} is not in rollout_gpus/learner_gpus; "
                f"all buffer traffic will pay PCIe.",
                UserWarning,
            )
        # The buffer is sharded across learner GPUs; buffer_gpu (if set) must
        # be in learner_gpus, otherwise no learner rank can own it.
        if self.buffer_gpu is not None and self.buffer_gpu not in self.learner_gpus:
            raise ValueError(
                f"NodeConfig.buffer_gpu={self.buffer_gpu!r} must be in learner_gpus={self.learner_gpus}. "
                f"The buffer is sharded across learner GPUs; buffer_gpu must be one of them."
            )
        self._check_worker_preset("physics", self.physics)
        self._check_worker_preset("camera_renderer", self.camera_renderer)
        # Stable serialization is shared by launch retries and live config snapshots.
        object.__setattr__(self, "colocated_gpus",
                           tuple(sorted(set(self.rollout_gpus) & set(self.learner_gpus))))

    def _check_worker_preset(self, field_name: str, preset: str | dict[str, str] | None) -> None:
        """A rollout preset is one non-empty name, a ``{"<gpu>:<worker_index>": name}`` map
        over rollout GPUs, or None (every rollout keeps the task's default)."""
        if isinstance(preset, dict):
            rollout_gpu_ids = {gpu.split(":")[-1] for gpu in self.rollout_gpus}
            for slot, name in preset.items():
                gpu, sep, idx = str(slot).partition(":")
                if not (sep and gpu.isdigit() and idx.isdigit()):
                    raise ValueError(
                        f"NodeConfig.{field_name} key {slot!r} must be a worker slot '<gpu>:<worker_index>'.")
                if gpu not in rollout_gpu_ids:
                    raise ValueError(
                        f"NodeConfig.{field_name} slot {slot!r} is on GPU {gpu}, "
                        f"not in rollout_gpus={self.rollout_gpus}.")
                if not isinstance(name, str) or not name:
                    raise ValueError(
                        f"NodeConfig.{field_name}[{slot!r}] must be a non-empty preset name, got {name!r}.")
        elif preset is not None and (not isinstance(preset, str) or not preset):
            raise ValueError(
                f"NodeConfig.{field_name} must be a preset name, a {{'<gpu>:<worker_index>': name}} dict or None, "
                f"got {preset!r}.")

    @property
    def num_rollout_workers(self) -> int:
        """Number of rollout workers."""
        return len(self.rollout_gpus)

    @property
    def total_envs(self) -> int:
        """Total envs on this node — derived (one rollout worker per rollout GPU)."""
        return self.num_rollout_workers * self.envs_per_rollout

    @property
    def shard_devices(self) -> list[str]:
        """GPU devices that own buffer shards — one shard per learner rank.

        ``shard_devices[i]`` is the GPU owned by learner DDP rank ``i``.
        """
        return self.learner_gpus


class EvaluationConfig(BaseModel):
    """Scheduled policy evaluation on one idle rollout worker (dex_rl agents only).

    One evaluator per experiment: the orchestrator on node rank 0 watches the
    learner's periodic checkpoints and evaluates every ``every_checkpoints``-th
    one deterministically with dex-rl's ``EvaluationRunner``. Results land in
    ``<run_dir>/eval/eval.json`` (dashboard Evaluation tab) and, as ``Eval/*``
    metrics plus ``Eval/Video/*`` clips, in the training W&B run.
    ``dex_scale eval run`` triggers the same evaluator on demand.
    """

    #: Evaluate every k-th new periodic checkpoint (cadence = k * save_interval iterations).
    every_checkpoints: int = 1
    num_envs: int = 64
    #: Completed episodes per evaluation (all envs pooled).
    num_episodes: int = 64
    #: Pin the evaluator to one worker GPU (``cuda:N``); default prefers a non-learner GPU.
    gpu: Optional[str] = None
    #: Isaac Lab ``VideoRecorderCfg.source`` (``visualizer:kit``, ``sensor:NAME[:rgb|depth]``);
    #: None records nothing. Kit sources need workers started with ``serve --enable_cameras``.
    video_source: Optional[str] = None
    video_length: int = 200
    #: Step-info key reported as the headline success rate (e.g. ``in_success_region``).
    success_key: Optional[str] = None
    #: Log ``Eval/*`` and clips into the training W&B run.
    wandb: bool = True
    #: Use the node's recorder-role worker (``dex_scale serve --recorder GPU:IDX[:viz]``):
    #: it runs ``recorder_envs`` envs, attaches to the policy manager like a collector,
    #: never writes replay, streams to its visualizer, and records a clip every
    #: ``recorder_every_versions`` policy versions or on ``dex_scale eval record``.
    recorder: bool = False
    recorder_envs: int = 4
    recorder_every_versions: int = 100
    #: Recorder clip source (``sensor:NAME[:rgb|depth]`` needs no visualizer; ``visualizer:kit``
    #: needs the slot started with ``--viz GPU:IDX:kit``).
    recorder_video_source: Optional[str] = None
    recorder_video_length: int = 300


class WandbConfig(BaseModel):
    """Weights & Biases logging configuration.

    The ``description`` / ``tags`` / ``group`` triad mirrors the
    industry-standard ``wandb.init(notes=..., tags=..., group=...)``
    fields. PyTorch Lightning's ``WandbLogger``, HuggingFace
    Accelerate's ``WandbTracker``, and MLflow's "run description / run
    tags / parent run" all map onto the same three concepts — so
    surfacing them here as first-class config fields keeps dex_scale
    runs searchable in wandb the same way every other framework's are.
    """

    project: str
    entity: str
    name: Optional[str] = None

    #: Free-form description of the run — flows to ``wandb.init(notes=...)``.
    #: Shows up in the wandb UI's "notes" field; searchable / filterable.
    #: Good place to record what's being tested, links to PRs / issues,
    #: the dex_rl branch / commit, etc. Cmd: pre-launch sanity-check the
    #: description and you have a self-documenting run list.
    description: Optional[str] = None

    #: Tags for filtering / grouping in the wandb UI. Standard pattern:
    #: short snake-case strings (``"distill"``, ``"vision"``, ``"ddp"``).
    #: One run can carry many tags.
    tags: list[str] = []

    #: Run group — collects related runs (e.g. seeds of the same config,
    #: nodes of a multi-node run) under one expandable entry in wandb.
    #: ``None`` keeps each run separate.
    group: Optional[str] = None

    #: Stable W&B run id. With ``resume_own_run``, an OSMO pod defaults this to
    #: ``<OSMO_WORKFLOW_ID>-<experiment name>``; otherwise W&B draws a fresh id.
    #: A relaunch under the same explicit or recovery id rejoins the run
    #: (``wandb.init(id=..., resume="allow")``) instead of starting a new one.
    run_id: Optional[str] = None

    #: Resume from this run's verified recovery manifest and checkpoint bundle.
    #: Proven absence uses ``checkpoint`` if given, otherwise starts fresh; incomplete uploads fail.
    #: Needs a stable ``run_id`` (or ``OSMO_WORKFLOW_ID``).
    resume_own_run: bool = False

    checkpoint_artifact: bool = False
    checkpoint_artifact_freq: str = "best"
    video_log: bool = False
    video_freq: int = 5000
    video_resolution: tuple[int, int] = (256, 256)


class ExperimentConfig(BaseModel):
    """
    Top-level experiment configuration.

    Defines everything needed to set up, launch, and monitor a training run
    across one or more DexScaleServer nodes.
    """

    name: str
    """Experiment name used for logging and identification."""

    tasks: list[str]
    """Isaac Lab task name(s). Single entry for single-task, multiple for multi-task.
    For multi-task, tasks are assigned to rollout workers round-robin.
    The first task is used by the learner for config loading."""

    max_num_tasks: int | None = None
    """Fixed one-hot task-ID size. Defaults to the number of distinct ``tasks``. Set it higher
    to reserve slots for tasks admitted later with ``dex_scale rollout add``; a value above 1
    runs the multi-task orchestrator even for a single authored task."""

    learner: str = "dex_rl"
    """Registered learner implementation (e.g. dex_rl)."""

    rollout: str = "dex_rl"
    """Registered rollout implementation; selected independently of the learner."""

    @model_validator(mode="before")
    @classmethod
    def resolve_implementations(cls, values: object) -> object:
        """Fill default implementations before validating the config."""
        if not isinstance(values, Mapping):
            return values
        from dex_scale.utils.role_selection import resolve_roles

        values = dict(values)
        if "agent" in values:
            raise ValueError(
                "ExperimentConfig.agent was split into learner= and rollout=; pydantic would "
                f"otherwise drop it silently and leave both roles on their defaults "
                f"({cls.model_fields['learner'].default!r}), whatever agent= asked for.")
        for role in ("learner", "rollout"):
            if role in values and values[role] is None:
                raise ValueError(f"{role} must be a non-empty registered name")
        learner, rollout = resolve_roles(learner=values.get("learner"), rollout=values.get("rollout"))
        values.update(learner=learner, rollout=rollout)
        return values

    runner: Optional[str] = None
    """Orchestrator entry point, as a dotted module name started with
    ``python -m`` on the server (or a script path on the server's disk).
    Auto-detected if None: one task slot → ``dex_scale.runners.single_task_orchestrator``,
    several tasks or reserved slots (``max_num_tasks``) → ``dex_scale.runners.multi_task_orchestrator``."""

    @computed_field
    @property
    def resolved_runner(self) -> str:
        if self.runner:
            return self.runner
        if self.one_hot_width > 1 or self.task_slots is not None:
            return "dex_scale.runners.multi_task_orchestrator"
        return "dex_scale.runners.single_task_orchestrator"

    seed: int = 42
    """Random seed (-1 for random)."""

    master_port: int = Field(default=0, ge=0, le=65535)
    """Job rendezvous port; 0 selects an available port on the master node."""

    startup_timeout: float = STARTUP_TIMEOUT_S
    """Node-local seconds the orchestrator + learner + rollout wait during
    startup for env-info exchange, learner-buffer ready, and policy
    metadata sync. Bump this for tasks with long Isaac Sim warmup
    (asset baking, large scenes, etc.). Same default as the runners'
    ``--startup_timeout`` (``dex_scale.utils.startup_budgets``)."""

    learner_ready_timeout: float = LEARNER_READY_TIMEOUT_S
    """Fleet startup barrier deadline (s), multi-node under torchrun: every
    learner rank publishes readiness once its node's rollouts have written
    env_info and waits, on the elastic agent's store, until ALL ranks have,
    before the first torch collective. Covers env-build skew between nodes.
    With one node there is nobody to wait for: the runners forward this value
    unchanged and ``BaseOrchestrator`` (from ``--distributed`` / ``world_size``)
    turns it off. 0 disables (each node joins the process group as soon as its
    own rollouts are up). Override with ``--set learner_ready_timeout=...``."""

    rdzv_timeout: float = RDZV_TIMEOUT_S
    """torchrun c10d rendezvous JOIN window (s): every node's learner process
    must join before it expires. Covers pod-boot / launch-loop skew only
    (learners start before any env build). Override with ``--set rdzv_timeout=...``."""

    pg_timeout: float = PG_TIMEOUT_S
    """torch process-group timeout (s) for ``init_process_group`` and the
    NCCL watchdog. With the barrier on every rank reaches
    ``init_process_group`` together, so this only has to cover the
    collective itself and real hangs. Reaches the learner as
    DEXRL_PG_TIMEOUT_S (``setdefault``: an operator-set value wins); today
    the base learner's ``init_process_group`` reads it, dex-rl's
    ``DistributedContext.from_env`` does not read it yet."""

    @field_validator("startup_timeout", "rdzv_timeout", "pg_timeout")
    @classmethod
    def _positive_budget(cls, value, info):
        return budget(info.field_name, value)

    @field_validator("learner_ready_timeout")
    @classmethod
    def _ready_budget(cls, value, info):
        return budget(info.field_name, value, zero_ok=True)

    lifecycle: Literal["persistent", "clean"] = "persistent"
    """
    persistent: Isaac Sim stays alive after run, git ops skipped on re-launch.
    clean: full teardown before and after.
    """

    deps_root: str = Field(default_factory=_default_deps_root)
    """Root directory for deps. Dep paths are resolved as
    ``deps_root/dep.path`` (Python's :func:`os.path.join` handles
    absolute Dep paths correctly, so a Dep with ``path="/abs/path"``
    bypasses this entirely).

    Resolution order:

    1. Explicit value in the config (highest precedence).
    2. ``--set deps_root=...`` CLI override.
    3. ``$DEX_SCALE_DEPS_ROOT`` environment variable.
    4. ``/dex_ws`` (OSMO container default).

    For local dev, set ``export DEX_SCALE_DEPS_ROOT=$HOME/Development``
    once and every config + command picks it up.
    """

    node_selection: Optional[NodeSelectionMatch] = None
    """Auto-select nodes matching criteria. If None, servers must be passed via CLI --servers."""

    deps: list[Dep] = []
    """Git dependencies to install on each node."""

    osmo_datasets: list[OsmoDataset] = []
    """OSMO datasets that aren't tied to a specific Dep — e.g. shared
    task assets used by multiple experiments. For dep-specific
    datasets, attach a :class:`DepDataset` to the relevant
    :class:`Dep` instead (refactor-safe relative paths)."""

    asset_trees: dict[str, str] = {}
    """Commit-pinned asset trees the run reads: tree name -> pinned root
    (``hf://datasets/<org>/<repo>@<40-hex>/<folder>``) covering every task the run hosts and its agent
    config; ``dex_scale rollout add --asset_trees`` adds a later task's trees, and a name keeps one
    root for the run. Nonempty mappings require Dex for checkpoint pins, even for generic environments.
    ``dex_scale launch`` fetches each on every server; the rollouts, learner and
    evaluator prepare them before building an env or a policy (fetching a tree their host lacks),
    ``asset-tree://<tree>/<path>`` values in the agent config resolve to the prepared files, and
    learner checkpoints record the prepared pins (see :mod:`dex_scale.utils.asset_trees`)."""

    rollout_setup_scripts: list[str] = []
    """Scripts to run on rollout workers before training (e.g. register tasks).
    Passed as --rollout_setup_script to the orchestrator."""

    learner_setup_scripts: list[str] = []
    """Scripts to run on the learner before training (e.g. register networks).
    Passed as --learner_setup_script. Use for framework-specific initialization."""

    checkpoint: str | None = None
    """Learner checkpoint to restore before training (full algorithm state).
    Either a path that exists on every learner rank, or a W&B artifact file
    ``wandb-artifact://<entity>/<project>/<artifact>:<alias>/<path/inside>``
    that each rank downloads into ``<deps_root>/wandb_artifacts`` first.
    Passed as --checkpoint to the orchestrator."""

    per_node: Union[NodeConfig, list[NodeConfig]]
    """Per-node GPU and environment layout.
    Single NodeConfig: same layout for all servers.
    List of NodeConfig: one per server (must match --servers count)."""

    task_args: dict[str, object] = {}
    """
    Training overrides passed to the orchestrator as Hydra-style args.
    Keys like "env.use_camera" become "env.use_camera=True".
    """

    per_task_args: dict[str, dict[str, object]] = {}
    """Per-task overrides for multi-task training. Outer key is task name."""

    max_num_tasks: int | None = None
    """One-hot size of the orchestrator's task id (``task_id`` obs key). ``None`` = the number of distinct tasks
    (or the highest declared slot + 1 with ``task_slots``). Set it above that count to add tasks to a running
    learner later; setting it at all selects the multi-task orchestrator even for one task."""

    task_slots: dict[str, int] | None = None
    """Declared task -> one-hot slot map, the checkpoint's task ABI. Every node and every later-added collector
    uses these slots; ``rollout add`` refuses a task outside the map. With ``None``, multi-node runs share slots
    numbered by first appearance in ``tasks``. Single-node runs number their collectors' tasks (``NodeConfig.tasks``
    when set) and may admit new tasks into the reserved ``max_num_tasks`` width."""

    teacher_obs_stats: dict[str, ObsStatChoice] | None = None
    """The learner's choice, per student channel, of where a co-trained student's normalizer statistics come
    from when its collectors' ``teacher_obs_slices`` differ: ``"teacher"`` takes the one teacher span the
    collectors that report a span agree on, ``"own"`` keeps the student's own statistics. A declared channel
    uses its choice even when every collector agrees. ``None`` declares nothing, and collectors that disagree on
    a channel are refused at learner construction (see :mod:`dex_scale.utils.surgery_metadata`)."""

    hooks: list[HookSpec] = []

    #: Scheduled deterministic evaluation on a spare worker; None = on-demand only.
    evaluation: Optional[EvaluationConfig] = None
    """Agent-lifecycle hooks (see :mod:`dex_scale.lifecycle`).

    Each entry is a :class:`HookSpec(cls, args, phases)` referencing a
    :class:`Hook` subclass *directly* (no strings). The orchestrator
    encodes the list into a JSON CLI arg for the worker processes;
    each worker re-imports the class and instantiates one instance
    per spec at learner or rollout setup time.

    Example::

        from dex_scale.lifecycle import HookSpec
        from dex_scale.lifecycle.builtins import UploadArtifactsDir
        from dex_scale.integrations.dex import DeploymentArtifacts

        hooks = [
            HookSpec(DeploymentArtifacts, args={"include_workflow_yaml": True}),
            HookSpec(UploadArtifactsDir),
        ]
    """

    # pydantic v2: allow non-pydantic dataclasses (HookSpec) as field types.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Buffer/batch/sync knobs are per-node — see NodeConfig.

    wandb: Optional[WandbConfig] = None
    """W&B configuration. None disables W&B."""

    osmo_config: str = "scripts/osmo/osmo_dex_servers.json"
    """Path to OSMO server registry JSON."""

    @model_validator(mode="after")
    def validate_task_overrides(self) -> ExperimentConfig:
        unknown = set(self.per_task_args) - set(self.tasks)
        if unknown:
            raise ValueError(f"per_task_args names unknown tasks: {sorted(unknown)}")
        if self.max_num_tasks is not None and self.max_num_tasks < len(set(self.tasks)):
            raise ValueError(f"max_num_tasks ({self.max_num_tasks}) is below the number of distinct tasks "
                             f"({len(set(self.tasks))})")
        nodes = self.per_node if isinstance(self.per_node, list) else [self.per_node]
        node_tasks = [t for node in nodes for t in (node.tasks or [])]
        for node in nodes:
            if node.tasks is not None and len(node.tasks) != len(node.rollout_gpus):
                raise ValueError(f"NodeConfig.tasks has {len(node.tasks)} entries for {len(node.rollout_gpus)} rollout GPUs")
        if self.task_slots is not None:
            from dex_scale.utils.task_id import validate_task_slots

            width = validate_task_slots(self.task_slots, list(self.tasks) + node_tasks, self.max_num_tasks)
            if self.max_num_tasks is None:
                object.__setattr__(self, "max_num_tasks", width)
        else:
            unknown = sorted(set(node_tasks) - set(self.tasks))
            if unknown:
                raise ValueError(f"NodeConfig.tasks names tasks outside config.tasks (declare them in task_slots): {unknown}")
        return self

    @property
    def one_hot_width(self) -> int:
        """One-hot size the launch passes as ``--max_num_tasks``: reserved slots or the distinct authored tasks.

        Above 1 it selects the multi-task orchestrator so a task can be admitted later with ``dex_scale rollout add``.
        """
        return max(self.max_num_tasks or 0, len(set(self.tasks)))

    def node_tasks(self, rank: int) -> list[str]:
        """The task list the orchestrator on ``rank`` cycles its collectors over."""
        node = self.get_per_node(rank)
        return list(node.tasks) if node.tasks is not None else list(self.tasks)

    def resolve_dep_path(self, dep: Dep) -> str:
        """Resolve a dep's full path: deps_root / dep.path."""
        import os
        # If dep.path is already absolute, use as-is
        if dep.path.startswith("/"):
            return dep.path
        return os.path.join(self.deps_root, dep.path)

    @computed_field
    @property
    def world_size(self) -> int:
        """Number of nodes this experiment needs.

        Resolution order:
        1. ``node_selection.count`` if set — explicit override.
        2. ``len(per_node)`` if ``per_node`` is a list — the per-rank
           list IS the multi-node declaration. DDP configs (e.g.
           ``dex_distill_ddp.py``) pass one NodeConfig per
           server, so the list length is the world size.
        3. ``1`` otherwise — single-NodeConfig means single-node.
        """
        if self.node_selection is not None:
            return self.node_selection.count
        if isinstance(self.per_node, list):
            return len(self.per_node)
        return 1


    def get_per_node(self, rank: int = 0) -> NodeConfig:
        """Get the node configuration for a given rank.

        If per_node is a single NodeConfig, returns it for all ranks.
        If per_node is a list, returns the one at index ``rank``.
        """
        if isinstance(self.per_node, list):
            if rank >= len(self.per_node):
                raise ValueError(
                    f"per_node has {len(self.per_node)} entries but rank {rank} requested. "
                    f"Provide one NodeConfig per server."
                )
            return self.per_node[rank]
        return self.per_node

    def all_osmo_datasets(self) -> list[OsmoDataset]:
        """Flatten dep-attached + top-level datasets into one resolved list.

        Each :class:`DepDataset` is converted to an :class:`OsmoDataset`
        with the symlink_to path resolved against the parent Dep's
        absolute path. Top-level :class:`OsmoDataset` entries pass
        through unchanged. The result is what
        :func:`commands.setup.run_setup` iterates to dispatch
        ``osmo data download`` calls.

        Resolved item order: top-level first, then per-Dep in
        declaration order. Stable for log-output predictability.
        """
        import os
        # Resolve ``target=None`` to ``deps_root`` so both top-level
        # OsmoDataset and DepDataset land next to the deps by default.
        # That makes ``DEX_SCALE_DEPS_ROOT=$HOME/Development`` route the
        # data alongside the code in one knob.
        items: list[OsmoDataset] = []
        for ds in self.osmo_datasets:
            items.append(OsmoDataset(
                name=ds.name,
                uri=ds.uri,
                target=ds.target if ds.target is not None else self.deps_root,
                symlink_to=ds.symlink_to,
                symlink_subpath=ds.symlink_subpath,
            ))
        for dep in self.deps:
            dep_root = self.resolve_dep_path(dep)
            for ds in dep.osmo_datasets:
                items.append(OsmoDataset(
                    name=ds.name,
                    uri=ds.uri,
                    target=ds.target if ds.target is not None else self.deps_root,
                    symlink_to=os.path.join(dep_root, ds.symlink_relative),
                    symlink_subpath=ds.symlink_subpath,
                ))
        return items

    def build_task_args_list(self) -> list[str]:
        """Convert task_args dict to CLI-style list: ['key=value', ...]."""
        return _task_args_tokens(self.task_args)

    def build_per_task_args_list(self) -> list[str]:
        """Convert per_task_args to CLI-style list: ['--per_task_args', 'Task', 'k=v', ...]."""
        result = []
        for task_name, args in self.per_task_args.items():
            result.append("--per_task_args")
            result.append(task_name)
            result.extend(_task_args_tokens(args))
        return result

    def build_hooks_json(self) -> Optional[str]:
        """Serialise :attr:`hooks` to a JSON string for ``--hooks <json>``.

        Each :class:`HookSpec` becomes a ``{module, qualname, args,
        phases}`` payload (see :meth:`HookSpec.to_wire`). The worker
        rebuilds the spec list from the JSON via
        :meth:`HookSpec.from_wire`. Returns None when no hooks are
        declared so the orchestrator can skip the CLI arg entirely.
        """
        if not self.hooks:
            return None
        import json
        return json.dumps([spec.to_wire() for spec in self.hooks])

    def build_evaluation_json(self) -> Optional[str]:
        """Serialise :attr:`evaluation` for ``--evaluation <json>``; None when unset."""
        if self.evaluation is None:
            return None
        from dex_scale.orchestration.evaluation_manager import EvaluationSettings
        return EvaluationSettings(**self.evaluation.model_dump()).to_json()

    def get_servers(self) -> list[str]:
        """Resolve server addresses. Always raises — servers come from CLI --servers."""
        raise ValueError(
            "Servers are not specified in config. Pass --servers on the CLI."
        )

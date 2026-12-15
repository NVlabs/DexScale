"""Learner reads over shared GPU storage and dex-rl's replay table.

Algorithms declare TensorSpecs after environment discovery. Assembly allocates
storage, constructs this view and binds the algorithm before workers start.
Writer attachments have independent lifetimes; they use SharedGPUStorage directly.

Whole-horizon reads use ``acquire()``; window draws keep one active WindowRead.
This reader leases every source until its GPU copies complete. Per-update reports
snapshot metadata while a read is held and remain usable after release.
"""
from __future__ import annotations

import copy
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from dex_rl.buffers.compose import (check_composition, check_window_retention, probe_window_starts,
                                    validate_replay_intake)
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_buffer import _SAMPLING_STREAM
from dex_rl.buffers.slot_table import ReplayRules, Status
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import Batch, Buffer, RolloutHandle
from dex_rl.core.replay_sampler import ReplaySampler
from dex_rl.core.types import TensorSpec
from numpy.typing import NDArray

from .shared_gpu_storage import SharedGPUStorage
from .shared_metadata import STATUS_COMPLETE, STATUS_FILLING

if TYPE_CHECKING:
    from dex_rl.buffers.logical_windows import LogicalDraw

# dex_scale → dex_rl name mapping for core tensors. The SharedGPUStorage
# uses plural names (actions/rewards/dones); dex_rl algorithms expect
# singular (action/reward/done). Anything not in this map passes through.
_NAME_MAP = {"actions": "action", "rewards": "reward", "dones": "done"}

# Keys present in the experiences dict that are bookkeeping, not tensors
# the algorithm should see.
_SKIP = {"slot_indices", "horizon_length", "num_slots", "num_scalar_contributions"}

_WRITES_ARE_REMOTE = ("rollout workers write SharedGPUStorage directly; the learner-side "
                      "backing is read-only")


@dataclass
class AcquireReport:
    """What one acquire saw, read inside the block."""

    slot_indices: np.ndarray
    slot_versions: np.ndarray
    slot_times_trained: np.ndarray      # reads each acquired slot had BEFORE this one (0 = fresh)
    complete_by_shard: list[int]
    horizon: int
    num_slots: int
    contributions: int
    inserted_transitions: int           # table counters at acquisition: fresh data claimed so far
    trained_transitions: int            # ... and transitions drawn so far (replay inclusive)
    filling_slots: int                  # slots being written right now — the writers' activity
    round_slots: int
    oldest_resident_version: int | None  # over every COMPLETE slot: how deep the pool reaches back
    info: dict[str, torch.Tensor] = field(default_factory=dict)
    wait_seconds: float = 0.0


@dataclass
class DrawReport:
    """What the table shows after one per-draw update, read by the learner loop."""

    inserted_transitions: int
    trained_transitions: int
    complete_slots: int
    complete_by_shard: list[int]
    filling_slots: int
    round_slots: int
    oldest_resident_version: int | None
    newest_resident_version: int | None
    drawn_versions: np.ndarray | None   # versions of the last draw's anchors (staleness of the trained data)
    contributions: int
    info: dict[str, torch.Tensor] = field(default_factory=dict)


class GPUBatch(Batch):
    """A :class:`Batch` carrying its acquisition record."""

    def __init__(self, *args, report: AcquireReport) -> None:
        super().__init__(*args)
        self.report = report


@dataclass
class WindowRead:
    """One active draw, its source leases and cached GPU addresses."""

    anchors: np.ndarray
    span: int
    logical: LogicalDraw | None = None
    addresses: tuple[torch.Tensor, torch.Tensor] | None = None
    column_cache: tuple[torch.Tensor, int | None, torch.Tensor] | None = None


class SharedSlotBuffer(Buffer):
    """Learner view of an existing GPU buffer with an immutable tensor schema.

    The learner discovers environment information and builds the algorithm's
    TensorSpecs before creating storage. This view is constructed only after
    storage is attached; rollout workers attach independently to that storage.
    """

    def __init__(self, gpu: SharedGPUStorage, *, slots: int, block: int | None = None,
                 specs: list[TensorSpec] | None = None, obs_keys: list[str] | None = None,
                 info_specs: dict[str, dict[str, Any]] | None = None) -> None:
        if gpu.role != "owner":
            raise ValueError("SharedSlotBuffer requires the owner of the local storage shard")
        if slots < 1:
            raise ValueError(f"slots={slots} must be >= 1")
        if obs_keys is None:
            obs_keys = sorted(gpu.dict_obs_keys()) if gpu.is_dict_obs else ["obs"]
        if not obs_keys:
            raise ValueError("obs_keys must name the stored observation fields")
        super().__init__()
        self._closed = False
        self.storage = gpu
        self.T = gpu.config.timesteps
        self.N = slots
        self.window_mode = gpu.config.replay_buffer.window_mode
        self._specs = tuple(specs) if specs is not None else None
        # Batch-level specs feed ``declared_batch_keys`` through the base class's spec record.
        self._batch_specs = {s.name: s for s in (specs or ()) if not s.per_timestep and not s.time_steps}
        self.trailing_steps = {s.name: s.trailing_steps for s in (specs or ()) if s.trailing_steps}
        self._obs_keys = list(obs_keys)
        self._slots = slots
        self._block = block
        if info_specs is None:
            info_specs = {s.name.removeprefix("info_"): {"is_scalar_aggregate": True}
                          for s in gpu.config.extra_tensors if s.is_scalar_aggregate}
        self._info_specs = dict(info_specs)
        self._scalar_aggregate_names = {s.name for s in gpu.config.extra_tensors if s.is_scalar_aggregate}
        self._drawn_versions: np.ndarray | None = None
        self._held: np.ndarray | None = None
        self._caches: dict[str, dict[str, torch.Tensor]] = {k: {} for k in ("flat", "flat_rnn", "seq", "seq_rnn")}
        self._draw: WindowRead | None = None
        self._min_draw_span = 0
        self._pending_logical_releases: list[tuple[torch.cuda.Event, LogicalDraw]] = []
        self._last_window_stale_check = float("-inf")
        seed = gpu.config.replay_buffer.seed
        base = torch.initial_seed() % 2**63 if seed is None else int(seed)
        # dex-rl's local derivation: reproducible from the run seed, off torch's own stream.
        self._dp_rng = np.random.default_rng([base, _SAMPLING_STREAM, int(gpu.shard_index)])

    # ── sampling RNG (rank-shard checkpoints) ─────────────────────────────

    def sampling_rng_state(self) -> dict[str, Any]:
        """The one stream this reader draws with: the numpy generator behind slot, block and
        logical selection (window starts derive from it on the GPU; there is no device stream).
        A rank-shard checkpoint stores it so a resume continues the same draw sequence; the
        draws also depend on the shared table, which this state does not carry."""
        return {"slot": copy.deepcopy(self._dp_rng.bit_generator.state)}

    def validate_sampling_rng_state(self, state: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` unless :meth:`load_sampling_rng_state` would adopt ``state``; changes nothing."""
        self._prepare_sampling_rng_state(state)

    def load_sampling_rng_state(self, state: Mapping[str, Any]) -> None:
        """Adopt a :meth:`sampling_rng_state`, validated before the stream changes."""
        self._dp_rng = self._prepare_sampling_rng_state(state)

    def _prepare_sampling_rng_state(self, state: Mapping[str, Any]) -> np.random.Generator:
        if not isinstance(state, Mapping) or set(state) != {"slot"}:
            raise ValueError("sampling RNG state must have exactly the key 'slot'")
        rng = np.random.Generator(type(self._dp_rng.bit_generator)())
        try:
            rng.bit_generator.state = copy.deepcopy(state["slot"])
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(
                f"sampling RNG state 'slot' is not a {type(self._dp_rng.bit_generator).__name__} state: {exc}"
            ) from exc
        return rng

    def extend_info_specs(self, specs: dict) -> None:
        """Update reporting at a learner boundary; algorithm TensorSpecs stay fixed."""
        for name, spec in specs.items():
            if name not in self._info_specs and spec.get("is_scalar_aggregate"):
                if tuple(spec["shape"]) != ():
                    raise ValueError(f"Only scalar Info fields may be added: {name}")
                self._info_specs[name] = spec
                self._scalar_aggregate_names.add(f"info_{name}")

    @property
    def batch_slots(self) -> int:
        """Slots one :meth:`acquire` hands over per update -- the ``Buffer`` contract a slot-granular
        consumer reads at the bind (dex-rl checks the minibatch geometry against it under a
        recording): the ``slots`` this view was built with."""
        return self._slots

    def create_from_specs(self, specs: list[TensorSpec]) -> None:
        """Validate physical storage after the binding composition check."""
        self._ensure_open()
        if self._specs is not None and tuple(specs) != self._specs:
            raise ValueError("algorithm TensorSpecs differ from the allocated buffer schema")
        tensors = self.storage.tensor_store.get_all_tensors()
        for spec in specs:
            name = self._storage_name(spec.name, boundary=not spec.per_timestep and not spec.time_steps)
            tensor = tensors[name]
            # Recurrent initials are stored [slot, snapshot, *state] by the host.
            if spec.time_steps:
                shape = (self.storage.slots_per_shard, spec.time_steps, *spec.shape)
            elif spec.per_timestep:
                shape = (self.T + spec.trailing_steps, self.storage.slots_per_shard, *spec.shape)
            else:
                shape = (self.storage.slots_per_shard, *spec.shape)
            if tuple(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") != spec.dtype:
                raise ValueError(f"TensorSpec {spec.name!r} requires {shape} {spec.dtype}; "
                                 f"storage {name!r} has {tuple(tensor.shape)} {tensor.dtype}")
        self._specs = tuple(specs)
        self._batch_specs = {s.name: s for s in specs if not s.per_timestep and not s.time_steps}
        self.trailing_steps = {s.name: s.trailing_steps for s in specs if s.trailing_steps}

    def create_tensor(self, name, shape, dtype=torch.float32, time_steps: int = 0) -> None:
        raise NotImplementedError("shared storage has a fixed schema; declare TensorSpecs before allocation")

    @property
    def declared_keys(self) -> set[str]:
        return {s.name for s in self._specs} if self._specs is not None else self.timestep_keys

    def check_composition(self, strategy: ReplaySampler | None, consumer_granularity: str,
                          *, min_draw_span: int = 0, staleness_tolerant: bool = False,
                          consumer: str | None = None,
                          specs: Sequence[TensorSpec] | None = None) -> None:
        """Validate and bind the consumer against the attached storage."""
        self._ensure_open()
        gpu = self.storage
        replay = gpu.config.replay_buffer
        boundary_keys = self.declared_batch_keys | {
            spec.name for spec in (specs or ()) if not spec.per_timestep and not spec.time_steps}
        check_composition(strategy=strategy, replay_rules=self.replay_rules,
                          learner_read=self.learner_read, consumer_granularity=consumer_granularity,
                          staleness_tolerant=staleness_tolerant, consumer=consumer,
                          window_mode=self.window_mode, boundary_keys=boundary_keys)
        validate_replay_intake(
            consumer_granularity, replay.min_complete_slots,
            capacity_slots=gpu.slots_per_shard, horizon=self.T,
            min_draw_span=min_draw_span, window_mode=self.window_mode)
        if consumer_granularity == "window":
            self._check_replay_intake(min_draw_span, replay.min_complete_slots)
        elif consumer_granularity == "slot":
            self._check_replay_intake(min_draw_span, self._slots, whole_horizons=True)
        if consumer_granularity == "window" and self.window_mode != "logical":
            probe_window_starts(strategy if strategy is not None else UniformWindows(),
                                max_start=(self.T - 1 if self.window_mode == "trailing" else self.T - min_draw_span),
                                device=gpu.device)
        if self.window_mode == "trailing":
            length = max(gpu.config.trailing_steps.values(), default=0)
            if length < min_draw_span - 1:
                raise ValueError("algorithm must declare sufficient TensorSpec.trailing_steps")
            N = min(gpu.slot_manager.table.round_slots, gpu.slots_per_shard)
            intake = (replay.min_complete_slots + N - 1) // N
            if gpu.slots_per_shard // N < (length + self.T - 1) // self.T + 1 + intake:
                raise ValueError("each shard must hold intake, pending tails and one collecting round")
        elif self.window_mode == "logical":
            fragments = (min_draw_span + self.T - 2) // self.T + 1
            if gpu.config.max_num_slots < fragments * gpu.slot_manager.table.round_slots:
                raise ValueError("window_mode=logical capacity cannot hold one complete training window per environment")
        self._min_draw_span = min_draw_span
        gpu.slot_manager.table.bind_strategy(strategy)

    def _check_replay_intake(self, min_draw_span: int, intake_slots: int, *,
                             whole_horizons: bool = False) -> None:
        """Validate startup and refill against every learner's intake geometry."""
        gpu = self.storage
        flow = self.replay_rules.flow
        # Dependency boundary: older dex-rl installations lack this core hook.
        required_hooks = ("validate_intake", "validate_refill") if whole_horizons else ("validate_intake",)
        for hook in required_hooks:
            if not callable(getattr(flow, hook, None)):
                raise RuntimeError(
                    f"Incompatible dex-rl flow-control contract: {type(flow).__name__} lacks {hook}(). "
                    "Install the matching dex-rl companion revision with FlowControl.validate_refill "
                    "on every learner node before launching dex-scale.")
        round_slots = gpu.slot_manager.table.round_slots
        # Locality-first claims can fill the other shards before this one. An
        # elastic grid holds unregistered positions; only present shards count,
        # as of bind (growth is not re-validated against flow-control slack).
        md = getattr(gpu, "metadata", None)
        present = gpu.config.num_shards
        if md is not None and md.shard_epoch() > 0:  # owners have registered: count the present ones
            present = len(md.present_shards()) or 1
        required = (present - 1) * gpu.slots_per_shard
        required += intake_slots
        if self.window_mode == "trailing":
            length = max(gpu.config.trailing_steps.values())
            required += ((length + self.T - 1) // self.T) * round_slots
        elif self.window_mode == "logical":
            fragments = (min_draw_span + self.T - 1) // self.T
            required = max(required, fragments * round_slots)
        flow.validate_intake(required_slots=required, round_slots=round_slots)
        if whole_horizons:
            flow.validate_refill(required_slots=required, round_slots=round_slots,
                                 retention=self.replay_rules.retention)

    # ─────────────────────── training read path ───────────────────────

    @contextmanager
    def acquire_horizons(self, *, timeout: float | None = None) -> Iterator[dict[str, Any]]:
        """Lease one whole-horizon batch in the storage's field schema.

        Whole-horizon learners use this schema directly. Dex-rl's
        ``acquire`` maps the same read into its declared names. Both paths have
        this single lifetime owner, including failures during batch assembly.
        """
        self._ensure_open()
        if self._held is not None or self._draw is not None:
            raise RuntimeError("acquire while a previous read is still held")
        if self.window_mode != "default":
            raise ValueError("whole-horizon reads require window_mode=default")
        indices = self._wait_for_complete_indices(self._slots, block=self._block, timeout=timeout)
        self._held = indices
        consumed = False
        delivered = False
        try:
            result = self._horizon_data(indices)
            # Snapshot, count and reset in ONE lock cycle so the divisor matches
            # the sums; a writer commits both under the same lock.
            torch.cuda.current_stream(self.storage.device).synchronize()
            with self.storage.metadata:
                for key, value in result.items():
                    if key.startswith("info_") and isinstance(value, torch.Tensor):
                        result[key] = value.detach().clone()
                result["num_scalar_contributions"] = self.storage.scalar_contributions()
                if self._info_specs:
                    self.storage.reset_scalar_aggregates_locked(self._info_specs)
            if self.learner_read == "copy_out":
                result = self._acquire_copy_out(result)
                consumed = True
            delivered = True
            yield result
        finally:
            try:
                if not consumed:
                    torch.cuda.current_stream(self.storage.device).synchronize()
                    if delivered:
                        self.storage.slot_manager.consume_batch(indices)
                    else:
                        # An assembly failure never handed these samples to a
                        # learner; keep them resident and leave usage unchanged.
                        with self.storage.metadata:
                            self.storage.slot_manager.table.release(indices)
            finally:
                self._held = None

    @contextmanager
    def acquire(self) -> Iterator[GPUBatch]:
        t0 = time.perf_counter()
        with self.acquire_horizons() as exp:
            waited = time.perf_counter() - t0
            slot_indices = np.asarray(exp["slot_indices"])
            data = self._build_data(exp, self._obs_keys)
            T, N = int(exp["horizon_length"]), int(exp["num_slots"])
            info = {k: v for k, v in exp.items()
                    if k.startswith("info_") and isinstance(v, torch.Tensor)}
            contributions = int(exp["num_scalar_contributions"])
            # Only CPU bookkeeping runs under this lock; payload assembly and
            # CUDA completion stay outside the allocator's critical section.
            with self.storage.metadata:
                table = self.storage.slot_manager.table
                resident = table.status == Status.COMPLETE
                report = AcquireReport(
                    slot_indices=slot_indices,
                    slot_versions=np.asarray(exp["slot_policy_versions"]),
                    slot_times_trained=np.asarray(exp["slot_times_trained"]),
                    complete_by_shard=list(self.storage.slot_manager.complete_counts_by_shard()),
                    horizon=T, num_slots=N, contributions=contributions,
                    inserted_transitions=int(table.counters.inserted),
                    trained_transitions=int(table.counters.trained),
                    filling_slots=table.count(Status.FILLING), round_slots=int(table.round_slots),
                    oldest_resident_version=int(table.version[resident].min()) if resident.any() else None,
                    info=info, wait_seconds=waited)
            self.T, self.N = T, N
            yield GPUBatch(data, T, N, self.storage.device, self._caches, slot_indices, report=report)

    def peek(self) -> Batch:
        self._ensure_open()
        raise NotImplementedError(
            "SharedSlotBuffer cannot be peeked: a lock-free read over IPC slots can be torn or "
            "freed under the reader. Tests on this backing go through acquire().")

    # ─────────────────────── per-draw read path ───────────────────────

    @property
    def complete_slots(self) -> int:
        gpu = self.storage
        lo = gpu.shard_index * gpu.slots_per_shard
        return gpu.slot_manager.table.count(Status.COMPLETE, within=slice(lo, lo + gpu.slots_per_shard))

    @property
    def min_complete_slots(self) -> int | None:
        return self.storage.config.replay_buffer.min_complete_slots

    @property
    def num_transitions(self) -> int:
        return self.complete_slots * self.storage.config.timesteps

    @property
    def total_writes(self) -> int:
        """Global claimed transitions expressed in configured collection rows.

        ``inserted`` reserves transitions at claim time. Dividing by
        ``round_slots`` gives the time-row unit used by normalizer progress;
        this is not a count of published rows on the reader's shard.
        """
        gpu = self.storage
        round_slots = int(gpu.slot_manager.table.round_slots)
        return int(gpu.slot_manager.table.counters.inserted) // round_slots

    @property
    def size(self) -> int:
        """Retained nominal time rows in complete reporting rounds.

        Distinct from ``num_transitions`` (rows × round_slots). Incremental
        observation statistics use publication cursors through ``read_since``.
        """
        gpu = self.storage
        round_slots = int(gpu.slot_manager.table.round_slots)
        return (self.complete_slots // round_slots) * gpu.config.timesteps

    def recent(self, num_steps: int, keys) -> dict[str, torch.Tensor]:
        """Read this shard's newest COMPLETE slots in claim order.

        Return ``(num_steps, slots, *field)``, trimming nominal horizon rows
        to ``num_steps``. Publication order may differ from claim order.
        """
        self._ensure_open()
        gpu = self.storage
        T = gpu.config.timesteps
        need = -(-num_steps // T)
        round_slots = int(gpu.slot_manager.table.round_slots)
        with self.recent_rows(num_steps) as (rows, anchors):
            columns = torch.from_numpy(anchors - gpu.shard_index * gpu.slots_per_shard)
            columns = columns.pin_memory().to(gpu.device, non_blocking=True)
            out = self._gather_fields(rows, columns[:, None], keys)
            result: dict[str, torch.Tensor] = {}
            for k, v in out.items():
                # [M, T, *] with M = need × round_slots → rounds in order, each (T, round_slots, *) → stack along time.
                v = v.reshape(need, round_slots, T, *v.shape[2:]).permute(0, 2, 1, *range(3, v.dim() + 1))
                v = v.reshape(need * T, round_slots, *v.shape[3:])
                result[k] = v[v.shape[0] - num_steps:]
            return result

    def read_since(self, cursor: int, keys: Sequence[str], *,
                   rounds: bool = False) -> tuple[int, dict[str, torch.Tensor]]:
        """Copy unseen local publications, with cursor and source leases snapshotted together.

        ``rounds`` folds the rows into whole writer rounds, ``[num_rounds * T, N, *field]``
        in time-major per-env order with ``N`` this reader's ``slots`` -- one writer's
        ``envs_per_rollout``, the per-draw learner's read size. A publication is a writer's
        grid-aligned claim of ``N`` slots, so the shard's published slots group by
        ``slot // N`` in publication order (a claim of several blocks folds as several
        rounds). ``SlotTable.read_publications(whole_rounds=N)`` -- dex-rl's one definition
        of a whole round, shared with the local buffer -- refuses a group that is not whole
        under the allocator lock, before any lease: a shard boundary inside a round (the
        learner checks ``slots_per_shard % envs_per_rollout == 0`` at boot for a run with an
        exploration module, so this is unreachable for a valid geometry; a claim straddling
        an ``N``-aligned boundary folds fine on both shards), or a round a retention rule
        reclaimed part of (no shipped rule does). Such a refusal on one rank stops the node:
        its peers wait in the update's collectives. The fold is one time-major gather of
        the private copy outside the lock. Consecutive rounds may come from different
        writers, so a per-env accumulator over the fold is exact per round and approximate
        across rounds; obs statistics reduce over every row and do not care.
        """
        self._ensure_open()
        gpu = self.storage
        table = gpu.slot_manager.table
        lo = gpu.shard_index * gpu.slots_per_shard
        with gpu.metadata:
            shard = slice(lo, lo + gpu.slots_per_shard)
            if rounds:
                next_cursor, slots = table.read_publications(cursor, within=shard, whole_rounds=self.N)
            else:
                next_cursor, slots = table.read_publications(cursor, within=shard)
            if not slots.numel():
                return next_cursor, {}
            # These are CPU metadata indices, not a device-to-host transfer.
            anchors = slots.numpy()
            table.acquire(anchors)
        try:
            columns = (slots - lo).pin_memory().to(gpu.device, non_blocking=True)
            if rounds:
                # Time-major gather straight into ``(R * T, N, *)``: result row ``i`` is step
                # ``i % T`` of round ``i // T`` (each round's ``N`` slots are consecutive in
                # publication order, as the table just checked), so the payload is copied once
                # and only the index tensors are ``R * T`` long.
                num_rounds = slots.numel() // self.N
                round_columns = columns.view(num_rounds, self.N).repeat_interleave(self.T, dim=0)
                step_rows = torch.arange(self.T, device=gpu.device).repeat(num_rounds)[:, None]
                data = self._gather_fields(step_rows, round_columns, keys)
            else:
                rows = torch.arange(self.T, device=gpu.device).unsqueeze(0)
                gathered = self._gather_fields(rows, columns[:, None], keys)
                data = {key: value.flatten(0, 1) for key, value in gathered.items()}
        finally:
            # Same copy-completion fence as recent(): CUDA must finish before
            # independently scheduled writers can reuse these source slots.
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(gpu.device))
            event.synchronize()
            with gpu.metadata:
                table.release(anchors)
        return next_cursor, data

    def draw_report(self) -> DrawReport:
        """Table facts after an update, plus the episode aggregates read-and-reset
        in one go (the acquire path does this inside the lease; a per-draw
        learner has no lease, so it reads them here, between updates)."""
        self._ensure_open()
        gpu = self.storage
        table = gpu.slot_manager.table
        snap = gpu.take_draw_snapshot(self._info_specs)
        status, versions = snap["status"], snap["version"][snap["status"] == Status.COMPLETE]
        lo = gpu.shard_index * gpu.slots_per_shard
        return DrawReport(
            inserted_transitions=snap["inserted"], trained_transitions=snap["trained"],
            complete_slots=int((status[lo:lo + gpu.slots_per_shard] == Status.COMPLETE).sum()),
            complete_by_shard=(status.reshape(gpu.num_shards, gpu.slots_per_shard)
                               == Status.COMPLETE).sum(axis=1).tolist(),
            filling_slots=int((status == Status.FILLING).sum()), round_slots=int(table.round_slots),
            oldest_resident_version=int(versions.min()) if versions.size else None,
            newest_resident_version=int(versions.max()) if versions.size else None,
            drawn_versions=self._drawn_versions, contributions=snap["contributions"], info=snap["info"])

    @property
    def replay_rules(self) -> ReplayRules:
        return self.storage.slot_manager.replay_rules

    @property
    def learner_read(self) -> str:
        return self.storage.config.replay_buffer.learner_read

    @property
    def timestep_keys(self) -> set[str]:
        gpu = self.storage
        keys = set()
        for name in gpu.per_timestep_keys():
            if name == "observations":
                keys.update(self._obs_keys if gpu.is_dict_obs else [self._obs_keys[0]])
            else:
                keys.add(_NAME_MAP.get(name, name))
        return keys

    def ready_to_draw(self) -> bool:
        """COMPLETE slots in this shard have reached ``min_complete_slots``; the
        per-draw path waits on this instead of raising."""
        self._ensure_open()
        gpu = self.storage
        if gpu.config.replay_buffer.window_mode == "logical":
            self.reap_logical_draws()
            gpu.metadata.acquire_lock()
            try:
                return gpu.slot_manager.logical.ready(self._min_draw_span)
            finally:
                gpu.metadata.release_lock()
        lo = gpu.shard_index * gpu.slots_per_shard
        complete = gpu.slot_manager.table.count(Status.COMPLETE, within=slice(lo, lo + gpu.slots_per_shard))
        return complete >= (gpu.config.replay_buffer.min_complete_slots or 1)

    def metadata(self) -> SlotView:
        """Return a detached, coherent snapshot of this shard's CPU metadata."""
        self._ensure_open()
        gpu = self.storage
        lo = gpu.shard_index * gpu.slots_per_shard
        with gpu.metadata:
            return gpu.slot_manager.table.view(within=slice(lo, lo + gpu.slots_per_shard)).copy()

    def draw_anchors(self, strategy: ReplaySampler, count: int, *, span: int,
                     stride: int = 1) -> tuple[torch.Tensor, torch.Tensor | None]:
        self._ensure_open()
        if self._draw is not None or self._held is not None:
            raise RuntimeError("draw_anchors while a previous draw's anchors are still leased")
        gpu = self.storage
        if gpu.config.replay_buffer.window_mode == "logical":
            plan = self.draw_logical_windows(count, span, stride, strategy)
            self._draw = WindowRead(plan.anchor_slots, span, logical=plan)
            try:
                starts, anchors, self._draw.addresses = plan.device_addresses(gpu.device)
                self._drawn_versions = plan.versions
                return starts, anchors
            except BaseException:
                self.end_draw()
                raise
        anchors, t0 = self.draw_window_anchors(count, span, stride=stride, strategy=strategy)
        self._draw = WindowRead(anchors, span)
        try:
            self._drawn_versions = gpu.slot_manager.table.version[anchors].copy()
            columns = torch.from_numpy(anchors - gpu.shard_index * gpu.slots_per_shard)
            return t0, columns.pin_memory().to(gpu.device, non_blocking=True)
        except BaseException:
            self.end_draw()
            raise

    def gather(self, rows: torch.Tensor, cols: torch.Tensor | None, keys) -> dict[str, torch.Tensor]:
        self._ensure_open()
        if self._draw is None:
            raise RuntimeError("gather outside a draw: call draw_anchors first")
        gpu = self.storage
        if self._draw.logical is not None:
            slots, columns = self._draw.addresses
            cached = self._draw.column_cache
            version = None if torch.is_inference(cols) else cols._version
            if version is None or cached is None or cached[0] is not cols or cached[1] != version:
                batch = torch.searchsorted(slots, cols)
                self._draw.column_cache = (cols, version, batch)
            else:
                batch = cached[2]
            if rows.ndim == 2:
                batch = batch[:, None]
            T = gpu.config.timesteps
            physical_rows, physical_cols = rows % T, columns[batch, rows // T]
        else:
            # draw_anchors already uploaded these shard-local column addresses.
            # Reusing them avoids several blocking H2D copies per n-step sample.
            physical_rows = rows
            physical_cols = cols[:, None] if rows.ndim == 2 else cols
        return self._gather_fields(physical_rows, physical_cols, keys)

    def _gather_fields(self, rows: torch.Tensor, columns: torch.Tensor,
                       keys: list[str]) -> dict[str, torch.Tensor]:
        """Gather only requested fields; each can declare a different tail length."""
        tensors = self.storage.tensor_store
        out = {}
        for key in keys:
            name = self._storage_name(key)
            if name in ("observations", "actions", "rewards", "dones"):
                tensor = tensors.get_core_tensor(name)
            else:
                tensor = tensors.get_extra_tensor(name)
            out[key] = tensor[rows, columns]
        return out

    def write_priorities(self, slots, priorities) -> None:
        """PER write-back onto the shared priority column (shard-local ``slots``)."""
        self._ensure_open()
        gpu = self.storage
        with gpu.metadata:
            gpu.slot_manager.table.write_priorities(
                np.asarray(slots) + gpu.shard_index * gpu.slots_per_shard, priorities)

    def end_draw(self) -> None:
        """Release this draw after its GPU reads complete, including on error."""
        draw = self._draw
        if draw is None:
            return
        try:
            if draw.logical is not None:
                self.finish_logical_draw(draw.logical)
            else:
                self.finish_window_draw(draw.anchors, draw.span)
        finally:
            self._draw = None

    def gather_boundary(self, cols, keys):
        """Per-slot boundary fields for the drawn anchors' slots — the s_T
        bootstrap read. ``keys`` are dex_rl ``terminal_<field>`` names; each is
        mapped to its GPU storage tensor by :meth:`_boundary_storage_name` (the
        single naming rule, inverse of the one :meth:`_build_data` reads back).
        ``cols`` are the shard-local slot columns ``draw_anchors`` returned."""
        self._ensure_open()
        if self._draw is None:
            raise RuntimeError("gather_boundary outside a draw: call draw_anchors first")
        gpu = self.storage
        storage = [self._boundary_storage_name(k) for k in keys]
        raw = gpu.gather_batch_tensors(cols, storage)
        return {k: raw[name] for k, name in zip(keys, storage, strict=True)}

    def _boundary_storage_name(self, terminal_key: str) -> str:
        """dex_rl names per-slot boundary fields ``terminal_<field>``; the GPU
        buffer stores the obs/done boundary under ``last_obs`` /
        ``last_obs_<key>`` / ``last_dones``. Everything else a learner declares
        is stored under its own name as an extra tensor. This is the one place
        the convention lives; ``_build_data`` reads the inverse."""
        rest = terminal_key[len("terminal_"):] if terminal_key.startswith("terminal_") else terminal_key
        if rest == "done":
            return "last_dones"
        if rest in self._obs_keys:
            gpu = self.storage
            if not gpu.is_dict_obs or rest == gpu.primary_obs_key:
                return "last_obs"
            return f"last_obs_{rest}"
        return terminal_key  # arbitrary declared boundary field: stored under its own name

    def _storage_name(self, name: str, *, boundary: bool = False) -> str:
        if boundary:
            return self._boundary_storage_name(name)
        if name in self._obs_keys:
            if not self.storage.is_dict_obs or name == self.storage.primary_obs_key:
                return "observations"
            return f"obs_{name}"
        return {"action": "actions", "reward": "rewards", "done": "dones"}.get(name, name)

    # ─────────────────────── write path lives in the rollout worker ───────────────────────

    def begin_rollout(self, policy_version: int) -> RolloutHandle:
        raise NotImplementedError(_WRITES_ARE_REMOTE)

    def add_timestep(self, handle: RolloutHandle, **tensors) -> None:
        raise NotImplementedError(_WRITES_ARE_REMOTE)

    def set_batch_tensor(self, handle: RolloutHandle, name: str, value: torch.Tensor) -> None:
        raise NotImplementedError(_WRITES_ARE_REMOTE)

    def end_rollout(self, handle: RolloutHandle) -> None:
        raise NotImplementedError(_WRITES_ARE_REMOTE)

    def close(self) -> None:
        """Drop everything that pins buffer-shaped tensors past shutdown, and
        end a draw's leases if the algorithm was torn down mid-draw — a leased
        slot can never be recycled, so a leak here wedges the writers."""
        if self._closed:
            return
        if self._held is not None:
            raise RuntimeError("cannot close SharedSlotBuffer while an acquire is active")
        self.end_draw()
        if self.window_mode == "logical":
            self.reap_logical_draws(wait=True)
        for cache in self._caches.values():
            cache.clear()
        self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SharedSlotBuffer is closed")

    def _select_batch(self, shard_lo: int, shard_hi: int, run: int, block: int):
        """Select from CPU shared metadata and lease atomically with claims.

        Selection cost depends on the sampler and resident capacity.
        Returns global indices or None."""
        return self.storage.slot_manager.select_batch(
            shard_lo, shard_hi, run, block, self.storage.slot_manager.table.strategy, self._dp_rng)

    def _wait_for_complete_indices(
        self,
        slots: int = 1,
        block: int | None = None,
        timeout: float | None = None,
    ) -> np.ndarray:
        """Oldest ``slots`` COMPLETE miniblocks in strict claim-sequence FIFO (dex-rl
        ``SlotTable.select_blocks``); a contiguous result takes the zero-copy read, a
        non-contiguous one the index gather. Per-rank: gated
        only on THIS rank's own shard — cross-rank lockstep (if any) is the learner's
        DDP all-reduce, not the buffer's. ``block`` = miniblock size =
        ``min(batch, envs_per_worker)``; default ``slots`` (one block = whole batch).
        """
        if slots <= 0:
            raise ValueError(f"slots must be > 0, got {slots}")
        block = block or slots

        import time

        shard_lo = self.storage.shard_index * self.storage.slots_per_shard
        shard_hi = shard_lo + self.storage.slots_per_shard
        start_time = time.time()
        last_stale_check = 0.0
        last_progress_log = 0.0

        while True:
            current_time = time.time()

            if current_time - last_stale_check >= 5.0:
                self.storage.slot_manager.detect_and_clear_stale()
                last_stale_check = current_time

            selected = self._select_batch(shard_lo, shard_hi, slots, block)
            # Per-rank: return as soon as THIS rank's shard has a full batch.
            # Cross-rank lockstep (sync DDP) is the learner's gradient all-reduce /
            # dist.barrier — not the buffer's — so the consume path is identical for
            # sync and async (decoupled) learners.
            if selected is not None:
                return selected

            if current_time - last_progress_log >= 30.0:
                elapsed = current_time - start_time
                complete_by_shard = self.storage.slot_manager.complete_counts_by_shard()
                shard_status = self.storage.slot_manager.metadata.slot_status[shard_lo:shard_hi]
                num_complete = int(np.sum(shard_status == STATUS_COMPLETE))
                num_filling = int(np.sum(shard_status == STATUS_FILLING))
                print(
                    f"[SlotManager shard={self.storage.shard_index}] Waiting for a "
                    f"{slots}-slot block: {num_complete} complete, "
                    f"{num_filling} filling, complete_by_shard={complete_by_shard}, "
                    f"elapsed {elapsed:.1f}s"
                )
                last_progress_log = current_time

            if self.storage.slot_manager.metadata.is_shutdown_requested():
                raise RuntimeError("Shutdown requested while waiting for complete slots")

            if timeout is not None and (current_time - start_time) > timeout:
                elapsed = current_time - start_time
                shard_status = self.storage.slot_manager.metadata.slot_status[shard_lo:shard_hi]
                num_complete = int(np.sum(shard_status == STATUS_COMPLETE))
                num_filling = int(np.sum(shard_status == STATUS_FILLING))
                num_empty = int(np.sum(shard_status == 0))
                raise TimeoutError(
                    f"Timeout waiting for a {slots}-slot block in shard "
                    f"{self.storage.shard_index} after {elapsed:.1f}s\n"
                    f"Shard status: {num_complete} COMPLETE, "
                    f"{num_filling} FILLING, {num_empty} EMPTY"
                )

            # Lower latency costs more CPU/allocator contention with colocated simulation.
            time.sleep(self.storage.config.replay_buffer.learner_batch_poll_interval_s)

    def _horizon_data(self, complete_indices: np.ndarray) -> dict[str, Any]:
        """Materialize a previously leased selection in the storage schema."""
        # This shard's contribution count (horizons added to its scalar aggregates
        # since its last reset). Whole-horizon consumers read this from `experiences`; the dex_rl
        # learner re-reads at staging time so the divisor matches the numerator window.
        num_contributions = self.storage.scalar_contributions(self.storage.shard_index)

        # Convert to torch tensor (used for consume_horizons / release) — keep GLOBAL indices
        # so consume_horizons / release_slots can address the shared slot_status array directly.
        # Keep indices on CPU: release addresses the CPU metadata directly (avoids the
        # .cpu() sync that otherwise stalls under the metadata lock), and a contiguous
        # read uses a slice. Only a non-contiguous gather ([M1, M3]) needs them on GPU.
        local_offset = self.storage.shard_index * self.storage.slots_per_shard
        global_start = int(complete_indices[0])
        global_end   = int(complete_indices[-1]) + 1
        contiguous = (len(complete_indices) == global_end - global_start)
        if contiguous:
            ts_index = s_index = slice(global_start - local_offset, global_end - local_offset)  # zero-copy view
        else:
            local_idx = torch.from_numpy(complete_indices - local_offset).to(self.storage.device)  # gather (copy)
            ts_index = s_index = local_idx

        # Extract data
        result = {
            'slot_indices': complete_indices,  # CPU numpy; release indexes CPU metadata
            'actions': self.storage.tensor_store.get_core_tensor('actions')[:, ts_index],
            'rewards': self.storage.tensor_store.get_core_tensor('rewards')[:, ts_index],
            'dones': self.storage.tensor_store.get_core_tensor('dones')[:, ts_index],
            'last_dones': self.storage.tensor_store.get_core_tensor('last_dones')[s_index],
            'horizon_length': self.storage.config.timesteps,
            'num_slots': len(complete_indices),
            'num_scalar_contributions': num_contributions,  # Number of horizons added to scalar aggregates
        }

        # Add observations (Box) or build dict observations (Dict)
        if not self.storage.is_dict_obs:
            # Box observations - add core tensors directly
            result['observations'] = self.storage.tensor_store.get_core_tensor('observations')[:, ts_index]
            result['last_obs'] = self.storage.tensor_store.get_core_tensor('last_obs')[s_index]
        else:
            # Dict observations - reconstruct from core (primary key) + extra tensors (other keys)
            # Initialize dicts with primary key from core tensors
            result['observations'] = {
                self.storage.primary_obs_key: self.storage.tensor_store.get_core_tensor('observations')[:, ts_index]
            }
            result['last_obs'] = {
                self.storage.primary_obs_key: self.storage.tensor_store.get_core_tensor('last_obs')[s_index]
            }

        # Add extra tensors
        for name in self.storage.tensor_store.get_extra_tensor_names():
            tensor = self.storage.tensor_store.get_extra_tensor(name)
            # Training layouts are fixed; scalar reports may be appended later.
            spec = next((s for s in self.storage.config.extra_tensors if s.name == name), None)

            # Handle dict observation tensors (non-primary keys only, primary is in core)
            if self.storage.is_dict_obs and name.startswith('obs_'):
                obs_key = name[4:]  # Remove 'obs_' prefix to get original key name
                result['observations'][obs_key] = tensor[:, ts_index]
            elif self.storage.is_dict_obs and name.startswith('last_obs_'):
                obs_key = name[9:]  # Remove 'last_obs_' prefix to get original key name
                result['last_obs'][obs_key] = tensor[s_index]
            elif spec and not spec.per_timestep:
                # Per-horizon: [N, ...]
                result[name] = tensor[s_index]
            elif name in self._scalar_aggregate_names:
                # Scalar aggregate: [T, ...] - no slot dimension
                result[name] = tensor[:]
            else:
                # Per-timestep per-environment: [T, N, ...]
                result[name] = tensor[:, ts_index]

        # Per-slot metadata broadcast to the batch (docs/replay_buffer.md, API):
        # per-slot version / times-trained / usage, stamped AT ACQUISITION so
        # they stay correct even after copy-mode releases + refills the slots.
        # numpy copies — µs for a few thousand slots.
        md = self.storage.slot_manager.metadata
        result['slot_policy_versions'] = md.slot_policy_version[complete_indices].copy()
        result['slot_times_trained'] = md.slot_times_trained[complete_indices].copy()
        result['slot_usage'] = (
            md.slot_transitions_drawn[complete_indices].astype(np.float32)
            / float(self.storage.config.timesteps))

        return result

    def _acquire_copy_out(self, result: dict[str, Any]) -> dict[str, Any]:
        """learner_read='copy_out': materialize the batch into learner-private
        memory and release/consume at the COPY EVENT — writers see the slots
        again after one copy-length instead of one update.

        Everything tensor-valued is cloned (alias families included: obs
        dicts, last_*, per-horizon extras, scalar aggregates) because the
        source slots may be refilled immediately after release. The gather
        path's tensors are already private, so those clones are a redundant
        ~0.1%-of-update copy at proprio scale — accepted for a rule with no
        aliasing bookkeeping. Policy versions are stashed at acquisition so
        the learner's staleness metric survives the refill."""
        def _clone(v):
            if isinstance(v, torch.Tensor):
                return v.clone()
            if isinstance(v, dict):
                return {k: _clone(x) for k, x in v.items()}
            return v

        indices = np.asarray(result['slot_indices'])
        copied = {k: _clone(v) for k, v in result.items()}

        # Release at the copy event: the clones were issued on the current
        # stream; when the event fires they are physically materialized.
        # Host-blocks one copy-length (~µs–ms at proprio scale).
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.storage.device))
        event.synchronize()
        self.storage.slot_manager.consume_batch(indices)
        return copied

    def draw_window_anchors(self, num_anchors: int, window: int, *, stride: int = 1,
                            strategy: ReplaySampler | None = None,
                            timeout: float | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """Lease ``num_anchors`` anchor slots over this shard's COMPLETE pool
        and ask the sampler for starts on the GPU within the valid row grid.
        Slot ids are drawn CPU-side (no GPU sync); the
        leases span until :meth:`finish_window_draw`. Waits for a drawable
        pool; raises TimeoutError past ``timeout``.

        Returns ``(anchor_slots, t0)``: global slot ids [M] and starts [M]."""
        self._ensure_open()
        assert self.storage.role == "owner", \
            f"window draws are owner-only; called from role={self.storage.role!r}"
        if min(num_anchors, window, stride) < 1:
            raise ValueError("window count, span and stride must be positive")
        dp = self.storage.config.replay_buffer
        check_window_retention(self.window_mode, self.replay_rules, consumer_granularity="window")
        sampler = strategy if strategy is not None else UniformWindows()
        T = self.storage.config.timesteps
        if dp.window_mode == "trailing":
            if window > max(self.storage.config.trailing_steps.values()) + 1:
                raise ValueError("window exceeds declared TensorSpec.trailing_steps")
        elif window > T:
            raise ValueError(f"window={window} > timesteps={T}")
        shard_lo = self.storage.shard_index * self.storage.slots_per_shard
        shard_hi = shard_lo + self.storage.slots_per_shard
        start_time = time.time()
        while True:
            now = time.time()
            self._check_window_stale_writers()
            anchors = None
            minimum = dp.min_complete_slots or 1
            if self.storage.slot_manager.table.count(Status.COMPLETE, within=slice(shard_lo, shard_hi)) >= minimum:
                anchors = self.storage.slot_manager.draw_windows(
                    shard_lo, shard_hi, num_anchors, window, sampler, self._dp_rng)
            if anchors is not None:
                break
            if self.storage.metadata.is_shutdown_requested():
                raise RuntimeError("Shutdown requested during a window draw")
            if timeout is not None and (now - start_time) > timeout:
                raise TimeoutError(
                    f"window draw: no drawable pool after {now - start_time:.1f}s "
                    f"(flow={dp.flow_control})")
            time.sleep(0.001)   # per-draw cadence — much tighter than batch
        max_start = T - 1 if dp.window_mode == "trailing" else T - window
        try:
            t0 = sampler.window_starts(num_anchors, max_start=max_start, stride=stride,
                                       device=self.storage.device)
        except BaseException:
            # No payload was read. Allocation can fail before draw_anchors has
            # installed its WindowRead, so release the selection here.
            with self.storage.metadata:
                self.storage.slot_manager.table.release(np.unique(anchors))
            raise
        return anchors, t0

    def _check_window_stale_writers(self) -> None:
        """Scan at most every five seconds across draws, not once per draw."""
        now = time.monotonic()
        if now - self._last_window_stale_check >= 5.0:
            self.storage.slot_manager.detect_and_clear_stale()
            self._last_window_stale_check = now

    def reap_logical_draws(self, *, wait: bool = False) -> None:
        """Keep leases until CUDA completes, without a host wait on the hot path."""
        pending = []
        for event, plan in self._pending_logical_releases:
            if wait:
                event.synchronize()
            if wait or event.query():
                self.storage.slot_manager.release_logical_draw(plan)
            else:
                pending.append((event, plan))
        self._pending_logical_releases = pending

    def draw_logical_windows(self, count, span, stride, strategy, timeout=None):
        self._ensure_open()
        if self.storage.role != "owner" or self.storage.slot_manager.logical is None:
            raise RuntimeError("logical draws require an owner with window_mode=logical")
        started = time.monotonic()
        while True:
            self.reap_logical_draws()
            now = time.monotonic()
            self._check_window_stale_writers()
            plan = self.storage.slot_manager.draw_logical_windows(count, span, stride, strategy, self._dp_rng)
            if plan is not None:
                return plan
            if self.storage.metadata.is_shutdown_requested():
                raise RuntimeError("Shutdown requested during a logical window draw")
            if timeout is not None and now - started > timeout:
                raise TimeoutError("logical window draw timed out waiting for contiguous context")
            time.sleep(0.001)

    def finish_logical_draw(self, plan) -> None:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.storage.device))
        self.storage.slot_manager.account_logical_draw(plan)
        self._pending_logical_releases.append((event, plan))
        self.reap_logical_draws()

    @contextmanager
    def recent_rows(self, num_steps: int) -> Iterator[tuple[torch.Tensor, NDArray[np.int64]]]:
        """Lease recent nominal rows for fresh statistics, without training accounting.

        Yields GPU row indices ``[ceil(num_steps / T) * round_slots, T]`` and
        corresponding CPU global slot IDs. Slots are ordered by claim age;
        callers reshape into reporting rounds and trim to ``num_steps``.
        Reporting rounds need not match individual writers' claim widths.
        Only the first T rows belong to a slot; trailing bootstrap rows are
        context, and must not advance fresh-data statistics a second time.
        """
        self._ensure_open()
        if self.storage.role != "owner":
            raise RuntimeError("recent rows require a buffer owner")
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        table = self.storage.slot_manager.table
        logical = self.storage.slot_manager.logical
        horizon = self.storage.config.timesteps
        count = ((num_steps + horizon - 1) // horizon) * table.round_slots
        lo = self.storage.shard_index * self.storage.slots_per_shard
        with self.storage.metadata:
            if logical is None:
                complete = np.flatnonzero(table.status[lo:lo + self.storage.slots_per_shard] == Status.COMPLETE) + lo
                available = complete.size
                order = np.argsort(table.claim_seq[complete], kind="stable")
                anchors = complete[order[-count:]]
            else:
                blocks = logical.complete_blocks()
                width = logical.fragment_slots
                available = blocks.numel() * width
                needed = (count + width - 1) // width
                anchors = (blocks[-needed:, None] * width + torch.arange(width, device="cpu")).flatten()[-count:].numpy()
            if count > available:
                raise ValueError(f"recent({num_steps}) needs {count} complete slots on this shard, have {available}")
            table.acquire(anchors)
        try:
            rows = torch.arange(horizon, device=self.storage.device).unsqueeze(0).expand(count, -1)
            yield rows, anchors
        finally:
            # Gathers run outside the allocator lock; shared storage becomes
            # reusable only once this payload device has finished its copies.
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.storage.device))
            event.synchronize()
            with self.storage.metadata:
                table.release(anchors)

    def finish_window_draw(self, anchor_slots: np.ndarray, window: int) -> None:
        """The gathers of a draw are private once their CUDA event fires: end
        the leases and account ``window`` transitions per anchor hit."""
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.storage.device))
        event.synchronize()
        self.storage.slot_manager.account_window_draw(anchor_slots, window)

    # ─────────────────────── name mapping ───────────────────────

    @classmethod
    def _build_data(cls, exp: dict, obs_keys: list) -> dict[str, torch.Tensor]:
        """The experiences dict in the algorithm's schema, plus ``T`` / ``N``."""
        data: dict[str, torch.Tensor] = {}

        obs = exp["observations"]
        if isinstance(obs, dict):
            data.update(obs)
            last_obs = exp.get("last_obs")
            if isinstance(last_obs, dict):
                for k, v in last_obs.items():
                    data[f"terminal_{k}"] = v
        else:
            # Use the env's actual obs key (e.g. "policy") so normalizer
            # names line up with PPO's _obs_buffer_keys.
            key = obs_keys[0] if obs_keys else "obs"
            data[key] = obs
            if "last_obs" in exp:
                data[f"terminal_{key}"] = exp["last_obs"]

        if "last_dones" in exp:
            data["terminal_done"] = exp["last_dones"]

        # The obs/done mapping above is the inverse of _boundary_storage_name (one
        # convention, two directions). Everything else — including any other declared
        # per-slot boundary field — passes through under its own name below.
        # Everything else: rename plurals to dex_rl singulars, pass extras through.
        for k, v in exp.items():
            if k in _SKIP or not isinstance(v, torch.Tensor):
                continue
            if k in ("observations", "last_obs", "last_dones"):
                continue
            # Permute RNN initials [N, W, *] → (W, N, *) for the window view.
            if k.startswith("_rnn_") and v.dim() >= 3:
                v = v.permute(1, 0, *range(2, v.dim()))
            mapped = _NAME_MAP.get(k, k)
            if mapped not in data:
                data[mapped] = v

        # Per-slot metadata stamped at acquisition, broadcast to (T, N) so it
        # flattens and windows like any other per-step tensor.
        if "reward" not in data:
            raise KeyError("experiences carry no 'rewards'; cannot size the metadata columns")
        T = data["reward"].shape[0]
        for src, name in (("slot_policy_versions", "_version"),
                          ("slot_times_trained", "_times_trained"),
                          ("slot_usage", "_usage")):
            if src not in exp:
                raise KeyError(f"experiences carry no {src!r}; the data plane stamps it at acquisition")
            col = torch.as_tensor(exp[src], device=data["reward"].device)
            data[name] = col.unsqueeze(0).expand(T, -1).contiguous()
        data["T"], data["N"] = int(exp["horizon_length"]), int(exp["num_slots"])
        return data

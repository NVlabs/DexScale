"""Resolved replay settings and the storage configuration published to attachers.

Assembly resolves ``algo_cfg.replay`` and ``buffer`` from dex-rl, including
dex-scale's overrides. These dataclasses transport that result; dex-rl owns
replay rules, sampling and window semantics.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dex_rl.buffers.slot_table import ReplayRules
    from dex_rl.core.types import WindowMode

    from .tensor_store import StorageTensorSpec

LEARNER_READS = ("copy_out", "zero_copy")
CLAIM_LOCALITIES = ("prefer", "require")

__all__ = ["SharedStorageConfig", "BufferConfig", "LEARNER_READS", "CLAIM_LOCALITIES", "validate_buffer_mechanism"]


def validate_buffer_mechanism(
    *, learner_read: str = "zero_copy", claim_locality: str = "require",
    seed: int | None = None, round_slots: int | None = None,
    learner_batch_poll_interval_s: float = 0.1,
) -> None:
    """Validate host settings without constructing algorithm replay plugins.

    ``round_slots`` is forwarded to replay assembly; the caller derives it from
    its worker geometry. The explicit signature rejects unknown mechanism keys.
    """
    if (isinstance(learner_batch_poll_interval_s, bool)
            or not isinstance(learner_batch_poll_interval_s, (int, float))
            or not math.isfinite(learner_batch_poll_interval_s)
            or learner_batch_poll_interval_s <= 0):
        raise ValueError(
            f"replay_buffer['learner_batch_poll_interval_s']={learner_batch_poll_interval_s!r} "
            "must be a finite positive number of seconds")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError(f"replay_buffer['seed']={seed!r} must be None or a non-negative int")
    if learner_read not in LEARNER_READS:
        raise ValueError(f"learner_read={learner_read!r}; must be one of {LEARNER_READS}")
    if claim_locality not in CLAIM_LOCALITIES:
        raise ValueError(
            f"replay_buffer['claim_locality']={claim_locality!r}; must be one of {CLAIM_LOCALITIES}")


@dataclass
class BufferConfig:
    """Resolved replay rules and host read settings.

    ``retention`` / ``flow_control`` name a dex_rl plugin: a shipped class by
    bare name (``"KeepKUses"``), a block with parameters (``{"type": "KeepKUses",
    "k": 2}``), or a dotted path for a third-party class; absent means the
    family's default. The value passes to dex_rl's builder unchanged, and each
    plugin validates its own parameters at construction. ``round_slots`` (one horizon
    from every rollout worker on the node, in slots) is derived by NodeConfig and
    sizes flow control's tolerance.
    """

    retention: str | dict[str, Any] | None = None
    flow_control: str | dict[str, Any] | None = None
    learner_batch_poll_interval_s: float = 0.1  # whole-horizon availability wait per learner rank
    learner_read: str = "zero_copy"
    claim_locality: str = "require"       # a colocated writer waits for its own shard; prefer = may fall through
    min_complete_slots: int | None = None  # per-draw algorithms: no draw until this many are COMPLETE
    round_slots: int | None = None
    seed: int | None = None               # metadata draw RNG; None = the process Torch seed, as in dex-rl
    window_mode: WindowMode = "default"

    def __post_init__(self) -> None:
        from dex_rl.buffers.compose import check_window_retention
        from dex_rl.core.types import validate_window_mode

        validate_window_mode(self.window_mode)
        validate_buffer_mechanism(learner_read=self.learner_read, claim_locality=self.claim_locality,
                                  seed=self.seed, round_slots=self.round_slots,
                                  learner_batch_poll_interval_s=self.learner_batch_poll_interval_s)
        replay_rules = self.replay_rules()       # raises on a bad path or bad params
        check_window_retention(self.window_mode, replay_rules)
        if self.min_complete_slots is not None and self.min_complete_slots < 1:
            raise ValueError(f"min_complete_slots={self.min_complete_slots} must be >= 1")
        if self.learner_read not in replay_rules.retention.legal_reads:
            raise ValueError(
                f"{type(replay_rules.retention).__name__} declares legal_reads="
                f"{sorted(replay_rules.retention.legal_reads)}: learner_read={self.learner_read!r} "
                f"is not one of them (a zero-copy read leases its slots for the whole update).")

    def replay_rules(self) -> ReplayRules:
        """Build the canonical dex-rl retention and flow-control rules."""
        from dex_rl.buffers.slot_table import ReplayRules

        return ReplayRules.from_config({"retention": self.retention, "flow_control": self.flow_control})

    @property
    def is_retaining(self) -> bool:
        return self.replay_rules().retention.retains

    @property
    def is_default(self) -> bool:
        replay_rules = self.replay_rules()
        return (type(replay_rules.retention).__name__ == "FreeAfterUse"
                and type(replay_rules.flow).__name__ == "NoFlowControl"
                and self.learner_read == "zero_copy" and self.window_mode == "default")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BufferConfig:
        return cls(**d)


@dataclass
class SharedStorageConfig:
    """Configuration for GPU shared buffer (3D layout [TIMESTEPS, MAX_NUM_SLOTS, *SHAPE]).

    When num_shards > 1: max_num_slots is the TOTAL global slot count and must be
    evenly divisible by num_shards; device is the local shard's device.
    """
    timesteps: int  # T dimension
    max_num_slots: int  # total slot count across all shards (N dimension)
    input_shape: tuple[int, ...] | None = None
    output_shape: tuple[int, ...] | None = None
    device: str = 'cuda:0'
    input_dtype: str = 'float32'
    output_dtype: str = 'float32'
    buffer_name: str = 'gpu_shared_buffer'
    extra_tensors: list[StorageTensorSpec] = field(default_factory=list)
    trailing_steps: dict[str, int] = field(default_factory=dict)
    logical_block_slots: int | None = None  # base allocation block; writers may claim multiples
    stale_timeout: float = 60.0  # seconds without writer touches before a slot is stale
    metadata_lock_timeout_s: float = 30.0  # bound on the shared slot-table lock; a dead holder fails loud

    use_separate_process: bool = True  # route writes through async P2P copy process
    p2p_queue_size: int = 100
    p2p_backpressure: bool = True  # wait for queue space; failure must abort publication
    p2p_backpressure_timeout: float = 0.001
    # A copy process that has not moved a batch for this long exits; the writer
    # respawns it lazily. Spill-over targets change with learner membership.
    p2p_idle_s: float = 300.0

    shard_index: int = 0
    num_shards: int = 1
    # Who creates the shared metadata: None keeps the fixed-cohort rule (shard 0
    # creates, other owners attach). An elastic owner says so explicitly, since
    # a later joiner can take shard 0 of a live allocation.
    creates_allocation: bool | None = None

    # Replay-buffer mechanism + the algorithm's replay rules (docs/replay_buffer.md, Configuration). None → defaults
    # (free_after_use · none · zero_copy, whole-horizon FIFO = today's behavior).
    replay_buffer: BufferConfig | None = None

    def __post_init__(self):
        for name in ("stale_timeout", "metadata_lock_timeout_s"):
            if not getattr(self, name) > 0:
                raise ValueError(f"SharedStorageConfig.{name}={getattr(self, name)!r} must be > 0 seconds")
        if any(type(n) is not int or n < 1 for n in self.trailing_steps.values()):
            raise ValueError("trailing_steps must contain positive integer row counts")
        if isinstance(self.replay_buffer, dict):   # JSON round-trip (load_config)
            self.replay_buffer = BufferConfig.from_dict(self.replay_buffer)
        if self.replay_buffer is None:
            self.replay_buffer = BufferConfig()
        if bool(self.trailing_steps) != (self.replay_buffer.window_mode == "trailing"):
            raise ValueError("window_mode=trailing requires the algorithm's trailing TensorSpecs")
        if not (0 <= self.shard_index < self.num_shards):
            raise ValueError(
                f"SharedStorageConfig.shard_index={self.shard_index} is out of range "
                f"[0, {self.num_shards}). Must satisfy 0 <= shard_index < num_shards."
            )
        if self.num_shards > 1 and self.max_num_slots % self.num_shards != 0:
            raise ValueError(
                f"SharedStorageConfig.max_num_slots={self.max_num_slots} must be evenly "
                f"divisible by num_shards={self.num_shards}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize every storage and transport field for writer attachment."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SharedStorageConfig:
        """Restore tuple shapes after JSON decoding; reject unknown fields."""
        from .tensor_store import StorageTensorSpec

        values = dict(values)
        for key in ("input_shape", "output_shape"):
            if values.get(key) is not None:
                values[key] = tuple(values[key])
        values["extra_tensors"] = [
            StorageTensorSpec(**{**spec, "shape": tuple(spec.get("shape", ()))})
            for spec in values.get("extra_tensors", [])
        ]
        return cls(**values)

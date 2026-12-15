"""Discovery and attachment fencing for replaceable learner processes.

The record outlives GPU allocations; environment metadata is stored separately.
Only attachment and lifecycle transitions take the file lock. Collection uses
the attached buffer's shared shutdown flag, without file I/O on the hot path.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import BinaryIO, Literal
from uuid import uuid4


class ExperimentStopped(RuntimeError):
    """The experiment ended, including rollout scripts waiting for a learner."""


class LearnerStopRequested(RuntimeError):
    """All learner ranks agreed to leave their training loop at a boundary."""


@dataclass(frozen=True)
class LearnerEndpoint:
    generation: str
    owner_pid: int
    state: Literal["starting", "ready", "draining", "waiting", "stopped"]
    config_digest: str = ""
    owner_count: int = 1
    drained_ranks: tuple[int, ...] = ()
    stop_requested: bool = False
    checkpoint_pruning_paused: bool = False
    launch_id: str = ""
    modification_pending: bool = False
    info_revision: int = 0
    trained_shards: dict[int, str] = field(default_factory=dict)


class LearnerSession:
    """Coordinate attachment to one node's learner storage across replacements."""

    def __init__(self, buffer_name: str, *, directory: Path = Path("/tmp")) -> None:
        if not buffer_name or Path(buffer_name).name != buffer_name:
            raise ValueError("buffer_name must be a non-empty file name")
        self.path = directory / f"{buffer_name}_learner.json"
        self._lock_path = directory / f"{buffer_name}_learner.lock"
        self._owner_path = directory / f"{buffer_name}_learner.owner.lock"
        self._owner: BinaryIO | None = None

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock_path.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def read(self) -> LearnerEndpoint | None:
        """Read an atomically published connection record, if one exists."""
        try:
            raw = self.path.read_text()
        except FileNotFoundError:
            return None
        fields = json.loads(raw)
        fields["drained_ranks"] = tuple(fields.get("drained_ranks", ()))
        fields["trained_shards"] = {int(shard): token for shard, token in fields.get("trained_shards", {}).items()}
        endpoint = LearnerEndpoint(**fields)
        if endpoint.state not in {"starting", "ready", "draining", "waiting", "stopped"}:
            raise ValueError(f"invalid learner session state: {endpoint.state!r}")
        return endpoint

    def request_modification(self, generation: str, pending: bool) -> None:
        """Signal through the existing control record; never alter attachment state."""
        with self._locked():
            endpoint = self.read()
            if endpoint is None or endpoint.generation != generation or endpoint.state != "ready":
                raise RuntimeError("learner generation is not ready for live modification")
            self._write(replace(endpoint, modification_pending=pending))

    def set_checkpoint_pruning_paused(self, paused: bool) -> bool:
        """Fence checkpoint deletion before prepare validates any replacement input.

        Returns the previous setting so a rejected or aborted prepare can restore it.
        An owner still starting inherits a pause published before its discovery record.
        """
        with self._locked():
            endpoint = self.read()
            if endpoint is None:
                if not paused:
                    return False
                endpoint = LearnerEndpoint("", 0, "waiting")
            self._write(replace(endpoint, checkpoint_pruning_paused=paused))
            return endpoint.checkpoint_pruning_paused

    @contextmanager
    def checkpoint_pruning_guard(self) -> Iterator[bool]:
        """Serialize deletion with preparation; used only when a checkpoint is pruned."""
        with self._locked():
            endpoint = self.read()
            yield endpoint is None or not endpoint.checkpoint_pruning_paused

    def request_info_schema(self, generation: str) -> None:
        """Notify the existing learner vote after an admission proposal is on disk."""
        with self._locked():
            endpoint = self.read()
            if endpoint is None or endpoint.generation != generation or endpoint.state != "ready":
                raise RuntimeError("learner generation is not ready for Info schema admission")
            self._write(replace(endpoint, info_revision=endpoint.info_revision + 1))

    def _write(self, endpoint: LearnerEndpoint) -> None:
        temporary = self.path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(asdict(endpoint)))
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def _claim_owner(self) -> None:
        if self._owner is not None:
            raise RuntimeError("this session already has a live learner owner")
        owner = self._owner_path.open("a+b")
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            owner.close()
            raise RuntimeError(f"{self.path.stem} already has a live learner owner") from None
        self._owner = owner

    def begin(self, *, owner_count: int = 1, launch_id: str = "") -> str:
        """Reserve ownership before creating storage; only local rank zero calls."""
        if type(owner_count) is not int or owner_count < 1:
            raise ValueError("owner_count must be a positive integer")
        self._claim_owner()
        try:
            with self._locked():
                previous = self.read()
                if previous is not None and previous.state == "stopped":
                    raise ExperimentStopped("experiment has stopped; reset it before a new launch")
                if previous is not None and previous.state != "waiting":
                    raise RuntimeError("previous learner did not confirm its IPC client drain")
                generation = uuid4().hex
                self._write(LearnerEndpoint(
                    generation, os.getpid(), "starting", owner_count=owner_count,
                    config_digest=previous.config_digest if previous is not None else "",
                    checkpoint_pruning_paused=previous.checkpoint_pruning_paused if previous is not None else False,
                    launch_id=launch_id))
                return generation
        except BaseException:
            self.release_owner()
            raise

    def validate_config(self, generation: str, config_digest: str) -> None:
        """Reject incompatible replacements before allocating their GPU storage."""
        endpoint = self.read()
        if endpoint is None or endpoint.generation != generation or endpoint.state != "starting":
            raise RuntimeError("learner configuration does not match the starting allocation")
        if endpoint.config_digest and endpoint.config_digest != config_digest:
            raise ValueError("replacement configuration changes the loaded rollout contract; "
                             "start a new experiment for environment, policy or rollout changes")

    def publish_ready(self, generation: str, *, config_digest: str = "") -> None:
        """Publish only after all shards, policy storage and checkpoint are ready."""
        with self._locked():
            endpoint = self.read()
            if endpoint is not None and endpoint.state == "stopped":
                raise ExperimentStopped("experiment stopped during learner setup")
            if endpoint is None or endpoint.generation != generation or endpoint.state != "starting":
                raise RuntimeError("learner readiness does not match the starting allocation")
            self.validate_config(generation, config_digest)
            self._write(replace(endpoint, state="ready", config_digest=config_digest))

    def mark_training_started(self, generation: str, *, shard: int, launch_id: str) -> None:
        """Record one shard's first completed update, once per allocation generation."""
        if type(shard) is not int or shard < 0:
            raise ValueError("shard must be a nonnegative integer")
        with self._locked():
            endpoint = self.read()
            if endpoint is None or endpoint.generation != generation:
                raise RuntimeError("training progress belongs to a different learner generation")
            if endpoint.state == "starting":
                raise RuntimeError("training progress requires a ready learner allocation")
            if endpoint.trained_shards.get(shard) != launch_id:
                self._write(replace(endpoint, trained_shards={**endpoint.trained_shards, shard: launch_id}))

    def invalidate(self, generation: str) -> None:
        """Fence new attachments before signaling existing clients to detach."""
        with self._locked():
            endpoint = self.read()
            if endpoint is not None and endpoint.generation == generation and endpoint.state != "stopped":
                self._write(replace(endpoint, state="draining"))

    def finish(self, generation: str, *, rank: int = 0) -> None:
        """Acknowledge one owner's cleanup; replacement waits for every local rank.

        The file lock serializes acknowledgements independently of DDP, whose
        process group may already be unavailable during teardown.
        """
        with self._locked():
            endpoint = self.read()
            if endpoint is not None and endpoint.generation == generation and endpoint.state != "stopped":
                if type(rank) is not int or not 0 <= rank < endpoint.owner_count:
                    raise ValueError(f"rank {rank!r} is outside this session's {endpoint.owner_count} local owners")
                if rank in endpoint.drained_ranks:
                    return
                if endpoint.state != "draining":
                    raise RuntimeError("learner must drain before finishing its allocation")
                drained = tuple(sorted((*endpoint.drained_ranks, rank)))
                state = "waiting" if len(drained) == endpoint.owner_count else "draining"
                self._write(replace(endpoint, state=state, drained_ranks=drained))

    def release_owner(self) -> None:
        """Release the process reservation without claiming cleanup succeeded."""
        if self._owner is not None:
            self._owner.close()
            self._owner = None

    def request_stop(self, *, expected_generation: str) -> bool:
        """Ask all ranks to finish their current iteration before detaching clients."""
        with self._locked():
            endpoint = self.read()
            if endpoint is None or endpoint.generation != expected_generation:
                return False
            self._write(replace(endpoint, stop_requested=True))
            return True

    @contextmanager
    def attach(self, *, after: str | None = None) -> Iterator[LearnerEndpoint | None]:
        """Hold the shutdown fence until the client has registered its mappings."""
        with self._locked():
            endpoint = self.read()
            if endpoint is not None and endpoint.state == "stopped":
                raise ExperimentStopped("experiment stopped while waiting for a learner")
            if endpoint is None or endpoint.state != "ready" or endpoint.generation == after:
                yield None
            else:
                yield endpoint

    def stop(self, *, expected_generation: str | None = None, env_info_name: str | None = None) -> bool:
        """End the experiment; clear optional environment metadata only after a confirmed drain."""
        with self._locked():
            endpoint = self.read() or LearnerEndpoint("", 0, "stopped")
            if expected_generation is not None and endpoint.generation != expected_generation:
                return False
            self._write(replace(endpoint, state="stopped"))
            if endpoint.state == "waiting" and env_info_name is not None:
                from dex_scale.utils.env_info_sharing import EnvInfoSharing

                try:
                    EnvInfoSharing.cleanup(env_info_name)
                except Exception as error:
                    print(f"[LearnerSession] Warning: Environment metadata cleanup failed after stop: {error!r}")
            return True

    @contextmanager
    def prepare(self, *, reset: bool = True) -> Iterator[None]:
        """Fence stale-file cleanup before spawning a new owner process."""
        self._claim_owner()
        try:
            if reset:
                with self._locked():
                    self.path.unlink(missing_ok=True)
            else:
                endpoint = self.read()
                if endpoint is None or endpoint.state != "waiting":
                    raise RuntimeError("the previous learner has not completed its client drain")
            yield
        finally:
            self.release_owner()

    def reset(self) -> None:
        """Start a new experiment; refuse to clear discovery beside a live owner."""
        with self.prepare():
            pass

"""
Environment information sharing for distributed RL training.

This module provides a mechanism for rollout workers to share environment
metadata (dimensions, config paths) with learner processes. This is essential
for distributed training where the learner doesn't initialize the actual
environment but needs to know its structure.

Design:
    - Rollout workers discover environment dimensions and config from Isaac Lab
    - Rollouts publish a common schema and identified per-collector extras
    - Learners reconcile and seal extras before initializing their models
    
Metadata is published atomically in node-local /tmp. Linux inotify wakes each
waiting learner independently; existing publications are read immediately.

Example Usage:
    # Rollout worker:
    EnvInfoSharing.save_env_info(
        "my_buffer",
        obs_shape=(27,), action_shape=(8,),
        config_path="/path/to/config.yaml",
        obs_shape_metadata={'is_dict': False, 'keys': {}},
        state_shape=(50,), rnn_info=None, info_tensor_specs={},
        obs_groups={'obs': ['policy'], 'states': ['proprio', 'forces']},
        obs_space_shapes={'policy': (27,), 'proprio': (106,), 'forces': (14,)},
        writer="worker-0", task="my-task",
    )

    # Learner (11-tuple — obs_groups/obs_space_shapes for EnvInfo
    # reconstruction, extras for algorithm-specific overflow, builds = the
    # git revisions the rollout runs, for the build-skew guard):
    (obs_shape, action_shape, config_path, obs_shape_metadata,
     state_shape, rnn_info, info_tensor_specs,
     obs_groups, obs_space_shapes, extras, builds) = EnvInfoSharing.wait_for_env_info("my_buffer")
"""

import ctypes
import fcntl
import hashlib
import json
import math
import os
import select
import struct
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union
from urllib.parse import quote

if TYPE_CHECKING:
    from dex_scale.utils.surgery_metadata import MetadataSeal, WriterRecord


@dataclass
class _WriterState:
    writers: dict[str, "WriterRecord"]
    seal: "MetadataSeal | None"
    expected_tasks: list[str] | None
    obs_stats: dict[str, str]


@dataclass(frozen=True)
class MetadataConnection:
    """The existing elastic job Store, shared by all collector invocations."""

    host: str
    port: int
    run_id: str
    timeout: float

    def __post_init__(self) -> None:
        if not self.host or not self.run_id:
            raise ValueError("Collector metadata agreement requires a host and run identity")
        if type(self.port) is not int or not 0 < self.port < 65536:
            raise ValueError("Collector metadata Store port must be in 1..65535")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Collector metadata Store timeout must be positive and finite")

    def check_record(self, record: "WriterRecord") -> None:
        """Atomically establish or compare a task's extras before local publication.

        The immutable learner seal must be checked by the caller first. Store
        entries survive learner/collector replacements for the job's lifetime.
        """
        import socket

        from torch.distributed import TCPStore

        from dex_scale.elastic.worker import job_store
        from dex_scale.utils.surgery_metadata import WriterRecord, check_same_task

        record = WriterRecord(f"{socket.gethostname()}/{record.writer}", record.task, record.extras)
        try:
            store = TCPStore(self.host, self.port, is_master=False,
                             timeout=timedelta(seconds=self.timeout))
            baseline = job_store(store, self.run_id).compare_set(
                f"task_extras/{quote(record.task, safe='')}", "", json.dumps(asdict(record), sort_keys=True))
        except RuntimeError as error:
            raise RuntimeError(
                f"Collector {record.describe()} cannot agree on env extras with job {self.run_id!r} "
                f"Store {self.host}:{self.port} (timeout {self.timeout}s): {error}"
            ) from error
        check_same_task([WriterRecord(**json.loads(baseline)), record])


class EnvInfoSharing:
    """
    Utility class for sharing environment information between processes.
    
    This is used in distributed RL training where:
    - Rollout workers have access to Isaac Lab environments
    - Learner processes do NOT have Isaac Lab (only standard PyTorch)
    - Learner needs to know observation/action dimensions to create model
    - Learner needs to know config path to load algorithm hyperparameters
    
    All methods are static - this is a stateless utility class.
    """
    
    # File naming convention
    @staticmethod
    def job_env_info_name(buffer_name: str, run_id: str | None) -> str:
        """Remote publication shared across one job's collectors and learner incarnations.

        The allocation name can be reused by later jobs. Hash the existing run identity
        to keep its publication independent and safe as a single filesystem component.

        Raises:
            ValueError: The remote admission has no run identity.
        """
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("Remote environment publication requires a nonempty run identity")
        return f"{buffer_name}_job_{hashlib.sha256(run_id.encode()).hexdigest()}"

    @staticmethod
    def _get_info_path(buffer_name: str) -> Path:
        """Get the path to the env info file for a given buffer."""
        return Path(f"/tmp/{buffer_name}_env_info.json")
    
    @staticmethod
    def save_env_info(
        buffer_name: str,
        obs_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
        config_path: str,
        obs_shape_metadata: Dict,
        state_shape: Optional[Union[Tuple[int, ...], Dict[str, Tuple[int, ...]]]] = None,
        rnn_info: Optional[Dict[str, int]] = None,
        info_tensor_specs: Optional[Dict[str, Dict]] = None,
        obs_groups: Optional[Dict[str, list]] = None,
        obs_space_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
        extras: Optional[Dict[str, object]] = None,
        builds: Optional[Dict[str, Optional[str]]] = None,
        adopted: dict | None = None,
        strict_info_specs: bool = False,
        *,
        writer: str | None = None,
        task: str | None = None,
        metadata_seal: "MetadataSeal | None" = None,
        metadata_connection: MetadataConnection | None = None,
    ) -> bool:
        """
        Save environment info (dimensions + config path + RNN info + info tensors) to shared file.
        
        This is called by rollout workers after initializing the Isaac Lab environment.
        The first rollout publishes the schema; subsequent rollouts must match it.
        
        Args:
            buffer_name: Name of the shared buffer (used as identifier)
            obs_shape: Observation space shape tuple (primary observation for Dict, full shape for Box)
            action_shape: Action space shape tuple (e.g., (8,) for Ant)
            config_path: Path to RL algorithm config file (REQUIRED)
            obs_shape_metadata: Observation space metadata dict containing:
                - 'is_dict': True if Dict space, False if Box space
                - 'keys': Dict mapping keys to {'shape': tuple, 'dtype': str}
            state_shape: State space shape - can be:
                - Tuple[int, ...] for Box state space
                - Dict[str, Tuple[int, ...]] for Dict state space (actor-critic)
                - None if no separate state observations
            rnn_info: RNN dimensions dict with keys: 'num_seqs', 'num_layers', 'hidden_size', 'num_rnn_layers'
            info_tensor_specs: Dict of {key: {'shape': tuple, 'dtype': str}} for episode info tensors
            writer: Collector identity; every live collector supplies it together with task.
            task: Task name used to reconcile collector extras before learner construction.
            metadata_seal: Reconciled learner metadata transferred by the coordinator to a
                remote collector or learner; the publication is checked before the seal is installed.
            metadata_connection: Elastic job Store for same-task agreement across hosts.

        Returns:
            True if info was saved (first writer), False if file already exists

        Raises:
            ValueError: If config_path is None or empty


        Returns True when this call published the environment info, False when
        a compatible publication already existed. Policy-contract fields must
        match the publication exactly or this raises. ``info_tensor_specs`` may
        differ: the published metric schema wins and, when ``adopted`` is given,
        it is filled with the published specs the caller must use from then on.
        Anonymous utility publications require equal extras and cannot satisfy the
        learner's writer-discovery barrier. Identified publications record their
        extras separately for reconciliation and are checked against any learner seal.
        """
        if not config_path:
            raise ValueError("config_path is required - cannot proceed without algorithm config")
        if (writer is None) != (task is None):
            raise ValueError("Collector writer and task must both be nonempty names")
        if writer is not None and (not isinstance(writer, str) or not isinstance(task, str) or not writer or not task):
            raise ValueError("Collector writer and task must both be nonempty names")
        if metadata_connection is not None and writer is None:
            raise ValueError("Job-wide metadata agreement requires an identified collector")
        
        info_path = EnvInfoSharing._get_info_path(buffer_name)
        
        # Handle state_shape serialization (can be tuple, dict, or None)
        if state_shape is not None:
            if isinstance(state_shape, dict):
                # Dict state space (actor-critic) - preserve dict structure
                state_shape_serialized = {key: list(shape) for key, shape in state_shape.items()}
            else:
                # Standard tuple/list state space
                state_shape_serialized = list(state_shape)
        else:
            state_shape_serialized = None
        
        # obs_groups: dex-rl format, mapping group_name → list of obs keys
        # (e.g. {"obs": ["policy"], "states": [...], "teacher": [...]}).
        # Pass-through JSON-friendly.
        obs_groups_serialized = (
            {k: list(v) for k, v in obs_groups.items()} if obs_groups else None
        )

        # obs_space_shapes: per-key shapes from env.observation_space.spaces,
        # used by dex_rl.utils.env.EnvInfo. Lists serialize to JSON; loader
        # converts back to tuples.
        obs_space_shapes_serialized = (
            {k: list(shape) for k, shape in obs_space_shapes.items()}
            if obs_space_shapes else None
        )

        info_data = {
            'obs_shape': list(obs_shape),
            'action_shape': list(action_shape),
            'state_shape': state_shape_serialized,
            'config_path': str(config_path),
            'rnn_info': rnn_info,  # RNN dimensions for buffer initialization
            'info_tensor_specs': info_tensor_specs,  # Info tensor specifications
            'obs_shape_metadata': obs_shape_metadata,  # Dict observation metadata (if applicable)
            'obs_groups': obs_groups_serialized,  # dex-rl-style obs grouping
            'obs_space_shapes': obs_space_shapes_serialized,  # Per-key shapes for EnvInfo
            # Algorithm-specific overflow channel (SFZ play_extras, etc.) —
            # senders fill what their algo needs, consumers ignore the rest.
            # Values must be JSON-serialisable.
            'extras': dict(extras or {}),
            'builds': dict(builds or {}),  # git revisions the writer runs (dex_scale.utils.build_info)
            'buffer_name': buffer_name,
            'timestamp': time.time(),  # For debugging
        }
        
        def validate_existing() -> bool:
            # Compare the policy input contract before a late collector can attach or write.
            # Config paths may differ. The allocated METRIC schema is the publication's:
            # info specs are discovered from one environment step, so a key whose
            # tensor has an unexpected shape at that instant is missing on one
            # collector and present on another; the late collector adopts the
            # published specs (missing keys write nothing, extra keys are dropped).
            existing = json.loads(info_path.read_text())
            candidate = json.loads(json.dumps(info_data))
            fields = ("obs_shape", "action_shape", "state_shape", "obs_shape_metadata",
                      "obs_groups", "obs_space_shapes")
            changed = [key for key in fields if existing.get(key) != candidate.get(key)]
            if changed:
                raise ValueError(f"Collector environment schema differs from learner publication: {changed}")
            if writer is None and metadata_seal is None:
                existing_extras = existing.get("extras", {})
                candidate_extras = candidate["extras"]
                changed_extras = sorted(
                    key for key in set(existing_extras) | set(candidate_extras)
                    if key not in existing_extras or key not in candidate_extras
                    or existing_extras[key] != candidate_extras[key]
                )
                if changed_extras:
                    raise ValueError(
                        "Anonymous collector differs from published collector in env extras "
                        f"{changed_extras}; identified collectors require learner reconciliation"
                    )
            published = existing.get("info_tensor_specs") or {}
            mine = candidate.get("info_tensor_specs") or {}
            if published != mine:
                if strict_info_specs:
                    raise ValueError("Published metric schema differs from authoritative learner declarations")
                missing = sorted(set(published) - set(mine))
                extra = sorted(set(mine) - set(published))
                differing = sorted(k for k in set(published) & set(mine) if published[k] != mine[k])
                print(f"[EnvInfoSharing] adopting the published info specs for {buffer_name}: "
                      f"missing here {missing}, extra here {extra}, differing {differing}", flush=True)
                if adopted is not None:
                    adopted.clear()
                    adopted.update(published)
            return False

        def publish() -> bool:
            if info_path.exists():
                return validate_existing()
            # Only fully written metadata is visible, and exactly one rollout wins.
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=info_path.parent,
                prefix=f".{info_path.name}.", suffix=".tmp", delete=False,
            ) as staging:
                try:
                    json.dump(info_data, staging, indent=2)
                    staging.close()
                    try:
                        os.link(staging.name, info_path)
                    except FileExistsError:
                        return validate_existing()
                finally:
                    os.unlink(staging.name)
            return True

        if writer is None and metadata_seal is None:
            return publish()

        from dex_scale.utils.surgery_metadata import WriterRecord, admit_records, check_same_task

        # Serialize before opening any files, including the persistent lock file.
        normalized_extras = json.loads(json.dumps(info_data["extras"]))
        with _writer_lock(info_path):
            state = _read_writers(info_path)
            records = state.writers
            if writer is not None:
                record = WriterRecord(writer, task, normalized_extras)
                previous = records.get(writer)
                if previous is not None and previous.task != task:
                    raise ValueError(f"Collector {writer} changed task from {previous.task!r} to {task!r}")
                check_same_task([*records.values(), record])
                if state.seal is not None:
                    state.seal = admit_records(state.seal, [record])
                records[writer] = record
            admitted = None if metadata_seal is None else _validate_seal(state, metadata_seal)
            if metadata_connection is not None:
                if info_path.exists():
                    validate_existing()
                metadata_connection.check_record(record)
            result = publish()
            if metadata_seal is not None:
                _seal_info(info_path, metadata_seal)
                state.seal = admitted
            _write_writers(info_path, state)
            return result

    @staticmethod
    def expect_tasks(buffer_name: str, tasks: list[str], obs_stats: dict[str, str]) -> None:
        """Publish the orchestrator's actual initial task assignments and shared choice."""
        from dex_scale.utils.surgery_metadata import validate_obs_stats

        if not tasks or any(not isinstance(task, str) or not task for task in tasks):
            raise ValueError("Expected collector tasks must be nonempty names")
        expected = sorted(set(tasks))
        declared = validate_obs_stats(obs_stats)
        info_path = EnvInfoSharing._get_info_path(buffer_name)
        with _writer_lock(info_path):
            state = _read_writers(info_path)
            if state.expected_tasks is not None and (state.expected_tasks != expected or state.obs_stats != declared):
                raise ValueError("Initial collector tasks and teacher_obs_stats were already declared differently")
            if state.seal is not None and state.seal.obs_stats != declared:
                raise ValueError("teacher_obs_stats differs from the learner's sealed declaration")
            state.expected_tasks = expected
            state.obs_stats = declared
            _write_writers(info_path, state)

    @staticmethod
    def wait_for_writers(buffer_name: str, timeout: float) -> tuple[dict[str, "WriterRecord"], dict[str, str]]:
        """Wait for at least one identified collector of every node-local task.

        Returns every record currently published, including duplicate task collectors.
        Anonymous schema publications cannot satisfy this construction barrier.
        """
        info_path = EnvInfoSharing._get_info_path(buffer_name)
        writers_path = info_path.with_suffix(".writers.json")
        deadline = time.monotonic() + timeout

        def read() -> tuple[_WriterState, list[str]]:
            state = _read_writers(info_path)
            if state.expected_tasks is None:
                return state, ["orchestrator never published its collector tasks"]
            missing = sorted(set(state.expected_tasks) - {record.task for record in state.writers.values()})
            return state, missing

        state, missing = read()
        if not missing:
            return state.writers, state.obs_stats
        with _watch_env_info_file(writers_path) as watch_fd:
            state, missing = read()
            while missing:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Collector env info missing for tasks {missing} after {timeout}s ({writers_path})")
                if _wait_for_env_info_event(watch_fd, writers_path, remaining):
                    state, missing = read()
        return state.writers, state.obs_stats

    @staticmethod
    def load_seal(buffer_name: str) -> "MetadataSeal | None":
        """Read the learner's immutable reconciliation result, if already sealed."""
        return _read_writers(EnvInfoSharing._get_info_path(buffer_name)).seal

    @staticmethod
    def seal(buffer_name: str, seal: "MetadataSeal") -> None:
        """Seal learner extras, validating even publications newer than its snapshot."""
        info_path = EnvInfoSharing._get_info_path(buffer_name)
        with _writer_lock(info_path):
            state = _read_writers(info_path)
            admitted = _validate_seal(state, seal)
            _seal_info(info_path, seal)
            state.seal = admitted
            _write_writers(info_path, state)
    
    @staticmethod
    def try_load_env_info(buffer_name: str) -> Optional[Tuple]:
        """
        Try to load environment info from shared file (non-blocking).
        
        Args:
            buffer_name: Name of the shared buffer
        
        Returns:
            Tuple of (obs_shape, action_shape, config_path, obs_shape_metadata,
                     state_shape, rnn_info, info_tensor_specs,
                     obs_groups, obs_space_shapes, extras, builds)
            - obs_shape_metadata is always present (dict with 'is_dict' and 'keys')
            - state_shape can be tuple, dict, or None
            - rnn_info is None for non-RNN policies
            - info_tensor_specs is None or dict of {key: {'shape': tuple, 'dtype': str}}
            - obs_groups is None for writers that didn't supply it
            - obs_space_shapes is None for writers that didn't supply it
            - extras is an empty dict for writers that didn't supply it —
              algorithm-specific overflow channel (e.g. SFZ play_extras)
            None if file doesn't exist OR config_path is missing
        """
        info_path = EnvInfoSharing._get_info_path(buffer_name)
        
        if not info_path.exists():
            return None
        
        try:
            with open(info_path, 'r') as f:
                info_data = json.load(f)
            
            obs_shape = tuple(info_data['obs_shape'])
            action_shape = tuple(info_data['action_shape'])
            config_path = info_data.get('config_path')
            obs_shape_metadata = info_data.get('obs_shape_metadata', {'is_dict': False, 'keys': {}})
            
            # Handle state_shape deserialization (can be tuple, dict, or None)
            state_shape = info_data.get('state_shape')
            if state_shape is not None:
                if isinstance(state_shape, dict):
                    # Dict state space (actor-critic) - convert lists back to tuples
                    state_shape = {key: tuple(shape) for key, shape in state_shape.items()}
                else:
                    # Standard list/tuple state space
                    state_shape = tuple(state_shape)
            
            rnn_info = info_data.get('rnn_info')  # RNN dimensions (None for non-RNN)
            info_tensor_specs = info_data.get('info_tensor_specs')  # Info tensor specs (None if not available)
            obs_groups = info_data.get('obs_groups')  # dex-rl obs grouping (None for legacy writers)
            obs_space_shapes_raw = info_data.get('obs_space_shapes')  # Per-key shapes (None for legacy writers)
            extras = dict(info_data.get('extras') or {})  # Algorithm-specific overflow
            builds = dict(info_data.get('builds') or {})  # Empty for writers predating the guard

            # Convert list shapes back to tuples in info_tensor_specs
            if info_tensor_specs:
                for key in info_tensor_specs:
                    if 'shape' in info_tensor_specs[key]:
                        info_tensor_specs[key]['shape'] = tuple(info_tensor_specs[key]['shape'])

            # Convert list shapes back to tuples in obs_shape_metadata
            if 'keys' in obs_shape_metadata:
                for key in obs_shape_metadata['keys']:
                    if 'shape' in obs_shape_metadata['keys'][key]:
                        obs_shape_metadata['keys'][key]['shape'] = tuple(obs_shape_metadata['keys'][key]['shape'])

            # Convert obs_space_shapes lists back to tuples
            obs_space_shapes = None
            if obs_space_shapes_raw:
                obs_space_shapes = {k: tuple(s) for k, s in obs_space_shapes_raw.items()}

            # Config path is REQUIRED - return None if missing
            if not config_path:
                return None

            return (
                obs_shape, action_shape, config_path, obs_shape_metadata,
                state_shape, rnn_info, info_tensor_specs,
                obs_groups, obs_space_shapes, extras, builds,
            )
        except Exception as e:
            import warnings
            warnings.warn(f"Could not load environment info from {info_path}: {e}")
            return None
    
    @staticmethod
    def wait_for_env_info(buffer_name: str, timeout: float = 300.0) -> Tuple:
        """
        Wait for environment info to be written by rollout process (blocking).
        
        This is used by the learner process to wait for the first rollout to start
        and discover environment dimensions + config path + RNN info + info tensors before creating the model.
        
        Args:
            buffer_name: Name of the shared buffer
            timeout: Maximum time to wait in seconds
        
        Returns:
            Tuple of (obs_shape, action_shape, config_path, obs_shape_metadata, state_shape, rnn_info, info_tensor_specs)
            - config_path is GUARANTEED to be present (not None)
            - obs_shape_metadata is always present (dict with 'is_dict' and 'keys')
            - state_shape can be tuple, dict, or None
            - rnn_info is None for non-RNN policies
            - info_tensor_specs is None or dict of {key: {'shape': tuple, 'dtype': str}}
        
        Raises:
            TimeoutError: If env info file not found OR config_path missing within timeout
        """
        info_path = EnvInfoSharing._get_info_path(buffer_name)
        
        timeout_message = (
            f"Environment info not ready after {timeout}s (file: {info_path}). "
            "Make sure the rollout process started and published its algorithm configuration."
        )
        if timeout <= 0:
            raise TimeoutError(timeout_message)
        start_time = time.monotonic()
        deadline = start_time + timeout
        # Restarts and the second config/schema read use the existing publication.
        info = EnvInfoSharing.try_load_env_info(buffer_name)
        if info is not None:
            return info

        next_progress = start_time + 10.0
        with _watch_env_info_file(info_path) as watch_fd:
            # Publication between the first read and watch registration is safe.
            info = EnvInfoSharing.try_load_env_info(buffer_name)
            while info is None:
                now = time.monotonic()
                if now >= deadline:
                    break
                changed = _wait_for_env_info_event(
                    watch_fd, info_path, min(deadline, next_progress) - now,
                )
                now = time.monotonic()
                if changed:
                    info = EnvInfoSharing.try_load_env_info(buffer_name)
                if info is not None:
                    return info
                if now >= next_progress:
                    print(f"[EnvInfoSharing] Still waiting for env info... ({now - start_time:.0f}s elapsed)")
                    print(f"[EnvInfoSharing]   File: {info_path}")
                    print("[EnvInfoSharing]   Make sure rollout process is started and writing config path")
                    next_progress = now + 10.0
            if info is not None:
                return info

        raise TimeoutError(timeout_message)
    
    @staticmethod
    def cleanup(buffer_name: str) -> bool:
        """
        Clean up environment schema, writer records and learner seal.
        
        This should be called by the orchestrator when shutting down to prevent
        stale files from previous runs.
        
        Args:
            buffer_name: Name of the shared buffer
        
        Returns:
            True if file was deleted, False if it didn't exist
        """
        info_path = EnvInfoSharing._get_info_path(buffer_name)

        try:
            existed = info_path.exists()
            # Keep the lock inode stable for any publisher already waiting on it.
            if info_path.with_suffix(".writers.lock").exists():
                with _writer_lock(info_path):
                    info_path.unlink(missing_ok=True)
                    info_path.with_suffix(".writers.json").unlink(missing_ok=True)
            else:
                info_path.unlink(missing_ok=True)
            return existed
        except Exception as e:
            import warnings
            warnings.warn(f"Could not cleanup environment info file {info_path}: {e}")
            return False


@contextmanager
def _writer_lock(info_path: Path) -> Iterator[None]:
    with info_path.with_suffix(".writers.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read_writers(info_path: Path) -> _WriterState:
    from dex_scale.utils.surgery_metadata import MetadataSeal, WriterRecord

    path = info_path.with_suffix(".writers.json")
    try:
        serialized = path.read_text()
    except FileNotFoundError:
        return _WriterState({}, None, None, {})
    state = json.loads(serialized)
    records = {key: WriterRecord(**record) for key, record in state["writers"].items()}
    seal = None if state["seal"] is None else MetadataSeal(**state["seal"])
    return _WriterState(records, seal, state["expected_tasks"], state["obs_stats"])


def _write_writers(info_path: Path, state: _WriterState) -> None:
    serialized = json.dumps(asdict(state), indent=2)
    _replace_json(info_path.with_suffix(".writers.json"), serialized)


def _validate_seal(state: _WriterState, seal: "MetadataSeal") -> "MetadataSeal":
    """The seal to store once ``seal`` agrees with the stored one: the stored seal (else ``seal``) with the tasks
    ``seal`` admitted and the published records admitted too (:func:`admit_records`)."""
    from dex_scale.utils.surgery_metadata import admit_records

    stored = seal
    if state.seal is not None:
        existing = json.dumps([state.seal.extras, state.seal.obs_stats], sort_keys=True)
        proposed = json.dumps([seal.extras, seal.obs_stats], sort_keys=True)
        if existing != proposed:
            raise ValueError("Learner metadata is already sealed with a different reconciliation result")
        # A transported seal can carry tasks admitted elsewhere since this host stored its copy.
        stored = admit_records(state.seal, seal.admitted_records())
    if state.expected_tasks is not None and state.obs_stats != seal.obs_stats:
        raise ValueError("Learner seal differs from the orchestrator's teacher_obs_stats declaration")
    return admit_records(stored, state.writers.values())


def _seal_info(info_path: Path, seal: "MetadataSeal") -> None:
    info = json.loads(info_path.read_text())
    extras = json.loads(json.dumps(seal.extras))
    if info["extras"] != extras:
        info["extras"] = extras
        _replace_json(info_path, json.dumps(info, indent=2))


def _replace_json(path: Path, serialized: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as staging:
        try:
            staging.write(serialized)
            staging.close()
            os.replace(staging.name, path)
        finally:
            Path(staging.name).unlink(missing_ok=True)


# Linux inotify watches are private to a waiting reader and vanish on close/exit.
# The metadata itself remains node-local in /tmp; this adds no network transport.
_IN_CLOSE_WRITE = 0x00000008
_IN_MOVED_TO = 0x00000080
_IN_CREATE = 0x00000100
_IN_DELETE_SELF = 0x00000400
_IN_MOVE_SELF = 0x00000800
_IN_UNMOUNT = 0x00002000
_IN_Q_OVERFLOW = 0x00004000
_IN_IGNORED = 0x00008000
_IN_ONLYDIR = 0x01000000
_PUBLICATION_EVENTS = _IN_CLOSE_WRITE | _IN_MOVED_TO | _IN_CREATE
_INVALID_WATCH_EVENTS = _IN_DELETE_SELF | _IN_MOVE_SELF | _IN_UNMOUNT | _IN_IGNORED
_EVENT_HEADER = struct.Struct("iIII")


@contextmanager
def _watch_env_info_file(path: Path) -> Iterator[int]:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Waiting for environment info requires Linux inotify")
    libc = ctypes.CDLL(None, use_errno=True)
    init = libc.inotify_init1
    init.argtypes = [ctypes.c_int]
    init.restype = ctypes.c_int
    add_watch = libc.inotify_add_watch
    add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    add_watch.restype = ctypes.c_int
    fd = init(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, f"Cannot create environment-info watch: {os.strerror(error)}", str(path))
    try:
        mask = _PUBLICATION_EVENTS | _IN_DELETE_SELF | _IN_MOVE_SELF | _IN_ONLYDIR
        if add_watch(fd, os.fsencode(path.parent), mask) < 0:
            error = ctypes.get_errno()
            raise OSError(error, f"Cannot watch environment-info directory: {os.strerror(error)}", str(path.parent))
        yield fd
    finally:
        os.close(fd)


def _wait_for_env_info_event(fd: int, path: Path, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    filename = os.fsencode(path.name)
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if not poller.poll(math.ceil(remaining * 1000)):
            return False
        events = os.read(fd, 65536)
        offset = 0
        changed = False
        while offset < len(events):
            _, mask, _, name_length = _EVENT_HEADER.unpack_from(events, offset)
            offset += _EVENT_HEADER.size
            name = events[offset : offset + name_length].rstrip(b"\0")
            offset += name_length
            if mask & _INVALID_WATCH_EVENTS:
                raise RuntimeError(f"Environment-info directory watch was invalidated: {path.parent}")
            if mask & _IN_Q_OVERFLOW or (name == filename and mask & _PUBLICATION_EVENTS):
                changed = True
        if changed:
            return True

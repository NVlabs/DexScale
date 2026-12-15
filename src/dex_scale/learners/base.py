"""
Base learner with all dex_scale infrastructure built-in.

Handles buffers, IPC, config, W&B logging, DDP, etc.
Subclasses only implement framework-specific training logic.
"""

import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, FrozenSet, List, Optional

import torch
import torch.distributed as dist

from dex_scale.lifecycle.hook import Phase, dispatch, instantiate_hooks
from dex_scale.policy_sharing import SharedPolicy
from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig, StorageTensorSpec
from dex_scale.utils import config_overrides, ipc, metrics_utils, paths, wandb_utils
from dex_scale.utils.build_info import check_builds_match, describe_builds
from dex_scale.utils.checkpoint_spec import is_remote_checkpoint_spec, localize_checkpoint, own_run_checkpoint
from dex_scale.utils.env_info_sharing import EnvInfoSharing
from dex_scale.utils.startup_budgets import PG_TIMEOUT_S, STARTUP_TIMEOUT_S


def _joins_elastic_cohort(config: Dict[str, Any]) -> bool:
    """An elastic learner admitted after the first generation restores its donor's state, so it neither
    waits for collectors nor seeds."""
    connection = config.get('elastic_connection')
    return connection is not None and connection['generation'] > 1


def _all_gather_object(obj: Any) -> list:
    """One object from every rank of the default process group, in rank order."""
    gathered: list = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, obj)
    return gathered


class Learner(ABC):
    """Base learner: provides buffer, policy-IPC, config, W&B, DDP, checkpointing.

    Subclasses implement framework-specific bits:
        - load_algorithm_config / create_policy / get_extra_buffer_tensors / run
    Optional overrides:
        - get_networks_for_sharing (default None = no policy IPC)
        - _apply_config_overrides, get_checkpoint_state / restore_checkpoint_state,
          on_shutdown

    Rollout workers are the only data producers — learners read from
    ``self.storage`` (filled by rollouts, from sim or offline data).
    """

    # Implementation-specific dispatch-control keys lifted out of
    # ``config['config_overrides']`` onto ``self.config`` at init time.
    # These are knobs that select *which* code path to run (algorithm
    # name, teacher-checkpoint path, ...) rather than tweaking the YAML
    # — they belong on ``self.config`` directly, not in the override
    # stream that feeds the framework config parser. Subclasses extend
    # by declaring their own ``variant_keys`` class attribute.
    variant_keys: ClassVar[FrozenSet[str]] = frozenset()
    # Learners declare fields that cannot affect loaded rollouts.
    # Unknown learners permit no learner-only configuration changes.
    learner_config_fields: ClassVar[FrozenSet[str]] = frozenset()
    collective_context = None
    # (records, declared teacher_obs_stats) of this node's collectors once discovered; see _seed_extras.
    _collector_metadata = None
    _restored_checkpoint: str | None = None

    def __init__(self, config: Dict[str, Any]):
        if config.get('resume_own_run') and not config.get('wandb_run_id'):
            raise ValueError('--resume_own_run requires --wandb_run_id for both recovery and logging')
        self._lift_variant_keys(config)
        self.config = config
        self._launch_record_uploaded = False
        self.task = config['task']
        # Always store device as string for JSON serialization
        self.device = config.get('policy_device', 'cuda:0')

        # Infrastructure (created during setup)
        self.storage: SharedGPUStorage | None = None
        self.policy_manager = None
        self.env_info = None
        self.algorithm_config = None
        self._ready_shm_name = None  # Set by setup()

        # on_shutdown called twice by finally blocks (loop + runner).
        self._shutdown_done = False

        # Fleet startup phase; setup() opens the real one when the barrier is on.
        from dex_scale.lifecycle.startup_phase import NullStartupPhase
        self._startup = NullStartupPhase()

        from dex_scale.lifecycle.learner_session import LearnerSession
        buffer_name = config.get('buffer_name')
        self._session = LearnerSession(buffer_name) if buffer_name else None
        self._connection_generation: str | None = None
        self._iteration_stop = None
        self.collective_context = None

        # max_iterations: subclass sets from experiment config (not CLI).
        self.current_iteration = 0
        self._training_start_reported = False
        self.max_iterations = None

        # Throughput windowing (see _update_throughput).
        self._tput_train_start = None
        self._tput_win_start_t = None
        self._tput_win_start_steps = 0
        self._tput_windowed = 0.0

        self.distributed = config.get('distributed', False)
        self.rank = config.get('rank', 0)
        self.world_size = config.get('world_size', 1)
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))

        # Lifecycle hooks — see dex_scale.lifecycle. Instantiate once
        # here; the lifetime of each Hook instance matches the learner.
        self._hooks = instantiate_hooks(config.get('hooks') or [])
        self._first_update_dispatched = False

    @classmethod
    def _compute_variant_keys(cls) -> FrozenSet[str]:
        """Return the active set of dispatch keys for this learner.

        Default: ``cls.variant_keys`` (static class attribute).
        Subclasses can override to compute dynamically — for example,
        :class:`DexRLLearner` unions its own keys with every algorithm's
        ``variant_keys`` from the dex_rl registry, so new plug-in
        algos add knobs without editing this class.
        """
        return cls.variant_keys

    @classmethod
    def _lift_variant_keys(cls, config: Dict[str, Any]) -> None:
        """Pull dispatch tokens out of ``config['config_overrides']``
        onto ``config`` directly.

        The active key set comes from :meth:`_compute_variant_keys`, so
        subclasses can broaden it dynamically. Tokens are CLI-style
        ``key=value`` strings (the form ``task_args`` produces).
        Anything not in the dispatch set stays in the override list and
        flows to the framework's YAML override parser. Idempotent.
        """
        keys = cls._compute_variant_keys()
        if not keys:
            return
        overrides = config.get('config_overrides') or []
        kept = []
        for token in overrides:
            if '=' in token:
                key, _, value = token.partition('=')
                if key in keys:
                    config[key] = value
                    continue
            kept.append(token)
        config['config_overrides'] = kept

    def setup(self):
        """Initialize learner infrastructure (called by runner)."""
        print(f"[Learner] Setting up learner...")
        # Open the fleet startup phase FIRST: every failure below - the
        # learner-session reservation, load_algorithm_config (for dex-rl learners
        # that holds the first env_info wait, config-path discovery), the
        # replacement config check, env_info, create_policy - must reach the
        # fleet, not leave peers waiting to the deadline. It only touches the
        # elastic agent's store, so it needs nothing this block produces. Its
        # clock (env_info wait + ready wait) is armed here, and only when the
        # barrier is on; otherwise the null phase keeps node-local budgets.
        from dex_scale.lifecycle.startup_phase import learner_ready_budget, open_startup_phase, session_stop_requested
        self._startup = open_startup_phase(
            rank=self.rank, world_size=self.world_size, budget_s=learner_ready_budget(self.config),
            run_id=str(self.config.get("run_name") or self.config.get("experiment_name") or "dex_scale"),
            log=lambda m: print(m, flush=True),
            should_abort=lambda: session_stop_requested(self._session))
        # The allocation owner (fixed cohort: local rank 0; elastic: the node's
        # first learner) reserves the session, the ready flag and the policy
        # topology. Other owners of the same allocation join it: fixed peers
        # before it is ready, elastic joiners while it is ready.
        layout = self.config.get('shard_layout')
        self._owns_allocation = bool(layout['create']) if layout else self.local_rank == 0
        self._retiring = False
        with self._startup.covering():
            if self._session is not None and self._owns_allocation:
                self._connection_generation = self._session.begin(
                    owner_count=self.local_world_size, launch_id=self.config.get('learner_launch_id', ''))
            elif self._session is not None:
                deadline = time.monotonic() + self.config.get('startup_timeout', STARTUP_TIMEOUT_S)
                joinable = {"starting", "draining", "ready"} if layout else {"starting", "draining"}
                while True:
                    endpoint = self._session.read()
                    if endpoint is not None and endpoint.state in joinable:
                        self._connection_generation = endpoint.generation
                        if endpoint.state == "draining":
                            raise RuntimeError("learner allocation is already draining")
                        break
                    if endpoint is not None and endpoint.state == "stopped":
                        raise RuntimeError("experiment stopped before the coordinator reserved storage")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("the node's coordinator has not reserved learner storage")
                    time.sleep(0.05)

            # Use run_name from orchestrator, or generate one
            if self.config.get('run_name'):
                self.run_name = self.config['run_name']
            else:
                experiment_name = self.config.get('experiment_name', self.config.get('task', 'experiment'))
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                self.run_name = f"{experiment_name}_{timestamp}"

            print(f"[Learner] Loading algorithm configuration...")
            self.algorithm_config = self.load_algorithm_config()
            self._apply_config_overrides()
            if self.config.get('learner_config') or self.config.get('learner_config_digest'):
                self._apply_learner_config(self.config.get('learner_config'))
            import hashlib
            import json

            from dex_scale.utils.env_reuse import to_plain
            config_digest = hashlib.sha256(
                json.dumps(to_plain(self.connection_config()), sort_keys=True).encode()).hexdigest()
            if self._session is not None and self._owns_allocation:
                self._session.validate_config(self._connection_generation, config_digest)
            elif self._session is not None and self.config.get('shard_layout') is None:
                self._session.validate_config(self._connection_generation, config_digest)
            # An elastic joiner enters a READY session; the elastic manager has
            # already compared its configuration digest with every member.

            if self.config.get('wandb_project'):
                self._setup_wandb()
                print(f"[Learner] ✓ W&B tracking enabled")
                print(f"[Learner]   Project: {self.config.get('wandb_project')}")
                print(f"[Learner]   Run:     {self.run_name}")
                print(f"[Learner]   Entity:  {self.config.get('wandb_entity')}")

            print(f"[Learner] Waiting for environment info from rollout...")
            self.env_info = self._discover_env_info()
            print(f"[Learner] ✓ Loaded environment info from rollout process")
            self._print_env_info()
            # No torch collective until EVERY rank's rollouts are up:
            # create_policy() is the first cross-node touch (dex-rl's
            # DistributedContext.from_env -> init_process_group).
            self._startup.wait()

            # Still inside the abort span: a rank that dies here names its cause,
            # and a rank whose pg init then fails raises that cause instead.
            self._seed_extras(self.env_info)
            print(f"[Learner] Creating policy...")
            self.create_policy(self.env_info)
        print(f"[Learner] ✓ Policy created")
        if self.config.get('wandb_project'):
            wandb_utils.update_wandb_config(self.resolved_algorithm_config(), rank=self.rank)

        if self.config.get('use_buffer', True):
            buffer_name = self.config.get('buffer_name')
            print(f"[Learner rank={self.local_rank}] Creating shared buffer (shard {self.local_rank})...")
            self.storage = self.create_storage(self.env_info)
            print(f"[Learner rank={self.local_rank}] ✓ Buffer shard created: {buffer_name}")
        if self.storage is not None:
            self._on_buffer_ready()

        # Each rank exports its policy; rank zero owns topology and version.
        networks_for_sharing = self.get_networks_for_sharing()
        if networks_for_sharing is not None:
            print(f"[Learner]   Sharing networks: {list(networks_for_sharing.keys())}")
            print(f"[Learner rank={self.local_rank}] Creating policy manager for IPC...")
            self.policy_manager = self._create_policy_manager(networks_for_sharing)
            print(f"[Learner rank={self.local_rank}] ✓ Policy manager ready")
            self._on_policy_manager_ready(self.policy_manager)
        else:
            self.policy_manager = None
            print(f"[Learner] No policy sharing (get_networks_for_sharing() returned None)")

        if self.distributed:
            print(f"[Learner] Initializing DDP (rank {self.rank}/{self.world_size})...")
            self._init_distributed()
            print(f"[Learner] ✓ DDP initialized")

        # Initial elastic membership supplies the context used by the recovery vote.
        self._before_ready()
        checkpoint = self._resume_spec()
        if checkpoint:
            print(f"[Learner] Loading checkpoint: {checkpoint}")
            self.load_checkpoint(checkpoint)
            print(f"[Learner] ✓ Checkpoint loaded")
        if self._session is not None:
            from dex_scale.lifecycle.learner_stop import LearnerStop
            self._iteration_stop = LearnerStop(
                self._session, self._connection_generation,
                distributed=self.distributed and self.world_size > 1,
                context=self.collective_context)
        # Frozen exports belong to each rank and must include checkpoint/DDP
        # weights before readiness. The manager gates the shared version bump.
        if self.policy_manager is not None:
            if self.config.get('elastic_connection') is not None:
                self.policy_manager.publish(version=self.current_iteration + 1)
            else:
                self.policy_manager.publish()
            if self.config.get('shard_layout') is not None:
                self._update_policy_topology(present=True)
        if self.distributed and dist.is_initialized() and self.collective_context is None:
            dist.barrier()
        if self._owns_allocation:
            buffer_name = self.config.get('buffer_name', 'experiences')
            self._ready_shm_name = ipc.signal_ready(f"{buffer_name}_ready")
            if self._session is not None:
                self._session.publish_ready(self._connection_generation, config_digest=config_digest)

        print(f"[Learner] ✓ Setup complete!")
        self._dispatch_hooks_setup_complete()
        self._after_ready()

    def _before_ready(self) -> None:
        """Finish host-owned membership before advertising the allocation."""

    def _after_ready(self) -> None:
        """Acknowledge readiness to a host-owned launch operation."""

    def _update_policy_topology(self, *, present: bool) -> None:
        """Elastic owners publish their own (shard -> device) entry; rollouts pick the colocated one.

        Serialized by the replay metadata lock, which every owner of the
        allocation shares; the fixed cohort's rank 0 writes its topology itself.
        """
        if self.policy_manager is None or self.storage is None:
            return
        shard = self.config['shard_layout']['index']
        with self.storage.metadata:
            SharedPolicy.update_topology(self.policy_manager.topology_path,
                                         {shard: str(self.device)} if present else {}, remove=() if present else (shard,))

    def _on_storage_drained(self) -> None:
        """Record final allocation counters before releasing owner storage."""

    def connection_config(self) -> Dict[str, Any]:
        """Declarative configuration loaded rollouts require across replacements.

        Learners exclude injected runtime objects and checkpoint locations.
        Called before policy construction mutates framework configuration.
        """
        from dex_scale.lifecycle.learner_config import connection_config
        return connection_config(self.algorithm_config, self.learner_config_fields)

    @classmethod
    def validate_learner_config(cls, path: str) -> dict[str, Any]:
        """Validate before stopping a running learner and again at replacement setup."""
        from dex_scale.lifecycle.learner_config import load_overrides
        return load_overrides(path, cls.learner_config_fields)

    def _apply_learner_config(self, path: str | None) -> None:
        from dex_scale.lifecycle.learner_config import merge_overrides, overrides_digest
        overrides = self.validate_learner_config(path) if path else {}
        expected = self.config.get('learner_config_digest')
        if expected is not None and overrides_digest(overrides) != expected:
            raise ValueError("learner_config changed after preparation; refusing replacement setup")
        for section in overrides:
            if not isinstance(self.algorithm_config.get(section), dict):
                raise ValueError(f"learner_config cannot introduce absent section {section!r}; "
                                 "start a new experiment to change learner components")
        self.algorithm_config = merge_overrides(self.algorithm_config, overrides)

    def _dispatch_hooks_setup_complete(self) -> None:
        """Fire :attr:`Phase.LEARNER_SETUP_COMPLETE` on registered hooks.

        Separate method so subclasses with non-default dispatch
        behaviour can override without touching the rest of setup().
        """
        self._dispatch_hooks(Phase.LEARNER_SETUP_COMPLETE)

    def _dispatch_hooks_first_update(self) -> None:
        """Fire :attr:`Phase.LEARNER_FIRST_UPDATE` after the first logged update; later calls return.

        Setup complete is too early for run-time artifacts: the loggers are built in
        ``run()``, and collectors fire their own setup-complete hooks only after this
        learner is ready. A collector writes replay only once those hooks have returned,
        so the artifacts of the collectors that supplied the first batch exist by then.
        A collector still in setup, or one added or restarted later, is not waited for.
        """
        if self._first_update_dispatched:
            return
        self._first_update_dispatched = True
        self._dispatch_hooks(Phase.LEARNER_FIRST_UPDATE)

    def _dispatch_hooks(self, phase: Phase) -> None:
        dispatch(self._hooks, phase, source=self, run_dir=paths.run_dir(self.config))

    # ==================== Infrastructure (Implemented) ====================

    def _apply_config_overrides(self):
        """
        Apply Hydra-style config overrides to algorithm_config.

        Overrides from orchestrator (via --task_args) are applied to self.algorithm_config
        using the 'agent.' prefix for algorithm config.

        Override this method for custom override logic (e.g., custom config namespaces).
        """
        overrides = self.config.get('config_overrides', [])
        if not overrides:
            return

        print(f"\n[Learner] Applying configuration overrides:")
        self.algorithm_config = config_overrides.clean_and_apply_overrides(
            self.algorithm_config, overrides, prefix_to_strip='agent.', context='Learner'
        )
        print()

        # Sync buffer_config with overridden values
        synced = config_overrides.sync_buffer_config(self.algorithm_config)
        for item in synced:
            print(f"[Learner] ✓ Synced buffer_config.{item}")

    def _discover_env_info(self) -> Dict[str, Any]:
        """Wait for the rollout to publish env metadata, return the wire dict.

        Algorithm-agnostic — no flat-dim derivation here. Consumers that
        need scalar dims (e.g. ``DexRLLearner`` building an ``EnvInfo``
        from this dict) derive them themselves; ``EnvInfo.from_dict``
        already does so from ``obs_groups + obs_space_shapes`` (with a
        ``prod(obs_shape)`` fallback for flat-obs envs).
        """
        buffer_name = self.config.get('env_info_name') or self.config.get('buffer_name', 'default_buffer')
        (obs_shape, action_shape, config_path, obs_shape_metadata,
         state_shape, rnn_info, info_tensor_specs,
         obs_groups, obs_space_shapes, extras, builds) = \
            EnvInfoSharing.wait_for_env_info(
                buffer_name, timeout=self._startup.remaining() or self.config.get('startup_timeout', STARTUP_TIMEOUT_S))
        from dex_scale.utils.build_info import loaded_builds
        mine = loaded_builds()
        check_builds_match(builds, mine)
        print(f"[Learner] {describe_builds(builds, mine)}")
        environment = {}
        if _joins_elastic_cohort(self.config):
            # The cohort already seeded from its collectors and sealed the result into this publication.
            if EnvInfoSharing.load_seal(buffer_name) is None:
                raise RuntimeError(f"Elastic learner joined {buffer_name!r} before the cohort sealed its "
                                   f"collectors' env extras")
            environment['extras'] = extras
        else:
            # Inside the fleet startup span: a node whose collectors never publish fails here, naming the tasks.
            # The extras are reconciled across every rank's collectors before create_policy (_seed_extras).
            self._collector_metadata = EnvInfoSharing.wait_for_writers(
                buffer_name, timeout=self._startup.remaining() or self.config.get('startup_timeout', STARTUP_TIMEOUT_S))

        if self.config.get('config') is None and config_path:
            print(f"[Learner] ✓ Received config from rollout: {config_path}")
            self.config['config'] = config_path

        return {
            'obs_shape': obs_shape,
            'action_shape': action_shape,
            'state_shape': state_shape,
            'obs_shape_metadata': obs_shape_metadata,
            'rnn_info': rnn_info,
            'info_tensor_specs': info_tensor_specs,
            'obs_groups': obs_groups,
            'obs_space_shapes': obs_space_shapes,
            **environment,
            'builds': builds,
        }

    def _seed_extras(self, env_info: dict[str, Any]) -> None:
        """Give every learner its collectors' env extras, reconciled learner-wide, before ``create_policy``.

        An elastic joiner already holds the cohort's sealed extras from ``_discover_env_info``.
        """
        if self._collector_metadata is None:
            return
        # A fixed cohort spans nodes; an elastic cohort starts on one node, so it reconciles that node's collectors.
        spans_nodes = (self.distributed and self.world_size > self.local_world_size
                       and self.config.get('elastic_connection') is None)
        if spans_nodes:
            # Every rank is past the startup barrier, so the gather can be the first collective.
            self._init_distributed()
        env_info['extras'] = self._learner_wide_extras(_all_gather_object if spans_nodes else None)

    def _learner_wide_extras(self, gather: Callable[[Any], list] | None) -> dict:
        """Every collector's env extras reconciled across the learner, sealed for later collectors.

        ``gather`` all-gathers one object from every rank of a cohort spanning nodes (``None`` on one node).
        Each rank reconciles the same records, so every rank seeds the same student; each node's allocation
        owner seals the result into its node's publication.
        """
        from dex_scale.utils.surgery_metadata import WriterRecord, seal_records

        records, obs_stats = self._collector_metadata
        buffer_name = self.config.get('env_info_name') or self.config.get('buffer_name', 'default_buffer')
        sealed = EnvInfoSharing.load_seal(buffer_name)
        if sealed is not None:
            # A restarted learner is built from what its predecessor sealed: a task admitted after the seal
            # (its union-key values outside it) is not a seeding source.
            seeded = set(sealed.sources.values())
            records = {writer: record for writer, record in records.items() if record.task in seeded}
        if gather is not None:
            # Writer ids are node-local: name each node by its first global rank.
            node = self.rank - self.local_rank
            gathered = gather((node, records, obs_stats))
            declared = {json.dumps(stats, sort_keys=True) for _, _, stats in gathered}
            if len(declared) != 1:
                raise ValueError(f"Learner nodes declare different teacher_obs_stats: {sorted(declared)}")
            records = {f"rank{first}/{writer}": WriterRecord(f"rank{first}/{writer}", record.task, record.extras)
                       for first, node_records, _ in gathered for writer, record in node_records.items()}
        seal = seal_records(records, obs_stats)
        if self._owns_allocation:
            EnvInfoSharing.seal(buffer_name, seal)
        print(f"[Learner] ✓ Seeding from {len(records)} collector(s): {seal.extras}")
        return seal.extras

    def _print_env_info(self):
        """Pretty-print environment info."""
        obs_shape_metadata = self.env_info.get('obs_shape_metadata', {})

        if obs_shape_metadata.get('is_dict', False):
            # Dict observations
            print(f"[Learner]   Obs type: Dict ({len(obs_shape_metadata['keys'])} keys)")
            for key, info in obs_shape_metadata['keys'].items():
                print(f"[Learner]     {key}: shape={info['shape']}, dtype={info['dtype']}")
        else:
            # Standard observations
            print(f"[Learner]   Obs shape: {self.env_info.get('obs_shape')}")

        print(f"[Learner]   Action shape: {self.env_info.get('action_shape')}")

        if self.env_info.get('state_shape'):
            print(f"[Learner]   State shape:  {self.env_info.get('state_shape')}")

        if self.env_info.get('rnn_info'):
            print(f"[Learner]   RNN info:     {self.env_info.get('rnn_info')}")

    def replay_rules(self) -> dict[str, Any]:
        """The algorithm's replay rules for the shared buffer (retention,
        flow_control, min_complete_slots), read from the algorithm's own
        config by learners that have one. Merged into the buffer's data plane so
        every process attached to the buffer — writers included — runs the
        same rules. Default: none (mechanism-only defaults)."""
        return {}

    def _buffer_replay_config(self) -> dict[str, Any] | None:
        """NodeConfig's mechanism knobs plus the algorithm's replay rules, one object."""
        replay_buffer = dict(self.config.get('replay_buffer') or {})
        replay_buffer.update(self.replay_rules())
        return replay_buffer or None

    def _p2p_queue_size(self) -> int:
        """Cross-GPU P2P copy-queue depth."""
        return int(self.config.get('p2p_queue_size', 100))

    def _p2p_backpressure_timeout(self) -> float:
        """Seconds a writer waits on a full P2P copy queue before the write fails."""
        return float(self.config.get('p2p_backpressure_timeout', 0.001))

    def get_trailing_buffer_steps(self, env_info: dict[str, Any]) -> dict[str, int]:
        """Physical field names and trailing lengths declared by the algorithm."""
        return {}

    def _resolve_buffer_capacity(self) -> int:
        """Configured slot capacity, tiled by the per-worker fill size.

        A deeper pool allows collection to overlap updates. Stable copied
        rollout weights require learner_inference_policy='frozen'; copy
        transport alone does not freeze the learner's live source tensors.
        """
        envs_per_rollout = self.config.get('envs_per_rollout')
        size = self.config.get('capacity_slots')
        if size is None:
            raise ValueError("capacity_slots must be set explicitly in the experiment config.")
        if size % envs_per_rollout:
            raise ValueError(
                f"capacity_slots={size} must be a multiple of envs_per_rollout={envs_per_rollout}."
            )
        return size

    def _create_policy_manager(self, networks: Dict[str, torch.nn.Module]):
        """Create shared policy storage for IPC with rollouts.

        Passes the full ``networks`` dict straight through to ``SharedPolicy``,
        which publishes an arbitrary set of named networks via CUDA IPC.
        """
        if 'model' not in networks:
            raise ValueError("get_networks_for_sharing() must include 'model' key")

        layout = self.config.get('shard_layout')
        return SharedPolicy(
            policy_name=f"{self.config.get('buffer_name')}_policy",
            networks=networks,
            device=self.device,
            is_owner=True,
            local_rank=self.local_rank if layout is None else layout['index'],
            local_world_size=self.local_world_size,
            creates_shared=None if layout is None else bool(layout['create']),
            inference_policy=self.config.get('learner_inference_policy', 'shared'),
            frozen_publish=self.config.get('frozen_policy_publish', 'best_effort'),
            frozen_reader_drain_s=float(self.config.get('frozen_publish_drain_s', 5.0)),
        )

    def _on_policy_manager_ready(self, policy_manager: SharedPolicy) -> None:
        """Hook called once after ``self.policy_manager`` is constructed
        and the initial version is published.

        Default is a no-op.  Framework-specific subclasses override this to wire their algorithm's
        callbacks to the policy_manager.  Example: registering
        ``policy_manager.recheck_alignment`` against the dex_rl
        algorithm's ``add_post_rewrap_hook`` so DAgger-style unfreezing
        transitions get an immediate IPC-alignment check.

        Defining the hook here (rather than reaching into
        ``self.algo`` from base_learner) keeps base_learner unaware of
        any specific algorithm contract — base_learner only knows
        about ``policy_manager``.
        """
        return None

    def _init_distributed(self):
        """Initialize DDP if not already initialized.

        A framework may initialize torch.distributed before this hook.
        We check if it's already initialized to avoid "initialize twice" error.
        """
        if not dist.is_initialized():
            print(f"[Learner] Initializing torch.distributed (rank {self.rank}/{self.world_size})...")
            dist.init_process_group(
                backend='nccl',
                init_method=f"tcp://{self.config.get('master_addr', 'localhost')}:{self.config.get('master_port', 29500)}",
                rank=self.rank,
                world_size=self.world_size,
                device_id=torch.device(f"cuda:{self.local_rank}"),
                timeout=timedelta(seconds=float(os.environ.get('DEXRL_PG_TIMEOUT_S') or PG_TIMEOUT_S)),
            )
        else:
            print(f"[Learner] torch.distributed already initialized (rank {self.rank}/{self.world_size})")

    # Override sync_tensorboard in subclasses (e.g. dex_rl logs via wandb.log directly)
    _wandb_sync_tensorboard: bool = True

    #: dex_scale run settings surfaced to W&B config (from ``self.config``,
    #: which the server hands the learner at startup). These pin a run's
    #: staleness / overlap regime, learner topology, and seed — logging them
    #: makes the config visible in the UI instead of buried in the launch argv.
    #: Only keys the learner actually receives; the rollout topology
    #: (rollout_gpus / count / sync_strategy) lives in the orchestrator and would
    #: need to be plumbed through run_learner to log here.
    _WANDB_REPLAY_BUFFER_KEYS = (
        "envs_per_rollout", "capacity_slots",
        "learner_batch_slots",
        "learner_inference_policy", "frozen_policy_publish", "frozen_publish_drain_s",
        "learner_gpus", "stale_timeout", "metadata_lock_timeout_s", "world_size", "seed",
    )

    def _setup_wandb(self):
        """Setup W&B logging."""
        if self.config.get('wandb_project'):
            replay_buffer = {k: self.config[k] for k in self._WANDB_REPLAY_BUFFER_KEYS
                          if k in self.config}
            wandb_utils.setup_wandb(
                project=self.config['wandb_project'],
                entity=self.config.get('wandb_entity'),
                run_name=self.run_name,
                algorithm_config=self.algorithm_config,
                sync_tensorboard=self._wandb_sync_tensorboard,
                rank=self.rank,
                notes=self.config.get('wandb_notes'),
                tags=self.config.get('wandb_tags'),
                group=self.config.get('wandb_group'),
                replay_buffer_config=replay_buffer or None,
                run_id=self.config.get('wandb_run_id'),
            )
            # Full launch config the orchestrator received, as a run file —
            # complete provenance beyond the searchable replay_buffer keys above.
            if not self.config.get('wandb_run_id'):
                wandb_utils.upload_run_config(
                    self.config.get('logdir', 'logs/experiments'), self.run_name,
                    rank=self.rank)
            if self.rank == 0:
                url = wandb_utils.get_wandb_url()
                if url:
                    logdir = self.config.get('logdir', 'logs/experiments')
                    try:
                        run_dir = Path(logdir) / self.run_name
                        run_dir.mkdir(parents=True, exist_ok=True)
                        (run_dir / 'wandb_url.txt').write_text(url)
                    except OSError:
                        pass

    def _update_throughput(self, total_env_steps: int, now: float,
                           window_s: float = 30.0,
                           iter_start: float = None) -> tuple[float, float]:
        """Env-steps/sec against wall clock: (windowed, cumulative).

        Async-correct — the rollout's per-iter clock collapses under
        producer-ahead overlap, so throughput must be measured against
        real time. Windowed smooths over ~window_s and slides; cumulative
        is the lifetime average.
        """
        if self._tput_train_start is None:
            # Anchor at iter 0's START (not end) so the first print is a real rate, not 0.
            self._tput_train_start = self._tput_win_start_t = (
                iter_start if iter_start is not None else now)
            self._tput_win_start_steps = 0
        dt = now - self._tput_win_start_t
        self._tput_windowed = (total_env_steps - self._tput_win_start_steps) / max(dt, 1e-6)
        if dt >= window_s:
            self._tput_win_start_t = now
            self._tput_win_start_steps = total_env_steps
        cumulative = total_env_steps / max(now - self._tput_train_start, 1e-6)
        return self._tput_windowed, cumulative

    def _log_metrics(self, metrics: Dict[str, float]):
        """Log metrics to console, W&B, and metrics file."""
        print(f"[Learner] Iteration {self.current_iteration}: {metrics}")
        if self.config.get('wandb_project'):
            wandb_utils.log_to_wandb(metrics, step=self.current_iteration)
        self._write_metrics_file(metrics)

    def _write_metrics_file(self, metrics: Dict[str, float]):
        """Write metrics.json for dashboard consumption."""
        if self.rank != 0:
            return
        logdir = self.config.get('logdir', 'logs/experiments')
        metrics_utils.write_metrics_file(
            logdir, self.run_name, self.current_iteration,
            self.max_iterations, metrics,
            wandb_url=wandb_utils.get_wandb_url(),
        )

    def _upload_checkpoint_to_wandb(self):
        """Upload latest checkpoint to W&B on shutdown."""
        if not self.config.get('wandb_project'):
            return
        logdir = self.config.get('logdir', 'logs/experiments')
        wandb_utils.upload_checkpoint(logdir, self.run_name, rank=self.rank)

    def _post_training_step(self, metrics: Dict[str, float], suffix: str = ""):
        """
        Post-training bookkeeping (OPTIONAL UTILITY).

        Call this after each training step to:
        - Log metrics
        - Update policy version
        - Save checkpoints
        - Increment iteration counter
        """
        # Log metrics
        if suffix:
            metrics = {f"{k}{suffix}": v for k, v in metrics.items()}
        self._log_metrics(metrics)

        if self.policy_manager and self.local_rank == 0:
            self.policy_manager.publish()

        # Save checkpoint periodically
        save_freq = self.config.get('save_freq', 100)
        if self.current_iteration % save_freq == 0 and self.current_iteration > 0:
            self.save_checkpoint()

        self.current_iteration += 1
        self.mark_training_started()

    def mark_training_started(self) -> None:
        """Publish startup progress once, after a successful training update.

        Custom training loops call this after their first update. The ordinary
        post-step helper and both dex-rl loops already do so. No GPU work or
        collective is added; subsequent calls return without file I/O.
        """
        if self._training_start_reported:
            return
        if self._session is not None:
            layout = self.config.get("shard_layout")
            shard = layout["index"] if layout else self.local_rank
            self._session.mark_training_started(
                self._connection_generation, shard=shard, launch_id=self.config.get("learner_launch_id", ""))
        self._training_start_reported = True

    def should_stop(self) -> bool:
        """Agree on stopping at a boundary reached by every learner rank.

        Dex-rl also calls this after batch acquisition or replay-pool readiness:
        the same CPU vote waits for peers before entering training collectives.
        """
        done = (self.max_iterations is not None and self.max_iterations > 0
                and self.current_iteration >= self.max_iterations)
        if self._iteration_stop is not None:
            return self._iteration_stop.requested(local_stop=done)
        return done

    def save_checkpoint(self, path: Optional[str] = None):
        """
        Save checkpoint (OPTIONAL UTILITY).

        Override get_checkpoint_state() to add framework-specific state.
        """
        if path is None:
            logdir = Path(self.config.get('logdir', 'logs'))
            logdir.mkdir(parents=True, exist_ok=True)
            path = logdir / f"checkpoint_{self.current_iteration}.pth"

        checkpoint = {
            'iteration': self.current_iteration,
            'config': self.config,
        }
        # Let subclass add framework-specific state (networks, optimizers, etc.)
        checkpoint.update(self.get_checkpoint_state())

        torch.save(checkpoint, path)
        self._checkpoint_saved(path, False)
        print(f"[Learner] ✓ Checkpoint saved: {path}")

    def _checkpoint_saved(self, path: str | None, selection_changed: bool) -> None:
        """Publish pinned-run provenance only after this launch saves a checkpoint."""
        if (
            (path is not None or selection_changed)
            and self.config.get("wandb_run_id")
            and self.config.get("wandb_project")
            and not self._launch_record_uploaded
        ):
            self._launch_record_uploaded = bool(
                wandb_utils.upload_run_config(
                    self.config.get("logdir", "logs/experiments"), self.run_name, rank=self.rank
                )
            )

    def _resume_spec(self) -> str | None:
        """Resolve own-run recovery to verified files and agree on their immutable identity."""
        self._restored_checkpoint = None
        if _joins_elastic_cohort(self.config):
            # Membership transfers current canonical state from a surviving learner.
            return None
        spec = self.config.get('checkpoint')
        identity = spec
        error = None
        try:
            if self.config.get('resume_own_run'):
                bundle = own_run_checkpoint(
                    self.config['wandb_entity'], self.config['wandb_project'], self.config['wandb_run_id'],
                    seed=self.config.get('seed'))
                if bundle is not None:
                    spec = bundle.path
                    self._restored_checkpoint = f"{bundle.update}:{bundle.digest}"
                    identity = self._restored_checkpoint
                    print(f"[Learner] own-run resume: {identity}")
                elif spec:
                    print(f"[Learner] no own-run checkpoint; using parent fallback: {spec}")
                else:
                    print("[Learner] no uploaded own-run checkpoint; starting fresh")
            if spec and is_remote_checkpoint_spec(spec):
                spec = localize_checkpoint(spec)
                with open(spec, "rb") as checkpoint_file:
                    identity = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
                self._restored_checkpoint = identity
            if spec and self._restored_checkpoint is None and not Path(spec).is_file():
                raise FileNotFoundError(f"checkpoint {spec} not found on this learner rank")
        except Exception as exc:
            # A failed lookup must join the same vote as peers that downloaded a bundle.
            error = exc
        vote = (str(error) if error is not None else None, identity)
        gathered = [vote]
        if self.collective_context is not None:
            gathered = self.collective_context.all_gather_object(vote)
        elif self.distributed and dist.is_initialized():
            gathered = _all_gather_object(vote)
        if len(gathered) > 1:
            if any(failure is not None for failure, _ in gathered):
                raise RuntimeError(f"checkpoint recovery failed on learner ranks: {gathered}") from error
            if len({resolved for _, resolved in gathered}) > 1:
                raise RuntimeError(f"ranks resolved different resume checkpoints {gathered}; relaunch")
        if error is not None:
            raise error
        return spec

    def load_checkpoint(self, path: str):
        """
        Load checkpoint (OPTIONAL UTILITY).

        Override restore_checkpoint_state() to restore framework-specific state.
        """
        checkpoint = torch.load(path, map_location=self.device)
        # Iteration key differs by saver: base saves write "iteration";
        # dex-rl's CheckpointManager writes "update". Read both, else
        # current_iteration silently resets to 0 on resume (breaks
        # max_iterations + the logging step, though optimizer/LR restore fine).
        self.current_iteration = checkpoint.get(
            'iteration', checkpoint.get('update', 0))
        # Let subclass restore framework-specific state (networks, optimizers, etc.)
        self.restore_checkpoint_state(checkpoint)
        print(f"[Learner] ✓ Checkpoint loaded: {path}")

    def on_shutdown(self):
        """
        Cleanup on shutdown (OPTIONAL OVERRIDE).

        Subclasses should override and call super().on_shutdown() to ensure
        base cleanup happens (ready flag, buffer, policy manager, DDP).

        Example:
            def on_shutdown(self):
                # Framework-specific cleanup
                self.close_algorithm_resources()

                # Base cleanup (buffer, policy manager, DDP)
                super().on_shutdown()
        """
        # Catch BaseException (/kill injects KeyboardInterrupt); idempotent
        # via _shutdown_done latch — finally blocks in loop + runner both call.
        # First invocation does the
        # actual cleanup and nulls the handles; subsequent calls early-return.
        if self._shutdown_done:
            return
        # If fencing fails, leave teardown retryable. Freeing storage while
        # discovery still permits new attachments would race those clients.
        retiring = getattr(self, "_retiring", False)
        last_owner = True
        if retiring:
            # Elastic shrink: drain this shard out of the live allocation first.
            # Other shards keep serving; writers detach from this one at their
            # next refresh. If this was the node's last shard, the allocation
            # itself goes away below exactly as on a learner stop, and the
            # node's collectors wait for a new learner on their node.
            try:
                self._update_policy_topology(present=False)
                drained = bool(self.storage.retire_shard(timeout=60.0))
                last_owner = bool(getattr(self.storage, "_last_present", False))
            except BaseException as e:
                raise RuntimeError("Replay shard retirement failed; preserving allocation ownership") from e
            if not drained:
                # No drain receipt: the coordinator must fence the failed resize.
                # Unlinking here would destroy coordination for surviving owners.
                raise RuntimeError("Replay shard retirement timed out; preserving allocation ownership")
            retiring = retiring and not last_owner
        if self._session is not None and self._connection_generation is not None and not retiring:
            self._session.invalidate(self._connection_generation)
        self._shutdown_done = True

        print("[Learner] Shutting down..." if not retiring else "[Learner] Leaving the allocation (shard retired)...")
        if not retiring:
            drained = True

        try:
            self._upload_checkpoint_to_wandb()
        except BaseException as e:
            print(f"[Learner] Warning: Error uploading checkpoint: {e!r}")

        if retiring:
            if drained:
                self._on_storage_drained()
        else:
            try:
                if self._ready_shm_name is not None:
                    ipc.cleanup_ready_flag(self._ready_shm_name)
                    self._ready_shm_name = None
                elif getattr(self, "_owns_allocation", True) is False and last_owner:
                    ipc.cleanup_ready_flag(f"{self.config.get('buffer_name', 'experiences')}_ready")
            except BaseException:
                pass

            # Every local rank owns a CUDA shard. Any owner may stop the shared
            # writers, including a secondary rank exiting before rank 0.
            try:
                if self.storage and self.storage.role == "owner":
                    self.storage.request_shutdown()
            except BaseException:
                pass

            # Writers map every shard but count once in shared metadata. Each
            # exporter must drain that count before freeing its own CUDA storage;
            # a DDP barrier would depend on peers that may already have failed.
            try:
                if self.storage and self.storage.role == "owner":
                    drained = bool(self.storage.wait_for_all_connections_closed(timeout=30.0))
                    if drained:
                        self._on_storage_drained()
            except BaseException as e:
                drained = False
                print(f"[Learner] Warning: Error waiting for buffer connections: {e!r}")

        # Cleanup buffer (close and unlink)
        try:
            if self.storage:
                self.storage.close()
                self.storage.unlink()
                print(f"[Learner] ✓ Buffer closed and unlinked")
        except BaseException as e:
            drained = False
            print(f"[Learner] Warning: Error cleaning up buffer: {e!r}")
        finally:
            self.storage = None

        # Cleanup policy manager (close and unlink)
        try:
            if self.policy_manager and retiring:
                # Rollouts colocated with this shard re-attached at their last
                # refresh; the shared version counter belongs to the allocation.
                self.policy_manager.close(wait_clients=last_owner)
                self.policy_manager.unlink(shared=last_owner, last_owner=last_owner)
                print("[Learner] ✓ Policy export withdrawn")
            elif self.policy_manager:
                drained = bool(self.policy_manager.wait_for_all_connections_closed(timeout=30.0)) and drained
                self.policy_manager.close()
                self.policy_manager.unlink(last_owner=last_owner and not getattr(self, "_owns_allocation", True))
                print(f"[Learner] ✓ Policy manager closed and unlinked")
        except BaseException as e:
            drained = False
            print(f"[Learner] Warning: Error cleaning up policy manager: {e!r}")
        finally:
            self.policy_manager = None

        # The control group is independent of payload CUDA work and training DDP.
        if self._iteration_stop is not None:
            try:
                self._iteration_stop.close()
            except BaseException as e:
                drained = False
                print(f"[Learner] Warning: Error closing stop control: {e!r}")
            finally:
                self._iteration_stop = None

        # Cleanup DDP
        if self.distributed and self.collective_context is None:
            try:
                dist.destroy_process_group()
            except BaseException as e:
                print(f"[Learner] Warning: Error cleaning up DDP: {e!r}")

        if self.rank == 0:
            try:
                from dex_scale.utils.wandb_utils import finish_wandb_sync
                finish_wandb_sync()
            except BaseException as e:
                print(f"[Learner] Warning: Error finishing W&B: {e!r}")

        if self._session is not None:
            try:
                if drained and not retiring and self._connection_generation is not None:
                    self._session.finish(self._connection_generation, rank=self.local_rank)
            except BaseException as e:
                drained = False
                print(f"[Learner] Warning: Could not confirm allocation teardown: {e!r}")
            else:
                try:
                    endpoint = self._session.read()
                    if (drained and not retiring and self.local_rank == 0 and endpoint is not None
                            and endpoint.generation == self._connection_generation and endpoint.state == "stopped"):
                        # A replacement still needs the sealed collector metadata.
                        # A final stop has fenced attachments and drained its clients.
                        EnvInfoSharing.cleanup(self.config.get("env_info_name") or self.config["buffer_name"])
                except BaseException as e:
                    print(f"[Learner] Warning: Environment metadata cleanup failed after teardown: {e!r}")
            finally:
                self._session.release_owner()
        print(f"[Learner] {'✓ Shutdown complete' if drained else 'Forced cleanup; client drain failed'}")

    # ==================== Framework-Specific (Abstract) ====================

    @abstractmethod
    def load_algorithm_config(self) -> Dict[str, Any]:
        """
        Load framework-specific config.

        Returns:
            Algorithm configuration dict

        Example (CleanRL):
            return self.config  # CleanRL uses args directly

        Example (Custom config source):
            with open(self.config['config'], 'r') as f:
                cfg = yaml.safe_load(f)
                cfg['custom_param'] = self.config.get('custom_param')
                return cfg
        """
        pass

    @abstractmethod
    def create_policy(self, env_info: Dict[str, Any]):
        """
        Create the policy and algorithm for training (REQUIRED).

        This is the core extension point where you instantiate your algorithm and policy.
        Store the policy in self (e.g., self.policy or self.algo).

        Args:
            env_info: Environment metadata (obs_shape, action_shape, etc.)

        Returns:
            None (store policy in self)

        Example (Custom PPO):
            self.policy = PolicyNet(env_info)
            self.value_net = ValueNet(env_info)

        Example (Student-Teacher):
            self.student = StudentNet(...)
            self.teacher = TeacherNet(...)
        """
        pass

    def resolved_algorithm_config(self) -> Optional[Dict[str, Any]]:
        """Config blocks the framework filled in while building the policy, overlaid on
        the W&B run config after :meth:`create_policy`; W&B snapshotted ``algorithm_config``
        as loaded. None when nothing was resolved beyond the loaded config."""
        return None


    def _on_buffer_ready(self) -> None:
        """Bind the training interface before publishing readiness to workers."""

    @abstractmethod
    def run(self):
        """
        Main training loop - FULL CONTROL.

        This is the primary extension point. Subclasses have complete freedom
        to implement their training loop however they need.

        Use base class utilities if helpful:
        - _log_metrics() / _post_training_step() for logging
        - should_stop() for termination check
        - SharedSlotBuffer(self.storage, ...) for training reads
        - self.policy_manager.publish() to signal rollouts

        Or ignore them entirely and implement a fully custom loop.

        Example (Custom training loop):
            def run(self):
                reader = SharedSlotBuffer(self.storage, slots=1)
                while not self.should_stop():
                    with reader.acquire_horizons() as exp:
                        loss = self.compute_loss(exp)
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
                    self.policy_manager.publish()
                    self._post_training_step({'loss': loss.item()})
        """
        pass

    # ==================== Optional Overrides ====================

    @abstractmethod
    def get_extra_buffer_tensors(self, env_info: Dict[str, Any]) -> List:
        """
        Define algorithm-specific buffer tensors (REQUIRED).

        Return a list of StorageTensorSpec objects for algorithm-specific data.
        This is the ONLY method learners need to implement for buffer creation.

        Args:
            env_info: Environment metadata from rollout

        Returns:
            List of StorageTensorSpec objects defining extra tensors needed by the algorithm

        Example (PPO):
            return [
                StorageTensorSpec('values', shape=(), dtype='float32'),
                StorageTensorSpec('neglogpacs', shape=(), dtype='float32'),
                StorageTensorSpec('mus', shape=(action_dim,), dtype='float32'),
                StorageTensorSpec('sigmas', shape=(action_dim,), dtype='float32'),
            ]

        Example (SAC):
            return [
                StorageTensorSpec('q_values', shape=(), dtype='float32'),
                StorageTensorSpec('log_probs', shape=(), dtype='float32'),
            ]
        """
        pass

    def create_storage(self, env_info: Dict[str, Any]):
        """
        Allocate the declared shared GPU storage on this learner shard.

        Calls get_extra_buffer_tensors() to get algorithm-specific tensors.
        This method should NOT be overridden - implement get_extra_buffer_tensors() instead.

        NOTE: In DexScale, learners typically ALWAYS use buffers (distributed design).
        """
        buffer_config = self.build_storage_config(env_info)

        # Create buffer and configure with obs metadata (generic)
        buffer = SharedGPUStorage(buffer_config)
        if env_info.get('obs_shape_metadata'):
            buffer.configure_obs_metadata(env_info['obs_shape_metadata'])

        # One-line size summary so users know how much GPU memory the
        # shared buffer is consuming (matters for vision tasks where
        # img_left/img_right tensors at horizon×num_envs add up fast).
        try:
            from dex_scale.utils.memory import fmt_mb, tensors_bytes
            tm = buffer.tensor_store
            core_b = tensors_bytes(tm.core_tensors.values())
            extra_b = tensors_bytes(tm.extra_tensors.values())
            total = core_b + extra_b
            print(f"[Learner] Buffer memory: {fmt_mb(total)} "
                  f"(core={fmt_mb(core_b)}, "
                  f"extra={fmt_mb(extra_b)}, "
                  f"{len(tm.core_tensors)}+{len(tm.extra_tensors)} tensors)")
        except Exception as e:
            print(f"[Learner] (buffer-size print failed: {e})")

        return buffer

    def build_storage_config(self, env_info: Dict[str, Any]) -> SharedStorageConfig:
        """The declaration this shard's storage is (or would be) built from."""
        # Get algorithm-specific tensors from subclass
        extra_tensors = self.get_extra_buffer_tensors(env_info)

        # Add extra tensors for dict observation keys (non-primary keys)
        # Primary key is stored in core observations tensor
        obs_shape_metadata = env_info.get('obs_shape_metadata', {})
        if obs_shape_metadata.get('is_dict'):
            primary_key = obs_shape_metadata.get('first_key')
            print(f"[Learner] Dict observations detected - adding extra tensors for non-primary keys:")
            for key, info in obs_shape_metadata['keys'].items():
                if key == primary_key:
                    print(f"[Learner]   {key}: PRIMARY (stored in core observations tensor)")
                    continue
                # Add obs_<key> (per-timestep) and last_obs_<key> (batch-level) tensors
                obs_shape = tuple(info['shape'])
                obs_dtype = info.get('dtype', 'float32')
                print(f"[Learner]   {key}: shape={obs_shape}, dtype={obs_dtype}")
                extra_tensors.append(
                    StorageTensorSpec(f'obs_{key}', shape=obs_shape, dtype=obs_dtype, per_timestep=True)
                )
                extra_tensors.append(
                    StorageTensorSpec(f'last_obs_{key}', shape=obs_shape, dtype=obs_dtype, per_timestep=False)
                )

        # Add info tensors for episode statistics logging (generic for all algorithms)
        info_tensor_specs = env_info.get('info_tensor_specs', {})
        if info_tensor_specs:
            print(f"[Learner] Adding {len(info_tensor_specs)} info tensors to buffer:")
            for key, spec in info_tensor_specs.items():
                is_scalar = spec.get('is_scalar_aggregate', False)
                info_type = "scalar aggregate [T]" if is_scalar else "per-environment [T,N]"
                print(f"[Learner]   {key}: {spec['shape']} ({spec['dtype']}) [{info_type}]")
                extra_tensors.append(
                    StorageTensorSpec(
                        f'info_{key}',
                        shape=spec['shape'],
                        dtype=spec['dtype'],
                        per_timestep=True,
                        is_scalar_aggregate=is_scalar
                    )
                )

        # Create buffer config (generic)
        horizon_length_for_buffer = self.config.get('horizon_length', 16)
        # Use buffer_device for buffer (policy_device is for model); fallback to self.device if not set (V1 parity)
        buffer_device = self.config.get('buffer_device', self.device)
        print(f"[Learner] buffer_device={buffer_device}  policy_device={self.device}")
        print(f"[Learner] Creating buffer with timesteps={horizon_length_for_buffer}")
        replay_config = self._buffer_replay_config()
        buffer_config = SharedStorageConfig(
            logical_block_slots=(
                self.config['envs_per_rollout']
                if replay_config is not None and replay_config.get("window_mode") == "logical"
                else None
            ),
            trailing_steps=self.get_trailing_buffer_steps(env_info),
            buffer_name=self.config.get('buffer_name'),
            device=buffer_device,
            timesteps=horizon_length_for_buffer,
            max_num_slots=self._resolve_buffer_capacity() * (
                int(self.config['shard_layout']['shards']) if self.config.get('shard_layout') else 1),
            input_shape=env_info['obs_shape'],
            output_shape=env_info['action_shape'],
            extra_tensors=extra_tensors,
            stale_timeout=60.0 if self.config.get('stale_timeout') is None else self.config['stale_timeout'],
            metadata_lock_timeout_s=(30.0 if self.config.get('metadata_lock_timeout_s') is None
                                     else self.config['metadata_lock_timeout_s']),
            replay_buffer=replay_config,
            p2p_queue_size=self._p2p_queue_size(),
            p2p_backpressure_timeout=self._p2p_backpressure_timeout(),
            **self._shard_placement(),
        )
        return buffer_config

    def _shard_placement(self) -> dict:
        """Fixed cohort: shard = local rank over a `local_world_size` grid. Elastic: the
        orchestrator's `shard_layout` places this owner in its node allocation's
        `_MAX_SHARDS` grid; `capacity_slots` is then the per-shard size."""
        layout = self.config.get('shard_layout')
        if layout is None:
            return {"shard_index": self.local_rank, "num_shards": self.local_world_size}
        return {"shard_index": int(layout['index']), "num_shards": int(layout['shards']),
                "creates_allocation": bool(layout['create'])}

    def get_networks_for_sharing(self) -> Optional[Dict[str, torch.nn.Module]]:
        """
        Get networks for IPC sharing with rollout workers (OPTIONAL).

        **Policy ownership contract.** Each side (learner, rollout)
        independently constructs whatever networks it needs for its job.
        Only the names returned here become *shared* via the CUDA-IPC
        ``SharedPolicy``:

            Learner             Rollout
            ─────────────────   ─────────────────
            ┌─ student   ──┐    ┌─ student        │ ← learner publishes, rollout attaches
            │  priv_critic ├──> │  priv_critic    │
            └──────────────┘    │  teacher  (own) │ ← rollout-local; never crosses IPC
                                │  obs_transform  │
                                └─────────────────┘

        Implications:

        - The learner can omit inference-only nets it never updates
          (e.g. DAgger's frozen teacher). See
          ``assemble_dagger_algorithm(build_teacher=False)`` for the
          dex_rl side of this.
        - The rollout can hold local-only nets (teacher, env-side image
          augmentation modules, etc.) without exposing them to IPC. They
          simply don't appear in the rollout's :meth:`get_networks_for_sharing`.
        - Names returned here must match the rollout's expectations on
          the receiving end. The rollout's :meth:`get_networks_for_sharing`
          declares which of its locally-constructed nets get *attached*
          to the learner's shared tensors.

        Returns:
            Dict of {network_name: network} to share, or None to skip policy manager creation.
            Arbitrary keys are supported — ``SharedPolicy`` publishes each named
            network via its own IPC slot. ``'model'`` is required (main policy);
            ``'central_value_net'`` is the conventional key for a critic;
            additional keys (world model, vision encoder, LoRA adapter, ...) are
            free-form and just need to match the rollout's
            :meth:`Rollout.get_networks_for_sharing` declaration.

        Example (Custom actor-critic):
            return {'model': self.policy}  # Only share actor

        Example (No sharing - offline RL):
            return None
        """
        # Default: no policy sharing
        return None

    def get_checkpoint_state(self) -> Dict[str, Any]:
        """Override to add framework-specific checkpoint state (OPTIONAL)."""
        return {}

    def restore_checkpoint_state(self, checkpoint: Dict[str, Any]):
        """Override to restore framework-specific checkpoint state (OPTIONAL)."""
        pass

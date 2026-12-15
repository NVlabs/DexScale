"""
Base rollout with all dex_scale infrastructure built-in.

Handles environment creation, buffer connection, policy syncing, etc.
Subclasses only implement framework-specific rollout logic.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, FrozenSet
from uuid import uuid4

import gymnasium as gym
import torch
import yaml

# DexScale imports
from dex_scale.lifecycle.learner_session import ExperimentStopped, LearnerSession
from dex_scale.policy_sharing import SharedPolicy
from dex_scale.replay_buffers import SharedGPUStorage
from dex_scale.replay_buffers.shared_metadata import StorageShutdown
from dex_scale.utils import config_overrides
from dex_scale.utils.env_info_sharing import EnvInfoSharing
from dex_scale.utils.env_reuse import SimBuild
from dex_scale.utils.nvtx import nvtx_range
from dex_scale.utils.startup_budgets import STARTUP_TIMEOUT_S

if TYPE_CHECKING:
    from isaacsim import SimulationApp



def _learner_session_is_live(rollout) -> bool:
    """The attached allocation is still published ready under this rollout's generation."""
    session = getattr(rollout, "_session", None)
    if session is None:
        return False
    endpoint = session.read()
    return (endpoint is not None and endpoint.state == "ready"
            and endpoint.generation == getattr(rollout, "_connection_generation", None))


def _info_value(infos: dict[str, Any], key: str) -> int | float | torch.Tensor | None:
    """Prefer an exact flat key, then the first matching slash split from left to right."""
    if key in infos:
        return infos[key]
    # Flattening joins two literal keys; either one may itself contain slashes.
    separator = key.find("/")
    while separator != -1:
        parent = infos.get(key[:separator])
        child = key[separator + 1:]
        if isinstance(parent, dict) and child in parent:
            return parent[child]
        separator = key.find("/", separator + 1)
    return None


class Rollout(ABC):
    """
    Base rollout with all dex_scale infrastructure.

    Handles:
    - Environment creation
    - Shared buffer connection
    - Policy syncing (IPC)
    - Experience collection loop
    - Environment info sharing (rank 0)

    Subclasses implement framework-specific rollout logic:
    - create_environment(): Create environment (Isaac Lab, Gymnasium, etc.)
    - create_policy_wrapper(): Wrap policy for inference
    - fill_buffer(): Fill buffer with one horizon of experiences
    - get_env_info(): Extract environment info for learner

    The base class handles slot management, policy syncing, and completion signaling.
    Subclasses only implement the horizon loop in fill_buffer().

    Usage:
        @register_rollout("my_ppo")
        class MyPPORollout(Rollout):
            def create_environment(self):
                return gym.make(self.task, num_envs=self.config['envs_per_rollout'])

            def create_policy_wrapper(self):
                return MyPolicy(self.policy_manager.actor_model)

            def fill_buffer(self, slot_start, slot_count):
                # Run horizon loop and write to buffer
                for step in range(horizon_length):
                    actions = self.policy.get_action(obs)
                    obs, rewards, dones, _ = self.env.step(actions)
                    self.storage.add_timestep(slot_start, slot_count, step, obs, actions, rewards, dones)
                self.storage.set_last_obs(slot_start, slot_count, obs)
                self.storage.set_last_dones(slot_start, slot_count, dones)

            def get_env_info(self):
                return {'obs_shape': self.env.observation_space.shape, ...}
    """

    # See :attr:`Learner.variant_keys` — same contract on the
    # rollout side. Each implementation declares its dispatch keys on both
    # the learner and rollout class so they agree.
    variant_keys: ClassVar[FrozenSet[str]] = frozenset()


    def __init__(self, config: Dict[str, Any]):
        self._lift_variant_keys(config)
        self.config = config
        self.task = config['task']
        # Always store device as string for consistency
        self.device = config.get('device', 'cuda:0')
        self.worker_id = config.get('worker_id', 0)
        # A persistent worker can run different tasks in successive rollout instances.
        self._env_info_writer = f"{self.worker_id}/{uuid4().hex}"

        # Infrastructure
        self.env = None
        # The Kit app when this rollout runs inside a dex_worker (run_rollout
        # sets it from the executor); the sim teardowns pump it so Kit's
        # deferred stop/clear callbacks run. None in a standalone process.
        self.simulation_app: SimulationApp | None = None
        # Persistent workers own the context beyond this rollout's environment.
        self.preserve_simulation = False
        self.p2p_context: BaseContext | None = None
        self.storage: SharedGPUStorage | None = None
        self.policy_manager = None
        self.policy = None

        # Slot management
        self.slot_start = None  # Initialized on first collect_rollout call
        self.slot_count = None
        self._initial_policy_version: int | None = None

        # Scalar aggregate tracking (for info tensors that accumulate across workers)
        self.local_scalar_aggregates = {}  # {key: tensor[T]} for local accumulation
        self.info_tensor_specs = {}  # Prepared before publication, then replaced by the adopted schema.
        self._discovered_info_specs = {}

        # Cache for env info (to avoid duplicate get_env_info calls)
        self._env_info_cache = None

        # Heartbeat tracking for orchestrator health checks (V1 pattern line 102-112)
        self.heartbeat_file = Path(f"/tmp/rollout_{self.worker_id}_heartbeat")

        # Shutdown tracking
        self._shutdown_complete = False  # Idempotent cleanup flag
        buffer_name = config.get('buffer_name')
        self._session = LearnerSession(buffer_name) if buffer_name else None
        self._connection_generation: str | None = None
        self._storage_schema: dict | None = None
        self._learner_config_digest: str | None = None

        # Lifecycle hooks — see dex_scale.lifecycle. One Hook instance
        # per spec, alive for the lifetime of the rollout process.
        from dex_scale.lifecycle.hook import instantiate_hooks
        self._hooks = instantiate_hooks(config.get('hooks') or [])

    @classmethod
    def _compute_variant_keys(cls) -> FrozenSet[str]:
        """Return the active set of dispatch keys for this rollout.

        See :meth:`Learner._compute_variant_keys` — same hook.
        """
        return cls.variant_keys

    @classmethod
    def _lift_variant_keys(cls, config: Dict[str, Any]) -> None:
        """Pull dispatch tokens out of ``config['config_overrides']``
        onto ``config`` directly.

        Same contract as :meth:`Learner._lift_variant_keys`.
        Mutates ``config`` in place; idempotent.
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
        """
        Initialize rollout infrastructure.

        Subclasses can override to customize setup (e.g., add framework-specific initialization).

        Default order:
        1. Apply config overrides
        2. Create environment
        3. Share env info
        4. Create policy
        5-8. Connect to infrastructure (policy manager, buffer, etc.)
        """
        # 1. Apply config overrides
        self._apply_config_overrides()

        # 2. Create environment
        self.env = self._create_environment()

        # 3. Share the schema and this collector's identified metadata for learner reconciliation.
        self._share_env_info()

        # 4. Create policy wrapper (framework-specific)
        # Must be created before connecting to policy manager
        self.policy = self.create_policy_wrapper()

        # The learner publishes ``ready`` only after the fleet barrier: this
        # wait must outlast it, the same way the metadata wait below does.
        self.connect_learner(timeout=self._startup_wait_timeout())

        # 8. Write initial heartbeat for orchestrator health monitoring (V1 pattern line 105)
        self._write_heartbeat(time.time())

        # 9. Fire rollout.setup_complete lifecycle hooks. By now the
        # env / policy / buffer / policy_manager are all live, so
        # hooks can introspect anything attached to the rollout.
        self._dispatch_hooks_setup_complete()

    def _dispatch_hooks_setup_complete(self) -> None:
        """Fire :attr:`Phase.ROLLOUT_SETUP_COMPLETE` on registered hooks.

        The shared :func:`dex_scale.utils.paths.run_dir` helper picks
        the same path the learner uses, so rollout-side artifact
        writes land where the learner-side
        :class:`UploadArtifactsDir` will pick them up.
        """
        from dex_scale.lifecycle.hook import Phase, dispatch
        from dex_scale.utils.paths import run_dir
        dispatch(self._hooks, Phase.ROLLOUT_SETUP_COMPLETE,
                 source=self, run_dir=run_dir(self.config))

    def run(self):
        """Main rollout loop - can be overridden for custom workflows."""
        # SIGUSR1 traceback dump + auto-dump on SlotManager timeout.
        from dex_scale.utils.hang_debug import install as install_hang_debug
        install_hang_debug()

        self._run_continuous()

    def _write_heartbeat(self, timestamp: float):
        """Write heartbeat timestamp to file for orchestrator health checks (V1 pattern line 107-112)."""
        try:
            self.heartbeat_file.write_text(str(timestamp))
        except Exception:
            pass  # Don't fail on heartbeat errors

    def _run_continuous(self):
        """
        Continuous collection loop.

        Orchestrates the collection loop: policy sync, slot management, and buffer writes.
        Delegates the actual horizon loop to subclass's fill_buffer().

        Note: on_shutdown() is called by the script's finally block, not here.
        """

        last_heartbeat = time.time()
        horizon_count = 0

        print(f"[Rollout {self.worker_id}] Entering continuous collection loop...")

        try:
            while not self.should_stop():
                # Debug: Log first iteration
                if horizon_count == 0:
                    print(f"[Rollout {self.worker_id}] Starting first horizon collection...")

                # Collect and write to buffer (handles all slot management)
                try:
                    self.collect_rollout()
                except StorageShutdown:
                    self.disconnect_learner()
                    self.connect_learner()
                    continue
                horizon_count += 1

                # Debug: Log after first collection
                if horizon_count == 1:
                    print(f"[Rollout {self.worker_id}] ✓ First horizon complete, continuing...")

                # Periodic progress logging every 50 horizons (V1 pattern)
                if horizon_count % 50 == 0:
                    policy_v = self.policy_manager.current_version if self.policy_manager else "?"
                    print(f"[Rollout {self.worker_id}] horizons={horizon_count}, policy_version={policy_v}")

                # Heartbeat every 30 seconds to detect stalls (V1 pattern line 944-950)
                current_time = time.time()
                if current_time - last_heartbeat > 30.0:
                    print(f"[Rollout {self.worker_id}] Heartbeat: {horizon_count} horizons collected")
                    last_heartbeat = current_time
                    self._write_heartbeat(current_time)

        except ExperimentStopped:
            print(f"[Rollout {self.worker_id}] Experiment stopped")

    # ==================== Buffer Control ====================
    #
    # Subclasses should use SharedGPUStorage API directly in collect_rollout():
    #
    #   1. claim_slots(worker_id, num_slots) -> (start, count)
    #   2. Loop: add_timestep(slot_start, slot_count, step_idx, obs, actions, rewards, dones)
    #   3. set_last_obs(slot_start, slot_count, last_obs)
    #   4. set_last_dones(slot_start, slot_count, last_dones)
    #   5. [Optional] set_batch_tensor(name, slot_start, slot_count, tensor) for RNN states
    #   6. mark_complete(slot_start, slot_count) - signal data is ready
    #   7. claim_slots() again for next rollout
    #
    # See ppo_rollout_agent.py (v1) for reference implementation.
    #


    def sync_policy_if_updated(self) -> bool:
        """
        Sync policy from learner if new version available.

        Returns:
            True if policy was updated, False otherwise
        """
        old_version = self.policy_manager.current_version
        updated = self.policy_manager.update_policy_if_needed()
        if updated:
            new_version = self.policy_manager.current_version
            strategy = getattr(self.policy_manager, "sync_strategy", "copy")
            tag = "alias: no-op" if strategy == "alias" else "copy"
            print(
                f"[Rollout {self.worker_id}] Policy updated: "
                f"v{old_version} → v{new_version} [{tag}]"
            )
        return updated

    def force_policy_sync(self):
        """Force policy sync (even if version unchanged)."""
        self.policy_manager.load_policy(force=True)

    def get_policy_version(self) -> int:
        """Get current local policy version."""
        return self.policy_manager.current_version

    def get_latest_policy_version(self) -> int:
        """Get latest policy version from learner."""
        return self.policy_manager.latest_version

    # ==================== Infrastructure (Implemented) ====================

    def _apply_config_overrides(self):
        """
        Apply config overrides - base implementation is a no-op.

        For rollouts, overrides are framework-specific:
        - Env overrides (env.*) apply to environment config
        - Algorithm overrides (legacy agent.* prefix) apply to RL algorithm config

        Subclasses should use helper methods:
        - apply_env_overrides_to_dataclass(env_cfg) during env creation
        - apply_agent_overrides_to_dict(agent_cfg) after loading algorithm config
        """
        pass

    def apply_env_overrides_to_dataclass(self, env_cfg):
        """
        Apply environment overrides to Isaac Lab env config (dataclass).

        Helper for subclasses to apply env.* overrides.

        Args:
            env_cfg: Environment config dataclass

        Returns:
            Modified env_cfg
        """
        overrides = self.config.get('config_overrides', [])
        if not overrides:
            return env_cfg

        # Extract env.* overrides
        env_overrides = [o for o in overrides if o.startswith('env.')]
        if not env_overrides:
            return env_cfg

        print(f"\n[Rollout {self.worker_id}] Applying environment configuration overrides:")
        config_overrides.apply_overrides_to_dataclass(
            env_cfg, env_overrides, prefix_to_strip='env.', context=f'Rollout {self.worker_id}'
        )
        print()

        return env_cfg

    def apply_agent_overrides_to_dict(self, agent_cfg):
        """
        Apply overrides to RL algorithm config (dict).

        Helper for subclasses to apply agent.* overrides.

        Args:
            agent_cfg: Algorithm config dict

        Returns:
            Modified agent_cfg
        """
        overrides = self.config.get('config_overrides', [])
        if not overrides:
            return agent_cfg

        # Extract agent.* overrides
        agent_overrides = [o for o in overrides if o.startswith('agent.')]
        if not agent_overrides:
            return agent_cfg

        print(f"\n[Rollout {self.worker_id}] Applying algorithm configuration overrides:")
        agent_cfg = config_overrides.clean_and_apply_overrides(
            agent_cfg, agent_overrides, prefix_to_strip='agent.', context=f'Rollout {self.worker_id}'
        )

        return agent_cfg

    def _resolve_preset(self, key: str) -> str | None:
        """Return the experiment's selection; omission keeps the task default."""
        preset = self.config.get(key)
        print(f"[Rollout {self.worker_id}] {key} preset: {preset or 'task default'}")
        return preset

    def _create_environment(self):
        """Create the env, reusing the hot SimulationContext when possible.

        A persistent worker keeps the SimulationContext + USD stage + timeline
        alive between managed scripts (see :meth:`on_shutdown`). When this
        script requests ``reuse_sim`` AND its config matches the hot sim's, we
        adopt the prepared context and stage, rebuilding environment objects;
        otherwise we tear any stale context down and build fresh.
        ``run_rollout`` sets ``reuse_sim`` from the worker's request; a missing
        key (standalone runs) means no reuse.
        """
        from dex_scale.utils import sim_lifecycle
        from dex_scale.utils.env_reuse import describe_reuse

        new_build = self._reuse_build()
        return sim_lifecycle.create_or_adopt_env(
            reuse_sim=self.config.get("reuse_sim", False),
            reuse_build=new_build,
            build_env=self.create_environment,
            describe=f"[Rollout {self.worker_id}] {describe_reuse(new_build)}",
            log=lambda m: print(f"[Rollout {self.worker_id}] {m}"),
            app=self.simulation_app,
            on_decision=self.config.get("simulation_decision_callback"),
        )

    def _reuse_build(self) -> SimBuild:
        """A comparable fingerprint of the inputs that determine this env.

        Used only for the reuse guard (:func:`env_reuse.assert_env_reusable`,
        which allowlists ``seed``). It captures every env-determining input the
        rollout has *before* the env is built: the task, the config-file path
        (so a different config refuses), every runtime override, num_envs and the
        device. Two scripts that resolve to the same env produce identical
        fingerprints; any of those inputs differing refuses reuse and rebuilds.

        This base version cannot detect config-content changes at the same
        path. Subclasses that resolve a config should expose their resolved
        environment construction inputs, as ``DexRLRollout`` does. Learner-only
        settings need not invalidate a retained simulation.
        """
        env_fp = {
            "config_path": self.config.get("config"),
            "num_envs": self.config["envs_per_rollout"],
            "overrides": sorted(str(o) for o in (self.config.get("config_overrides") or [])),
            "seed": self.config.get("seed"),
        }
        sim_fp = {"device": str(self.device)}
        return SimBuild(task_id=self.task, env_cfg=env_fp, sim_cfg=sim_fp)

    def _share_env_info(self):
        """Write environment info for learner."""
        self.prepare_env_info()
        # Extract env info - this is framework-specific
        self._env_info_cache = self.get_env_info()
        self._discovered_info_specs = dict(self._env_info_cache.get("info_tensor_specs") or {})
        published = self.config.get("published_info_specs")
        if published is not None:
            # Remote admission carries the learner's fixed declarations before any
            # collector can win the node-local first-publisher race.
            self._env_info_cache['info_tensor_specs'] = published
            self.info_tensor_specs = published

        buffer_name = self.config.get('buffer_name')
        env_info_name = self.config.get('env_info_name')
        if env_info_name is None:
            env_info_name = buffer_name
        config_path = self.config.get('config')

        metadata_seal = None
        if self.config.get('metadata_seal') is not None:
            from dex_scale.utils.surgery_metadata import MetadataSeal
            metadata_seal = MetadataSeal(**self.config['metadata_seal'])

        from dex_scale.utils.build_info import loaded_builds
        from dex_scale.utils.env_info_sharing import MetadataConnection

        metadata_connection = None
        if self.config.get('elastic', False):
            if self.config.get('metadata_connection') is None:
                raise ValueError("Elastic collector publication requires the job's metadata Store connection")
            metadata_connection = MetadataConnection(**self.config['metadata_connection'])
        adopted: dict = {}
        EnvInfoSharing.save_env_info(
            buffer_name=env_info_name,
            obs_shape=self._env_info_cache['obs_shape'],
            action_shape=self._env_info_cache['action_shape'],
            config_path=config_path,
            obs_shape_metadata=self._env_info_cache.get('obs_shape_metadata', {}),
            state_shape=self._env_info_cache.get('state_shape'),
            rnn_info=self._env_info_cache.get('rnn_info'),
            info_tensor_specs=self._env_info_cache.get('info_tensor_specs'),
            obs_groups=self._env_info_cache.get('obs_groups'),
            obs_space_shapes=self._env_info_cache.get('obs_space_shapes'),
            extras=self._env_info_cache.get('extras'),
            builds=loaded_builds(),
            adopted=adopted,
            strict_info_specs=published is not None,
            writer=self._env_info_writer,
            task=self.task,
            metadata_seal=metadata_seal,
            metadata_connection=metadata_connection,
        )
        if adopted:
            # The learner allocated the published metric columns; write exactly those.
            self._env_info_cache['info_tensor_specs'] = adopted
            self.info_tensor_specs = adopted

    def _attach_storage(self, buffer_name: str | None = None):
        """Connect to shared replay buffer."""
        buffer_name = self.config.get('buffer_name') if buffer_name is None else buffer_name
        worker_id = self.config.get('worker_id', 0)

        # Load buffer config (waits for buffer to be ready)
        buffer_config = SharedGPUStorage.load_config(
            buffer_name,
            wait=True,
            timeout_seconds=300,
            worker_id=worker_id
        )
        buffer_config.use_separate_process = True
        # Override device so writers pick colocated shards (vs all racing for shard 0).
        buffer_config.device = self.device
        return SharedGPUStorage(buffer_config, role="writer", verbose=False, p2p_context=self.p2p_context)

    def connect_learner(self, *, timeout: float | None = None) -> None:
        """Attach a new allocation while keeping the environment and policy loaded.

        Readiness is fenced against owner shutdown until both clients register.
        During a replacement gap only discovery and heartbeats are polled.
        """
        if self._session is None:
            raise ValueError("buffer_name is required to connect a rollout to its learner")
        started = last_heartbeat = time.monotonic()
        while True:
            with self._session.attach(after=self._connection_generation) as endpoint:
                if endpoint is not None:
                    if (self._learner_config_digest is not None
                            and endpoint.config_digest != self._learner_config_digest):
                        raise ValueError("learner configuration changed; start new rollout scripts for a new experiment")
                    try:
                        self.storage = self._attach_storage()
                        self.storage.before_detach = self._before_shards_detach
                        self.check_connection()
                        self._check_storage_schema(self.storage)
                        self.storage.configure_obs_metadata(self._env_info_cache.get('obs_shape_metadata'))
                        self.policy_manager = self._connect_to_policy()
                        self.policy_manager.load_policy(force=True)
                        self._initial_policy_version = self.policy_manager.current_version
                        self.on_learner_connected()
                        self._connection_generation = endpoint.generation
                        self._learner_config_digest = endpoint.config_digest
                        return
                    except BaseException:
                        self.disconnect_learner()
                        raise
            now = time.monotonic()
            if timeout is not None and now - started >= timeout:
                raise TimeoutError("timed out waiting for a ready learner allocation")
            if now - last_heartbeat >= 10.0:
                self._write_heartbeat(time.time())
                last_heartbeat = now
            time.sleep(0.1)

    def _check_storage_schema(self, storage: SharedGPUStorage) -> None:
        config = storage.config
        schema = {"timesteps": config.timesteps, "input_shape": config.input_shape,
                  "output_shape": config.output_shape, "trailing_steps": config.trailing_steps,
                  "extra_tensors": [asdict(spec) for spec in config.extra_tensors
                                    if not (spec.is_scalar_aggregate and spec.name.startswith("info_"))]}
        if self._storage_schema is not None and schema != self._storage_schema:
            raise ValueError("replacement buffer schema differs from the loaded rollout")
        self._storage_schema = schema

    def release_rollout_claims(self) -> None:
        """Release this rollout's unfinished writes before closing its client."""
        if self.storage is not None and self.slot_start is not None:
            self.storage.abandon_slots(self.slot_start, self.slot_count)
        self.slot_start = self.slot_count = None
        # Unpublished horizon diagnostics must not leak into the next claim.
        for values in self.local_scalar_aggregates.values():
            values.zero_()

    def disconnect_learner(self) -> None:
        """Release policy and buffer IPC mappings, preserving local rollout state."""
        try:
            self.release_rollout_claims()
        finally:
            # An interrupted abandon must still release IPC. A failed GPU
            # fence, however, must leave the writer registered for retry.
            if self.policy_manager is not None:
                self.policy_manager.close()
                self.policy_manager = None
            if self.storage is not None:
                self.storage.close()
                self.storage = None
        if hasattr(self, "_scalar_presence_cpu"):
            self._scalar_presence_cpu.zero_()

    def _before_shards_detach(self, left: list[int]) -> None:
        """A leaving learner takes its policy export with it: move to another rank first."""
        if self.policy_manager is None or self.policy_manager.attached_rank not in left:
            return
        self.policy_manager.close()
        self.policy_manager = self._connect_to_policy()
        self.policy_manager.load_policy(force=True)

    def on_learner_connected(self) -> None:
        """Reset rollout state tied to the previous allocation, if any."""

    def report_collection_exit(self) -> None:
        """Acknowledge intentional retirement only after all script cleanup succeeds."""
        if not self._shutdown_complete:
            raise RuntimeError("Rollout cleanup must finish before reporting its exit")

    def check_connection(self) -> None:
        """Cancel a claim or horizon when the learner asks clients to detach."""
        if self.storage.is_shutdown_requested():
            raise StorageShutdown("Shutdown requested by learner storage")

    def _startup_wait_timeout(self) -> float:
        """Budget for both startup waits on the learner: the ``ready`` session
        in :meth:`connect_learner` and the policy metadata in
        :meth:`_connect_to_policy`.

        Never shorter than ``startup_timeout``: the orchestrator hands the
        rollout its ``effective_startup_timeout`` (the fleet-barrier budget
        when the barrier is on), and the learner reaches ``ready`` only after
        every node's rollouts are up. ``metadata_timeout`` (default
        STARTUP_TIMEOUT_S) is the floor for runs without a barrier.
        """
        return max(float(self.config.get('metadata_timeout', STARTUP_TIMEOUT_S)),
                   float(self.config.get('startup_timeout') or 0.0))

    def _connect_to_policy(self, buffer_name: str | None = None):
        """Connect to GPU policy manager.

        Passes the rollout's full networks dict to ``SharedPolicy``, which
        attaches to whatever subset of the learner's published networks the rollout
        requested.  Networks published by the learner but not in the rollout's dict
        are skipped; networks in the rollout's dict but not published by the learner
        raise immediately.
        """
        # Connect to learner's policy (is_owner=False means we're a rollout worker)
        # self.policy must be created before calling this method
        buffer_name = self.config.get('buffer_name') if buffer_name is None else buffer_name
        metadata_timeout = self._startup_wait_timeout()

        extra_networks = self.get_networks_for_sharing()
        networks = {'model': self.policy, **extra_networks}

        # "auto" → None keeps SharedPolicy's auto-detect; "alias"/"copy" force it.
        _s = self.config.get('rollout_policy_sync_strategy', 'auto')
        force_sync_strategy = None if _s == 'auto' else _s

        return SharedPolicy(
            policy_name=f"{buffer_name}_policy",
            networks=networks,
            device=self.device,  # Already a string
            is_owner=False,
            metadata_timeout=metadata_timeout,
            force_sync_strategy=force_sync_strategy,
            inference_policy=self.config.get('learner_inference_policy', 'shared'),
        )

    def should_stop(self) -> bool:
        """A retiring learner disconnects this script; final shutdown ends it."""
        return self._shutdown_complete

    def _extract_info_tensors(self, infos: dict) -> dict:
        """
        Extract scalar/tensor info values that can be stored in GPU buffer (generic helper).

        Handles:
        - Scalars (int, float) → stored as single value, broadcasted to all envs
        - Zero-dimensional tensors → stored as single value, broadcasted to all envs
        - One-dimensional tensors matching num_actors → stored as per-env values

        Args:
            infos: Raw infos dict from env.step()

        Returns:
            Dict of {key: tensor} for GPU buffer storage
        """
        info_tensors = {}
        for key, value in infos.items():
            # Skip nested dicts (e.g., 'episode', 'episode_cumulative')
            if isinstance(value, dict):
                # Flatten nested dicts
                for nested_key, nested_value in value.items():
                    full_key = f"{key}/{nested_key}"
                    if isinstance(nested_value, (int, float)):
                        dtype = torch.int64 if isinstance(nested_value, int) else torch.float32
                        info_tensors[full_key] = torch.tensor([nested_value], device=self.device, dtype=dtype)
                    elif isinstance(nested_value, torch.Tensor):
                        if nested_value.dim() == 0:
                            # Scalar tensor: unsqueeze to (1,) for broadcasting
                            info_tensors[full_key] = nested_value.unsqueeze(0)
                        elif nested_value.dim() == 1:
                            # Per-env tensor: keep as-is (will be indexed by slot_indices during write)
                            info_tensors[full_key] = nested_value
            elif isinstance(value, (int, float)):
                # Python scalar: convert to (1,) tensor for broadcasting
                dtype = torch.int64 if isinstance(value, int) else torch.float32
                info_tensors[key] = torch.tensor([value], device=self.device, dtype=dtype)
            elif isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    # Scalar tensor: unsqueeze to (1,) for broadcasting
                    info_tensors[key] = value.unsqueeze(0)
                elif value.dim() == 1:
                    # Per-env tensor: keep as-is (will be indexed by slot_indices during write)
                    info_tensors[key] = value

        return info_tensors

    def _discover_info_tensor_specs(self, env, action_space) -> dict:
        """
        Discover info tensor specs by taking a dummy environment step (generic helper).

        Args:
            env: Environment instance
            action_space: Action space from environment

        Returns:
            Dict of info tensor specs: {key: {'shape': (), 'dtype': str, 'is_scalar_aggregate': bool}}
        """
        info_tensor_specs = {}
        num_envs = self.config['envs_per_rollout']

        try:
            # Reset environment first (required by gymnasium)
            env.reset()
            dummy_actions = torch.zeros(num_envs, *action_space.shape, device=self.device)
            step_result = env.step(dummy_actions)
            infos = step_result[-1]  # works for both gym (4 values) and gymnasium (5 values)

            # Extract and analyze info structure
            info_tensors = self._extract_info_tensors(infos)

            for key, tensor in info_tensors.items():
                # Preserve actual dtype from environment
                dtype_str = str(tensor.dtype).replace('torch.', '')

                # Determine type based on tensor dimensions
                value = _info_value(infos, key)
                # A one-environment vector is maskable; a scalar's original
                # rank distinguishes it after extraction made both shape (1,).
                scalar = isinstance(value, (int, float)) or value.ndim == 0
                if scalar or (tensor.shape[0] == 1 and num_envs != 1):
                    # Per-timestep scalar aggregate: Buffer shape [T], each worker adds to it
                    buffer_shape = ()
                    is_scalar_aggregate = True
                elif tensor.shape[0] == num_envs:
                    # Per-environment: Buffer shape [T, N], different value per env
                    buffer_shape = ()
                    is_scalar_aggregate = False
                else:
                    # Unexpected shape, skip
                    continue

                info_tensor_specs[key] = {
                    'shape': buffer_shape,
                    'dtype': dtype_str,
                    'is_scalar_aggregate': is_scalar_aggregate
                }

            env.reset()
        except Exception as e:
            # A failed discovery reset/step must fail this collector BEFORE it publishes env info: a
            # partial spec (no metric columns) is adopted by every later collector, which then dies at
            # its first horizon flush (KeyError on task_N/<metric>) while this one dies again at reset.
            print(f"[Rollout {self.worker_id}] ✗ Info tensor discovery failed; not publishing env info: {e}")
            raise

        return info_tensor_specs

    def _extract_info_for_buffer(self, infos: dict, info_tensor_specs: dict) -> dict:
        """
        Extract info tensors for buffer write - optimized version (generic helper).

        Directly accesses only known keys from info_tensor_specs instead of
        re-discovering all info tensors every timestep.

        Args:
            infos: Raw infos dict from env.step()
            info_tensor_specs: Pre-discovered info tensor specs

        Returns:
            Dict of {f'info_{key}': tensor} for buffer.add_timestep(**extra_data)
        """
        extra_data = {}
        num_envs = self.config['envs_per_rollout']

        for key in info_tensor_specs:
            value = _info_value(infos, key)

            if value is None:
                continue

            # Convert to tensor if needed
            if isinstance(value, (int, float)):
                dtype = torch.int64 if isinstance(value, int) else torch.float32
                tensor = torch.tensor([value], device=self.device, dtype=dtype).expand(num_envs)
            elif isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    tensor = value.unsqueeze(0).expand(num_envs)
                else:
                    tensor = value
            else:
                continue

            # Add to extra_data with info_ prefix
            extra_data[f'info_{key}'] = tensor

        return extra_data

    def load_config_from_file(self, config_path: str = None):
        """
        Helper to load algorithm config from file (YAML).

        Args:
            config_path: Path to config file. If None, uses self.config['config']

        Returns:
            Loaded config dict
        """
        if config_path is None:
            config_path = self.config.get('config')

        if not config_path:
            raise ValueError("No config path provided")

        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def init_scalar_aggregates(self, info_tensor_specs: dict, horizon_length: int):
        """
        Initialize local scalar aggregate tensors for accumulation (generic helper).

        Call after adopting the published schema: DexRLRollout._share_env_info for
        publication, or connect_learner / collect_rollout for attachment and updates.

        Args:
            info_tensor_specs: Dict of {key: {'shape', 'dtype', 'is_scalar_aggregate'}}
            horizon_length: Number of decision rows per horizon
        """
        self.local_scalar_aggregates = {}
        self._scalar_count_keys = {
            key: spec["presence_count"] for key, spec in info_tensor_specs.items() if "presence_count" in spec
        }
        self._scalar_presence_cpu = torch.zeros(
            (len(self._scalar_count_keys), horizon_length), dtype=torch.float64,
            pin_memory=torch.device(self.device).type == "cuda",
        )
        self._scalar_presence = {
            key: self._scalar_presence_cpu[index].numpy() for index, key in enumerate(self._scalar_count_keys)
        }
        for key, spec in info_tensor_specs.items():
            if spec.get('is_scalar_aggregate', False):
                # Create local tensor [T] to accumulate this horizon's values
                dtype_map = {'float16': torch.float16, 'float32': torch.float32, 'float64': torch.float64,
                             'int32': torch.int32, 'int64': torch.int64, 'bool': torch.bool}
                dtype = dtype_map[spec['dtype']]
                self.local_scalar_aggregates[key] = torch.zeros(
                    horizon_length, dtype=dtype, device=self.device
                )

    def stage_scalar_counts(self) -> None:
        """Upload presence once per horizon on the aggregate producer stream."""
        for index, count_key in enumerate(getattr(self, "_scalar_count_keys", {}).values()):
            self.local_scalar_aggregates[count_key].copy_(self._scalar_presence_cpu[index], non_blocking=True)

    def process_info_tensors_for_buffer(
        self,
        infos: dict,
        step: int,
        extra_data: dict,
        accumulate_scalars: bool = False,
        valid: torch.Tensor | None = None,
        valid_count: torch.Tensor | int | None = None,
    ) -> dict:
        """
        Process info tensors and separate scalar aggregates from per-environment tensors (generic helper).

        Scalar aggregates are accumulated locally and written atomically after completion.
        Per-environment tensors are added to extra_data for immediate write.

        Args:
            infos: Raw infos dict from env.step()
            step: Current stored timestep in horizon
            extra_data: Dict to add per-environment tensors to
            accumulate_scalars: Add scalar values to the stored step when several
                control steps belong to one decision.
            valid: Optional row validity for the adapter's scalar reducer.
            valid_count: Optional shared row count for the adapter's reducer.

        Returns:
            Updated extra_data dict
        """
        if not self.info_tensor_specs:
            return extra_data

        # Extract info tensors using optimized helper
        info_tensors_raw = self._extract_info_for_buffer(infos, self.info_tensor_specs)

        for key, tensor in info_tensors_raw.items():
            # Check if this is a scalar aggregate by looking at the spec
            tensor_key_without_prefix = key.removeprefix('info_')
            if tensor_key_without_prefix in self.info_tensor_specs:
                is_scalar = self.info_tensor_specs[tensor_key_without_prefix].get('is_scalar_aggregate', False)
                if is_scalar and tensor_key_without_prefix in self.local_scalar_aggregates:
                    self._accumulate_scalar_info(
                        tensor_key_without_prefix,
                        tensor,
                        step,
                        accumulate_scalars=accumulate_scalars,
                        valid=valid,
                        valid_count=valid_count,
                    )
                else:
                    # Per-environment: add to extra_data for immediate write
                    extra_data[key] = tensor
            else:
                # Not in specs (shouldn't happen with optimized extraction, but be safe)
                extra_data[key] = tensor

        return extra_data

    def _accumulate_scalar_info(
        self,
        name: str,
        tensor: torch.Tensor,
        step: int,
        *,
        accumulate_scalars: bool,
        valid: torch.Tensor | None,
        valid_count: torch.Tensor | int | None,
    ) -> None:
        """Write one scalar; adapters can supply their own reduction contract.

        The dispatcher always passes row validity and its shared count through this
        hook. The base treats scalars as indivisible reports; adapters may use that
        context to reduce per-environment fields without recomputing a count per key.
        """
        value = tensor.float().mean() if tensor.numel() > 1 else tensor
        if accumulate_scalars:
            self.local_scalar_aggregates[name][step] += value
        else:
            self.local_scalar_aggregates[name][step] = value
        present = getattr(self, "_scalar_presence", {}).get(name)
        if present is not None:
            present[step] = 1

    def flush_scalar_aggregates_to_buffer(self):
        """
        Write accumulated scalar aggregates to shared buffer (generic helper).

        Call this AFTER marking slots complete to ensure atomic writes.
        This writes all timesteps at once and increments the contribution counter.
        """
        if not self.local_scalar_aggregates:
            return

        # Registered extra tensors in the buffer (set at buffer init time).
        # A dynamically-added rollout may produce keys that weren't present when
        # the buffer was initialised (e.g. task-specific info fields).  Skip
        # those gracefully rather than crashing; warn once per key.
        registered = set(self.storage.extra_tensor_names())
        if not hasattr(self, '_missing_scalar_keys_warned'):
            self._missing_scalar_keys_warned = set()

        # Collect this horizon's registered aggregates, then commit them + the
        # contribution-count bump in ONE lock cycle so the count and the shard's
        # tensors always reflect the same set of horizons.
        named_values = {}
        for key, local_tensor in self.local_scalar_aggregates.items():
            tensor_name = f'info_{key}'
            if tensor_name not in registered:
                if tensor_name not in self._missing_scalar_keys_warned:
                    print(f"[Rollout] ⚠ scalar aggregate '{tensor_name}' not in buffer schema — skipping")
                    self._missing_scalar_keys_warned.add(tensor_name)
                continue
            named_values[tensor_name] = local_tensor  # [T] tensor

        if named_values:
            self.storage.commit_scalar_aggregates(named_values)

        # commit_scalar_aggregates completes GPU reads before this pinned source is reused.
        if hasattr(self, "_scalar_presence_cpu"):
            self._scalar_presence_cpu.zero_()
        # Zero out local tensors for next horizon
        for key in self.local_scalar_aggregates:
            self.local_scalar_aggregates[key].zero_()

    def on_shutdown(self):
        """Cleanup on shutdown (idempotent).

        Subclasses override and call ``super().on_shutdown()`` after their own
        framework-specific cleanup. Independent steps catch ``BaseException`` (not
        just ``Exception``) because the worker's ``/kill`` endpoint async-injects
        an empty-arg ``KeyboardInterrupt`` via ``PyThreadState_SetAsyncExc`` —
        that KI can fire at any bytecode during cleanup, and absorbing it
        keeps the rest of the teardown running (env, buffer, policy_manager).
        A failed IPC fence propagates and keeps cleanup retryable: neither
        model state nor a live export's acknowledgement may be discarded.
        """
        if self._shutdown_complete:
            return
        print(f"[Rollout {self.worker_id}] Shutting down...")

        # Release IPC before the slower environment teardown, with the same
        # GPU fences and acknowledgement order used for learner replacement.
        try:
            self.disconnect_learner()
        except BaseException as e:
            print(f"[Worker {self.worker_id}] Warning: IPC disconnect failed: {e!r}")
            if self.policy_manager is not None or self.storage is not None:
                # Keep model state intact for a later fence/close attempt.
                # Destroying it here can strand aliases and falsely finish teardown.
                raise

        # The incoming request chooses reuse; every successful worker script
        # leaves the scene visible while releasing its environment objects.
        environment_error: BaseException | None = None
        try:
            from dex_scale.utils.debug import is_debug_enabled
            if self.env is not None:
                if not self.preserve_simulation:
                    from dex_scale.utils.isaaclab_cleanup import force_clear_isaaclab_env
                    counts = force_clear_isaaclab_env(self.env)
                    self.env = None
                    if is_debug_enabled():
                        print(
                            f"[Worker {self.worker_id}] Env closed: "
                            + ", ".join(f"{k}={v}" for k, v in counts.items())
                        )
                else:
                    from dex_scale.utils.sim_lifecycle import clear_process_caches, release_environment
                    release_environment(self.env)
                    clear_process_caches()
                    self.env = None
                    if is_debug_enabled():
                        print(f"[Worker {self.worker_id}] Environment released; stage and timeline preserved")
        except BaseException as e:
            print(f"[Worker {self.worker_id}] Warning: Error clearing environment: {e!r}")
            environment_error = e

        # Drop the rollout policy module + zero its parameter/buffer storage.
        # Without the storage zero, CUDA IPC pins a subobject's tensor data
        # even after we null ``self.policy``.
        try:
            pol = getattr(self, "policy", None)
            if pol is not None:
                for p in getattr(pol, "parameters", lambda: [])():
                    try:
                        p.data = torch.empty(0, device=p.device, dtype=p.dtype)
                    except Exception:
                        pass
                for b in getattr(pol, "buffers", lambda: [])():
                    try:
                        b.data = torch.empty(0, device=b.device, dtype=b.dtype)
                    except Exception:
                        pass
                self.policy = None
        except BaseException as e:
            print(f"[Worker {self.worker_id}] Warning: Error clearing policy: {e!r}")

        # Drop per-rollout scalar aggregate buffers (ep_return_sum, ep_length_sum,
        # ep_count) — small T-long float64 tensors that survive across cycles
        # without explicit clear.
        try:
            agg = getattr(self, "local_scalar_aggregates", None)
            if agg:
                for k in list(agg.keys()):
                    agg[k] = None
                agg.clear()
        except BaseException:
            pass

        # Clean up heartbeat file (V1 pattern line 1037-1040)
        try:
            if self.heartbeat_file.exists():
                self.heartbeat_file.unlink()
        except BaseException:
            pass  # Don't fail on heartbeat cleanup

        if environment_error is not None:
            raise environment_error

        print(f"[Worker {self.worker_id}] ✓ Shutdown complete")

        # Mark shutdown as complete
        self._shutdown_complete = True

    # ==================== Framework-Specific (Abstract) ====================

    @abstractmethod
    def create_environment(self):
        """
        Create environment (Isaac Lab, Gymnasium, etc.).

        Returns:
            Environment instance

        Example (Isaac Lab):
            import gymnasium as gym
            return gym.make(self.task, num_envs=self.config['envs_per_rollout'])

        Example (Gymnasium):
            import gymnasium as gym
            from gymnasium.vector import AsyncVectorEnv
            return AsyncVectorEnv([lambda: gym.make(self.task) for _ in range(self.config['envs_per_rollout'])])
        """
        pass

    @abstractmethod
    def create_policy_wrapper(self) -> Any:
        """
        Create framework-specific policy wrapper for inference.

        Returns:
            Policy object implementing inference for the selected framework

        Example (Custom):
            return MyPolicyWrapper(self.policy_manager.actor_model)
        """
        pass

    def get_networks_for_sharing(self) -> Dict[str, torch.nn.Module]:
        """
        Get networks that need to be synced from learner (OPTIONAL).

        Declares which of the rollout's locally-constructed networks
        get *attached* to the learner's IPC-shared tensors. Networks
        the rollout builds but doesn't return here stay local and
        independent from the learner — see
        :meth:`Learner.get_networks_for_sharing` for the
        full policy-ownership contract.

        Common rollout-only nets that should NOT appear here:

        - DAgger's frozen teacher policy (rollout queries it every
          step; learner does surgery from state_dict and drops the
          teacher).
        - Image-augmentation modules / depth-mask processors that
          live next to the policy on the rollout side.
        - Any deterministic post-processing of actions / obs that
          has no learnable parameters.

        Returns:
            Dict of {network_name: network} to sync, or empty dict for no extra networks.
            Do NOT include 'model' — that slot is always filled by self.policy.

        Example (critic):
            def get_networks_for_sharing(self):
                networks = {}
                if self.critic is not None:
                    networks['central_value_net'] = self.critic
                return networks

        Example (no extra networks - default):
            def get_networks_for_sharing(self):
                return {}
        """
        return {}

    @property
    def rollout_control_horizon(self) -> int:
        """Physical controls per slot for single-action adapters; chunks override this."""
        return self.storage.config.timesteps

    def collect_rollout(self):
        """
        Orchestrate one rollout: sync policy, claim slots, fill buffer, mark complete.

        This method handles all slot management and policy syncing.
        Subclasses implement fill_buffer() for the actual horizon loop.

        A "rollout" means collecting N horizons (one per environment) in parallel.
        For example, with 4096 environments and horizon_length=16:
        - Claims 4096 slots
        - Fills each slot with 16 timesteps
        - Total: 4096 * 16 = 65,536 experiences collected
        """
        if self.slot_start is None:
            # Learners joining or leaving this node's allocation register as
            # shards; one int read when nothing changed (every path, not just
            # elastic jobs).
            self.storage.refresh_membership()
        self.check_connection()

        # Claim a new horizon after the preceding one was published.
        if self.slot_start is None:
            # Env-info publication precedes IPC attachment and collection. Reuse
            # the startup budget until this allocation's first observed policy
            # update, including repeated warmup horizons while a peer starts.
            claim_timeout = 60.0
            budget = self.config.get('startup_timeout', STARTUP_TIMEOUT_S)
            if (self.policy_manager is not None
                    and self.policy_manager.current_version == self._initial_policy_version):
                claim_timeout = budget
            claim_start = time.time()
            while True:
                try:
                    self.slot_start, self.slot_count = self.storage.claim_slots(
                        worker_id=self.worker_id,
                        num_slots=self.config['envs_per_rollout'],
                        block=True,
                        timeout=claim_timeout,
                    )
                    break
                except TimeoutError:
                    waited = time.time() - claim_start
                    # A full shard whose learner is alive and mid-update (a lockstep cohort
                    # waiting on a peer, a long resize boundary) is not a dead learner: keep
                    # waiting while the allocation's session is still ready for this
                    # generation, up to the startup budget. A stopped learner invalidates the
                    # session and ends this wait through check_connection/StorageShutdown.
                    if waited < budget and _learner_session_is_live(self):
                        print(f"[Rollout {self.worker_id}] shard full for {waited:.0f}s; learner alive, still waiting")
                        self.check_connection()
                        continue
                    print(f"[Rollout {self.worker_id}] ERROR: Timeout claiming slots after {waited:.1f}s")
                    print(f"[Rollout {self.worker_id}] Buffer might be full or learner may have stopped")
                    raise
            slot_end = self.slot_start + self.slot_count
            print(
                f"[Rollout {self.worker_id}] Reserved slots"
                f"[{self.slot_start}:{slot_end}] for next horizon "
                f"(expected {self.config['envs_per_rollout']})"
            )

        # Pull the latest policy before filling; the slot lifecycle already
        # serializes us against the learner (no training-flag wait needed).
        with nvtx_range("policy_sync_gate"):
            self.sync_policy_if_updated()

        # Fill buffer with one horizon of experiences (framework-specific)
        # Subclass implements: step loop, add_timestep, set_last_obs/dones
        slot_end = self.slot_start + self.slot_count
        policy_version = (
            self.policy_manager.current_version if self.policy_manager else "?"
        )
        print(
            f"[Rollout {self.worker_id}] Filling slots"
            f"[{self.slot_start}:{slot_end}] with policy v{policy_version}"
        )
        _fill_t0 = time.perf_counter()
        with nvtx_range("fill_buffer"):
            self.fill_buffer(self.slot_start, self.slot_count)
        # Times fill_buffer only (excludes the claim_slots back-pressure wait) → the
        # worker's true generation rate even when learner-bound.
        _fill_dt = time.perf_counter() - _fill_t0
        _horizon = self.rollout_control_horizon
        _roll_fps = (self.slot_count * _horizon) / _fill_dt if _fill_dt > 0 else 0.0
        print(
            f"[Rollout {self.worker_id}] Filled slots"
            f"[{self.slot_start}:{slot_end}] in {_fill_dt * 1e3:.0f}ms "
            f"→ {_roll_fps / 1e3:.0f}k env-steps/s"
        )

        # Flush scalar aggregates BEFORE marking complete so the learner
        # sees episode stats atomically with the training data.
        with nvtx_range("flush_aggregates"):
            self.flush_scalar_aggregates_to_buffer()

        # Mark slots as complete (learner can now train on them), stamping the
        # policy version that produced them for the learner's staleness metric.
        # mark_complete refuses (False) when the range was stale-reclaimed and
        # re-claimed by another writer mid-fill — the horizon is part-overwritten
        # and must be dropped, never trained on.
        with nvtx_range("mark_complete"):
            version = self.policy_manager.current_version if self.policy_manager else 0
            accepted = self.complete_rollout(self.slot_start, self.slot_count, version)
        if accepted is False:
            print(f"[Rollout {self.worker_id}] ⚠️  Horizon DROPPED: slots"
                  f"[{self.slot_start}:{self.slot_start + self.slot_count}] were"
                  f" stale-reclaimed mid-fill (horizon exceeded the buffer's"
                  f" stale_timeout). If this recurs, raise"
                  f" per_node.stale_timeout — the heartbeat should make this"
                  f" near-impossible for a live worker.")

        # Reset for next claim
        self.slot_start = None

    def complete_rollout(self, slot_start: int, slot_count: int, policy_version: int) -> bool:
        """Publish the horizon; rollouts with trailing rows defer this step."""
        return self.storage.mark_complete(slot_start, slot_count, policy_version)

    @abstractmethod
    def fill_buffer(self, slot_start: int, slot_count: int):
        """
        Fill buffer with N horizons of experiences (one per environment).

        Args:
            slot_start: Starting slot index
            slot_count: Number of slots (typically equals num_envs)

        Each slot represents one environment's trajectory over horizon_length steps.
        With N environments running in parallel, this collects N horizons simultaneously.

        Implementation should:
        1. Run N environments in parallel for horizon_length steps
        2. Write each timestep using self.storage.add_timestep(slot_start, slot_count, step, ...)
        3. Write final observations using self.storage.set_last_obs(slot_start, slot_count, obs)
        4. Write final dones using self.storage.set_last_dones(slot_start, slot_count, dones)

        Example (PPO with 4096 environments):
            # slot_count = 4096 (one slot per env)
            # horizon_length = 16 (steps per horizon)

            for step in range(horizon_length):
                # Get actions for all 4096 envs
                actions, values, neglogpacs, mu, sigma, rnn_states = self.policy.get_action_values(obs, rnn_states)

                # Step all 4096 envs in parallel
                obs, rewards, dones, infos = self.env.step(actions)  # obs.shape = [4096, ...]

                # Apply reward shaping
                shaped_rewards = self.rewards_shaper(rewards)

                # Write timestep for all 4096 slots
                # This writes step t to slots [slot_start : slot_start + 4096]
                self.storage.add_timestep(
                    slot_start, slot_count, step,
                    observations=obs,  # [4096, obs_dim]
                    actions=actions,   # [4096, action_dim]
                    rewards=rewards,   # [4096]
                    dones=dones,       # [4096]
                    values=values,
                    neglogpacs=neglogpacs,
                    mus=mu,
                    sigmas=sigma,
                    shaped_rewards=shaped_rewards,
                    rnn_states=rnn_states,
                )

            # Write last observations and dones for all slots
            self.storage.set_last_obs(slot_start, slot_count, obs)    # [4096, obs_dim]
            self.storage.set_last_dones(slot_start, slot_count, dones) # [4096]

        See DexRLRollout.fill_buffer() for a complete implementation.
        """
        pass

    def prepare_env_info(self) -> None:
        """Prepare adapter declarations before get_env_info publishes or adopts a schema.

        The default reads metadata directly from the environment. An adapter that
        builds its policy here must let setup's later create_policy_wrapper call
        reuse that same policy. Reporting storage is allocated after schema adoption.
        """
        return None

    def get_env_info(self) -> Dict[str, Any]:
        """
        Extract environment info for learner (default implementation).

        This default implementation works for any gymnasium-compatible environment.
        Override this method if you need custom behavior.

        Returns:
            Dict with obs_shape, action_shape, and optionally:
            - obs_shape_metadata: Dict obs info
            - state_shape: Asymmetric critic state shape
            - info_tensor_specs: Additional info tensors

        Example override:
            def get_env_info(self):
                info = super().get_env_info()
                info['custom_field'] = self.my_custom_value
                return info
        """
        env_info = self.env.get_env_info()
        obs_space = env_info['observation_space']
        action_space = env_info['action_space']

        # Handle dict observations (V1 pattern line 224-250)
        is_dict_obs = isinstance(obs_space, gym.spaces.Dict)

        if is_dict_obs:
            obs_shape_dict = {}
            for key, space in obs_space.spaces.items():
                obs_shape_dict[key] = {
                    'shape': space.shape,
                    'dtype': str(space.dtype),
                }

            # Find the largest observation key (for core observations tensor)
            largest_key = None
            largest_size = 0
            for key, info in obs_shape_dict.items():
                shape = info['shape']
                size = 1
                for dim in shape:
                    size *= dim
                if size > largest_size:
                    largest_size = size
                    largest_key = key

            if largest_key is None:
                raise ValueError(
                    f"Dict observation space has no keys! obs_space={obs_space}, "
                    f"spaces.items()={list(obs_space.spaces.items())}"
                )

            obs_shape_metadata = {
                'is_dict': True,
                'keys': obs_shape_dict,
                'first_key': largest_key  # Primary key for core tensor
            }
            # obs_shape is the shape of the largest key (stored in core tensor) (V1 pattern line 242)
            obs_shape = obs_shape_dict[largest_key]['shape']
        else:
            obs_shape = obs_space.shape
            obs_shape_metadata = {'is_dict': False}

            if obs_shape is None:
                raise ValueError(
                    f"Observation space has shape=None! obs_space type: {type(obs_space)}, "
                    f"obs_space: {obs_space}"
                )

        # Action shape
        action_shape = action_space.shape

        # State shape (for actor-critic) (V1 pattern line 213)
        # Use env_info if available, otherwise access state_space directly
        state_space = env_info.get('state_space')
        if state_space is not None:
            state_shape = state_space.shape
        else:
            state_shape = None

        # Info tensors (for episode statistics)
        # Use base class helper to discover info tensor specs
        info_tensor_specs = self._discover_info_tensor_specs(self.env, action_space)

        # Store info tensor specs for later use in fill_buffer
        self.info_tensor_specs = info_tensor_specs

        return {
            'obs_shape': obs_shape,
            'action_shape': action_shape,
            'state_shape': state_shape,
            'obs_shape_metadata': obs_shape_metadata,
            'info_tensor_specs': info_tensor_specs,
        }

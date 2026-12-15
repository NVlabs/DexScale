"""dex_rl rollout implementation — algorithm-agnostic.

Builds the inference-side ``RolloutPolicy`` and runs the env loop into
dex_scale's ``SharedGPUStorage``. Algo-specific tensors flow through
``record.extras`` into ``buffer.add_post_step``.
"""
from __future__ import annotations

import math
import os
from typing import Any, ClassVar, Dict, FrozenSet

import torch
from dex_rl.algos.registry import assemble_rollout_policy, get_config_class
from dex_rl.collectors.action_chunks import ActionChunkExecutor, ControlStep
from dex_rl.core.vec_env import PolicyObservationCadence, SelectiveObservationCadence, VecEnv
from dex_rl.utils.control_metrics import reduce_control_metric
from dex_rl.utils.dex_rl_cfg import merge_task_overrides
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import create_isaac_env
from dex_rl.utils.normalization import obs_clip_from_cfg

from dex_scale.integrations.dex.asset_inputs import configure_asset_trees
from dex_scale.lifecycle.info_schema import InfoSchemaMailbox, extend_info_schema
from dex_scale.replay_buffers import SharedGPUStorage
from dex_scale.rollouts import Rollout, register_rollout
from dex_scale.rollouts.task_identity import env_obs_groups, wrap_task_id
from dex_scale.utils import sim_lifecycle
from dex_scale.utils.asset_trees import asset_tree_paths, prepare_asset_trees, with_tree_paths
from dex_scale.utils.debug import is_debug_enabled
from dex_scale.utils.env_reuse import SimBuild, environment_fingerprint
from dex_scale.utils.nvtx import nvtx_range
from dex_scale.utils.task_id import NUM_TASKS_KEY, bind_num_tasks


class _ProfiledControlEnv:
    """Debug-only executor adapter: profile physical steps, preserving optional cadence."""

    def __init__(self, env: VecEnv) -> None:
        self.env = env
        self.reset = env.reset
        # Runtime protocols inspect concrete attributes, not __getattr__ delegation.
        # Conditional binding preserves the executor's isinstance capability dispatch.
        # Camera cadence belongs to evaluation, which uses the original environment.
        if isinstance(env, PolicyObservationCadence):
            self.request_policy_observation = env.request_policy_observation
        if isinstance(env, SelectiveObservationCadence):
            self.request_observation_keys = env.request_observation_keys

    def step(self, actions: torch.Tensor) -> tuple[
        dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]
    ]:
        with nvtx_range("env_step", debug_only=True):
            return self.env.step(actions)


@register_rollout("dex_rl")
class DexRLRollout(Rollout):
    """Generic rollout worker that runs any registered dex_rl algorithm."""

    variant_keys: ClassVar[FrozenSet[str]] = frozenset({"algorithm"})

    @classmethod
    def _compute_variant_keys(cls) -> FrozenSet[str]:
        import dex_rl.algos  # noqa: F401  — trigger algo registration
        try:
            import sf_zero.algos  # noqa: F401  — optional plugin
        except ImportError:
            pass
        from dex_rl.algos.registry import all_variant_keys
        return frozenset({"algorithm"}) | all_variant_keys()

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self._pending_rollouts: list[tuple[int, int, int, int, int, int, SharedGPUStorage]] = []
        self.current_obs = None
        self.dones = None
        # dones[t] = done flag for entering obs[t]; carried across steps so GAE reads dones[t+1] correctly.
        self._prev_dones = None
        self.rollout_policy = None
        self._reward_statistics_store = None
        self._reward_statistics_sequence = 0
        self._reward_statistics_collector = None
        self._cfg: Dict[str, Any] | None = None
        self._exp = None
        self._resolved_seed = 42
        self._ep_return = None
        self._ep_steps = None
        # Threaded into observe_step for DAgger augmentation needing the prev step's masks.
        self._last_info: Dict[str, Any] | None = None
        # Persistent staging for per-window RNN snapshots; lazy-alloc, reused across horizons.
        self._rnn_history: Dict[str, torch.Tensor] = {}
        self._rnn_state_keys: set = set()
        self._task_metric_sources: tuple[str, ...] = ()
        self._declared_task_metric_sources: tuple[str, ...] = ()
        self._info_request: tuple[InfoSchemaMailbox, str] | None = None
        self._chunk_executor: ActionChunkExecutor | None = None
        self._collection_info: dict[str, torch.Tensor] = {}

    @property
    def rollout_control_horizon(self) -> int:
        """Physical control horizon; shared storage contains policy decisions."""
        return self._exp.rollout_horizon

    def _resolve_seed(self) -> int:
        from dex_rl.utils.seed import set_seed

        # Don't use ``or 42``: it would clobber legal seed=0. seed=-1 combines NODE_RANK+ROLLOUT_IDX for distinct per-node seeds.
        raw_seed = self.config.get("seed")
        if raw_seed is None:
            raw_seed = 42
        rollout_idx = int(os.environ.get("ROLLOUT_IDX", "0"))
        node_rank = int(os.environ.get("NODE_RANK", "0"))
        from dex_scale.orchestration.rollout_manager import GLOBAL_ROLLOUT_STRIDE
        global_rank_offset = node_rank * GLOBAL_ROLLOUT_STRIDE + rollout_idx
        rank_offset = global_rank_offset if raw_seed == -1 else 0
        self._resolved_seed = set_seed(raw_seed, rank_offset=rank_offset)
        return self._resolved_seed

    def create_environment(self):
        self._resolve_seed()
        self._cfg = self._load_task_config()

        # The config loader separates native selectors from bare training settings.
        # Only env.* tokens belong in the factory's environment override channel.
        env_overrides = [arg for arg in self.config.get("config_overrides") or () if arg.startswith("env.")]
        if self.preserve_simulation:
            env_overrides.append("env.sim.enable_stage_reuse=True")
        with sim_lifecycle.seed_replicator_from_env() as on_env_cfg_finalized:
            env = create_isaac_env(
                task_id=self.task,
                device=str(self.device),
                num_envs=self.config["envs_per_rollout"],
                seed=self._resolved_seed,
                obs_groups=env_obs_groups(self._cfg.get("obs_groups")),
                env_yaml_block=self._cfg.get("env"),
                env_overrides=env_overrides,
                clip_obs=obs_clip_from_cfg(self._cfg.get("algo_cfg") or {}),
                clip_actions=self._cfg.get("clip_actions"),
                task_overrides=self._resolve_task_overrides(self._cfg),
                on_env_cfg_finalized=on_env_cfg_finalized,
            )

        # Multi-task: host-provided one-hot identity (task_index of
        # max_num_tasks), on the dex-rl TrainingEnv; the policy YAML decides whether it consumes ``task_id``.
        return wrap_task_id(env, self._cfg.get("obs_groups"), self.config, device=str(self.device),
                            worker_id=self.worker_id)

    def _load_task_config(self) -> Dict[str, Any]:
        """Resolve the same validated task config for reuse and environment creation."""
        from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg, resolve_dex_rl_entry_point
        from dex_rl.utils.launch import register_task

        algorithm = self.config.get("algorithm", "ppo")
        modality = self.config.get("distill_modality", "vision")
        register_task(self.task)
        config_path = resolve_dex_rl_entry_point(self.task, algorithm, modality)
        if config_path is None:
            import sys

            import gymnasium as gym
            try:
                spec = gym.spec(self.task)
                kwargs = dict(spec.kwargs or {})
                hint = (f"gym.spec({self.task!r}) found, but kwargs has no "
                        f"dex_rl_*_entry_point_cfg keys. kwargs keys: {list(kwargs)}")
            except Exception as e:
                hint = f"gym.spec({self.task!r}) raised: {type(e).__name__}: {e}"
            try:
                import dex_rl.task_configs as _configs
                hint += f"; bundled task config search paths: {list(_configs.__path__)}"
            except Exception as e:
                hint += f"; `import dex_rl.task_configs` failed: {type(e).__name__}: {e}"
            raise RuntimeError(
                f"No dex-rl entry point for task {self.task!r} "
                f"(algorithm={algorithm!r}, modality={modality!r}). {hint}. "
                f"sys.path[:5]={sys.path[:5]!r}"
            )
        resolved = load_dex_rl_cfg(
            config_path=config_path,
            algorithm=algorithm,
            extra_args=self.config.get("config_overrides", []),
        )
        # The host owns the one-hot width; a recipe deriving its per-task sizes from a root num_tasks takes it.
        if bind_num_tasks(resolved, self.config.get("max_num_tasks"), self.config.get("config_overrides", [])):
            print(f"[Rollout] {NUM_TASKS_KEY} bound to the host's one-hot width {resolved[NUM_TASKS_KEY]}")
        # EnvInfoSharing needs a non-empty config_path; runner sets it to None, so overwrite-if-falsy (not setdefault).
        if not self.config.get("config"):
            self.config["config"] = config_path

        return resolved

    def _resolve_physics(self) -> str | None:
        """Experiment physics selection; None leaves the task's configuration intact."""
        return self._resolve_preset("physics")

    def _resolve_camera_renderer(self) -> str | None:
        """Experiment camera renderer; None keeps the task's own renderer."""
        return self._resolve_preset("camera_renderer")

    def _resolve_task_overrides(self, resolved: dict[str, Any]) -> list[str]:
        """Keep native task selectors, with explicit NodeConfig selections taking precedence."""
        selections = [f"{selector}={name}" for selector, name in (
            ("physics", self._resolve_physics()), ("renderer", self._resolve_camera_renderer()))
            if name is not None]
        return merge_task_overrides(resolved.get("task_overrides"), selections)

    def _reuse_build(self) -> SimBuild:
        """Fingerprint the resolved inputs used to construct the native environment.

        Includes, overrides and project transforms resolve before selecting the
        environment, observation blocks and native task selectors passed to
        ``create_isaac_env``. This catches environment changes derived from other settings while allowing
        fresh learner, policy and clipping wrappers to use different settings.
        Raw environment overrides also reach the factory when the YAML has no
        ``env`` block; fold them into the effective environment in factory order.
        """
        trees = self.config.get("asset_trees") or {}
        source = f"run {self.config.get('run_name')}"
        pins = prepare_asset_trees(trees, pinned_by=source)
        configure_asset_trees(pins, source=source)
        overrides = self.config.get("config_overrides") or ()
        resolved = self._load_task_config()
        env_fp = environment_fingerprint(
            resolved, num_envs=self.config["envs_per_rollout"], seed=self.config.get("seed"),
            overrides=[arg for arg in overrides if arg.startswith("env.")],
        )
        sim_fp = {
            "device": str(self.device),
            "task_overrides": self._resolve_task_overrides(resolved),
            "asset_trees": dict(trees),
            "asset_paths": asset_tree_paths(trees),
        }
        return SimBuild(task_id=self.task, env_cfg=env_fp, sim_cfg=sim_fp)

    def create_policy_wrapper(self):
        """Build once for metadata preparation, then reuse for setup and IPC attachment."""
        from dex_rl.utils.env import EnvInfo

        # The inference model is prepared before publishing its declaration.
        if self.rollout_policy is not None:
            return self.rollout_policy.policy

        algorithm = self.config.get("algorithm", "ppo")
        self._exp = get_config_class(algorithm).from_dex_rl_cfg(
            self._cfg,
            task_id=self.task,
            algorithm=self._cfg.get("algorithm", algorithm),
            num_envs=self.config["envs_per_rollout"],
            device=str(self.device),
            seed=self._resolved_seed,
            experiment_name=self.config.get("experiment_name"),
            teacher_ckpt=self.config.get("teacher_ckpt"),
        )
        obs_groups = getattr(self.env, "obs_groups", None) or self._exp.obs_groups
        self._exp.set_env_info(
            EnvInfo.from_env(self.env, obs_groups=obs_groups)
        ).resolve_env_info()

        dist_ctx = DistributedContext(device=str(self.device))
        self.rollout_policy = assemble_rollout_policy(
            self._exp.algorithm,
            exp=with_tree_paths(self._exp, self.config.get("asset_trees") or {}), env=self.env, dist_ctx=dist_ctx,
        )
        tracker = self.rollout_policy.reward_statistics
        if tracker is not None:
            from uuid import uuid4

            from dex_scale.replay_buffers.reward_statistics import RewardStatisticsStore, statistics_directory

            self._reward_statistics_collector = uuid4().hex
            self._reward_statistics_store = RewardStatisticsStore(
                statistics_directory(self.config), session_id=self.config["run_name"],
                descriptor=tracker.statistics_config)

        print(f"[Rollout {self.worker_id}] ✓ Rollout policy built: "
              f"{type(self.rollout_policy).__name__}")
        self._print_architecture_and_memory()
        return self.rollout_policy.policy

    def _print_architecture_and_memory(self) -> None:
        from dex_rl.utils.logger import print_architecture

        from dex_scale.utils.memory import fmt_mb, model_bytes

        info = self._exp.env_info
        rp = self.rollout_policy
        print_architecture(
            rp.policy,
            critic=rp.critic,
            num_envs=self._exp.num_envs,
            obs_dim=info.obs_dim,
            act_dim=info.action_dim,
            critic_obs_dim=info.critic_obs_dim,
        )

        # Split IPC-shared nets vs rollout-only locals (e.g. DAgger teacher).
        ipc_ids = {id(m) for m in rp.networks_for_sharing().values()}
        parts: list = []
        ipc_b, local_b = 0, 0
        for name, mod in rp.networks().items():
            b = model_bytes(mod)
            # Main policy has its own IPC channel — count as shared.
            is_local = id(mod) not in ipc_ids and name != "policy"
            if is_local:
                local_b += b
                parts.append(f"{name}(local)={fmt_mb(b)}")
            else:
                ipc_b += b
                parts.append(f"{name}={fmt_mb(b)}")

        total = ipc_b + local_b
        print(f"[Rollout {self.worker_id}] Policy memory (inference-only): "
              f"{', '.join(parts)}, total={fmt_mb(total)}")

    def get_networks_for_sharing(self) -> Dict[str, torch.nn.Module]:
        return self.rollout_policy.networks_for_sharing()

    def prepare_env_info(self) -> None:
        """Build inference before publishing the policy's action declaration."""
        self.create_policy_wrapper()
        self.info_tensor_specs = self._build_info_tensor_specs()

    def _share_env_info(self) -> None:
        super()._share_env_info()
        # Another collector or the learner may have supplied the schema that
        # wins publication. Allocate only after that adoption is complete.
        self.init_scalar_aggregates(self.info_tensor_specs, self.rollout_policy.decision_horizon)

    def get_env_info(self) -> Dict[str, Any]:
        # Pass explicit obs_groups so EnvInfo doesn't auto-detect teacher-only keys and break IPC dim match.
        from dex_rl.utils.env import EnvInfo

        obs_groups = (
            getattr(self.env, "obs_groups", None)
            or (self._cfg.get("obs_groups") if self._cfg else None)
        )
        info = EnvInfo.from_env(self.env, obs_groups=obs_groups)

        obs_shape, obs_shape_metadata = self._build_obs_metadata(info)
        info_tensor_specs = self.info_tensor_specs
        return {
            "obs_shape": obs_shape,
            "action_shape": self._action_storage_shape(),
            "state_shape": (info.critic_obs_dim,) if info.critic_obs_dim > 0 else None,
            "obs_shape_metadata": obs_shape_metadata,
            "info_tensor_specs": info_tensor_specs,
            "obs_groups": info.obs_groups,
            "obs_space_shapes": info.obs_space_shapes,
            "extras": dict(info.extras),
        }

    def _action_storage_shape(self) -> tuple[int, ...]:
        """Use the policy's declared action event for storage."""
        return tuple(self.rollout_policy.policy.predict_bus_specs["action"].shape)

    @staticmethod
    def _build_obs_metadata(info) -> tuple:
        """Translate EnvInfo → ``(obs_shape, metadata)``. Dict obs with >1 key picks the largest as primary."""
        # Restrict to obs_groups["obs"]: obs_space_shapes includes declared-but-unfetched keys the rollout can't read.
        per_key = dict(info.obs_space_shapes or {})
        if info.obs_groups:
            actor_keys = info.obs_groups.get("obs", [])
            per_key = {k: per_key[k] for k in actor_keys if k in per_key}

        if len(per_key) > 1:
            keys = {k: {"shape": shape, "dtype": "float32"}
                    for k, shape in per_key.items()}
            primary = max(keys, key=lambda k: math.prod(keys[k]["shape"]))
            obs_shape = keys[primary]["shape"]
            metadata = {"is_dict": True, "keys": keys, "first_key": primary}
        elif per_key:
            obs_shape = next(iter(per_key.values()))
            metadata = {"is_dict": False, "keys": {}}
        else:
            obs_shape = (info.obs_dim,)
            metadata = {"is_dict": False, "keys": {}}
        return obs_shape, metadata

    def _build_info_tensor_specs(self) -> Dict[str, Dict[str, Any]]:
        from .episode import (
            control_info_tensor_specs,
            counted_info_tensor_specs,
            episode_info_tensor_specs,
            task_info_tensor_specs,
        )

        action_space = self.env.get_env_info()["action_space"]
        specs = self._discover_info_tensor_specs(self.env, action_space)
        specs.update(episode_info_tensor_specs())
        if self.rollout_policy.action_chunk_size == 1:
            # One control per row already has the correct denominator; retain
            # vector storage and upload scalar presence only once per horizon.
            specs = counted_info_tensor_specs(specs)
        else:
            specs = control_info_tensor_specs(specs)
        num_tasks = self.config.get("max_num_tasks", 0)
        if num_tasks:
            task_index = self.config["task_index"]
            if not 0 <= task_index < num_tasks:
                raise ValueError(f"task_index={task_index} must be in [0, {num_tasks})")
            self._task_metric_sources = tuple(
                name for name, spec in specs.items() if spec.get("is_scalar_aggregate", False)
            )
            self._declared_task_metric_sources = self._task_metric_sources
            specs.update(task_info_tensor_specs(specs, num_tasks, self.config.get("task_index_map")))
        return specs

    def init_scalar_aggregates(self, info_tensor_specs: dict, horizon_length: int):
        super().init_scalar_aggregates(info_tensor_specs, horizon_length)
        if self._task_metric_sources:
            prefix = f"task_{self.config['task_index']}/"
            supported = tuple(name for name in self._task_metric_sources
                              if name in self.local_scalar_aggregates
                              and f"{prefix}{name}" in self.local_scalar_aggregates)
            omitted = sorted(set(self._task_metric_sources) - set(supported))
            if omitted:
                print(f"[Rollout] Task metrics absent from adopted schema; skipping: {omitted}")
            self._task_metric_sources = supported

    def _publish_reward_statistics(self) -> None:
        if self._reward_statistics_store is not None and self.rollout_policy is not None:
            self._reward_statistics_sequence += 1
            self._reward_statistics_store.publish(
                self._reward_statistics_collector, self._reward_statistics_sequence,
                self.rollout_policy.reward_statistics.moments(), task=self.config.get("task_index", 0))

    def flush_scalar_aggregates_to_buffer(self) -> None:
        self._publish_reward_statistics()
        self.stage_scalar_counts()
        if self._task_metric_sources:
            from .episode import copy_task_aggregates

            copy_task_aggregates(
                self.local_scalar_aggregates, self.config["task_index"], self._task_metric_sources,
            )
        super().flush_scalar_aggregates_to_buffer()

    def fill_buffer(self, slot_start: int, slot_count: int) -> None:
        horizon_length = self.rollout_policy.decision_horizon
        is_dict = self.storage.is_dict_obs

        if self.current_obs is None:
            self._discard_pending_rollouts()
            raw_obs, info = self.env.reset()
            self.current_obs = raw_obs
            # The first observe_step needs the reset frame's aux_info masks (as dex_rl's LocalCollector keeps them).
            self._last_info = info
            # obs[0] from reset(): every env just started, so dones-entering is all-True.
            self.dones = torch.ones(slot_count, dtype=torch.bool, device=self.device)
            self._prev_dones = self.dones.clone()
            self._ep_return = torch.zeros(slot_count, device=self.device)
            self._ep_steps = torch.zeros(slot_count, device=self.device)

        obs_keys = list(self._exp.policy.get("obs_keys") or ["obs"])
        # The obs dict can carry keys the buffer never allocated (e.g. DAgger
        # teacher-only obs); write the declared set only, strictly indexed so a
        # missing declared key still fails loudly.
        buffer_obs_keys = self.storage.dict_obs_keys() if is_dict else None

        # One RNN-state snapshot per window; staging copied into the buffer at horizon end for the learner.
        snapshot_stride = self.rollout_policy.decision_snapshot_stride
        num_windows = horizon_length // snapshot_stride
        if self._chunk_executor is None:
            control_env = _ProfiledControlEnv(self.env) if is_debug_enabled() else self.env
            self._chunk_executor = ActionChunkExecutor(
                control_env,
                self.rollout_policy,
                self._split_control_obs,
                discount=self.rollout_policy.discount,
            )

        # Read each horizon's first decision anew; later decisions reuse reached
        # public views to avoid duplicate task-identity concatenations.
        current_critic_obs = self.env.critic_obs
        for step in range(horizon_length):
            self.check_connection()
            if step % snapshot_stride == 0:
                self.rollout_policy.snapshot_rnn_state()
                window_idx = step // snapshot_stride
                snap = self.rollout_policy.capture_rnn_state()
                if not self._rnn_state_keys:
                    self._rnn_state_keys = set(snap.keys())
                for k, v in snap.items():
                    buf = self._rnn_history.get(k)
                    if buf is None:
                        buf = torch.empty(
                            slot_count, num_windows, *v.shape[1:],
                            dtype=v.dtype, device=v.device,
                        )
                        self._rnn_history[k] = buf
                    buf[:, window_idx].copy_(v)
            current_obs = self.current_obs

            self.rollout_policy.observe_step(self._last_info)
            self._last_info = None

            with nvtx_range("policy_forward", debug_only=True):
                record = self.rollout_policy.act(current_obs,
                                                 critic_obs=current_critic_obs)
            value = record.value

            # Write post-transform obs (what act consumed); raw obs would mismatch DAgger-augmented inputs.
            # Pass tensors raw: buffer clones at submit_copy, cloning here too doubles GPU allocator pressure.
            replay_obs = self.rollout_policy.last_obs
            pre_extras = {"critic_obs": record.extras["critic_obs"]} if "critic_obs" in record.extras else {}
            if is_dict:
                self.storage.add_pre_step(
                    slot_start=slot_start,
                    slot_count=slot_count,
                    timestep=step,
                    observations_dict={k: replay_obs[k] for k in buffer_obs_keys},
                    dones=self._prev_dones,
                    **pre_extras,
                )
            else:
                self.storage.add_pre_step(
                    slot_start=slot_start,
                    slot_count=slot_count,
                    timestep=step,
                    observations=replay_obs[obs_keys[0]],
                    dones=self._prev_dones,
                    **pre_extras,
                )

            if self.storage.config.trailing_steps:
                primary = self.storage.primary_obs_key if is_dict else obs_keys[0]
                fields = {"observations": replay_obs[primary], "dones": self._prev_dones, **pre_extras}
                if is_dict:
                    fields.update({f"obs_{key}": replay_obs[key] for key in buffer_obs_keys if key != primary})
                self._write_trailing_rows(slot_count, fields, complete=False)

            self._collection_step = step
            # The synchronous executor callback writes this decision's diagnostics.
            # Storage receives tensors through extra_data, never this mutable dict.
            self._collection_info.clear()
            result = self._chunk_executor.execute(record, self._observe_control_step)
            rewards = result.reward
            terminated = result.terminated
            truncated = result.truncated
            self.dones = result.done
            self.current_obs = result.obs
            current_critic_obs = result.critic_obs
            infos = result.info
            info_data = self._collection_info
            truncated_f = truncated.float()

            # Only the fields the algorithm declared exist in the buffer: PPO
            # stores log_prob/value, an off-policy learner terminated instead
            # (its Q critics bootstrap from stored transitions).
            extra_data: Dict[str, torch.Tensor] = {
                "log_prob": record.log_prob,
                "value": value,
                "truncated": truncated_f,
                "terminated": (terminated.squeeze(-1) if terminated.dim() > 1 else terminated).bool(),
            }

            if record.extras:
                for k, v in record.extras.items():
                    if k in self._rnn_state_keys or k in pre_extras:
                        continue
                    extra_data[k] = v

            # DAgger aux supervision targets — detach to drop autograd refs.
            for k, v in result.aux_targets.items():
                extra_data[k] = v

            self._last_info = infos
            extra_data.update(info_data)

            with nvtx_range("buffer_write", debug_only=True):
                self.storage.add_post_step(
                    slot_start=slot_start, slot_count=slot_count, timestep=step,
                    actions=record.action, rewards=rewards,
                    **extra_data,
                )

            # Decision inputs have already been written to pending context rows.
            if self.storage.config.trailing_steps:
                fields = {"actions": record.action, "rewards": rewards, **extra_data}
                prewritten = {"observations", "dones", *pre_extras}
                if is_dict:
                    prewritten.update(f"obs_{key}" for key in buffer_obs_keys if key != primary)
                self._write_trailing_rows(slot_count, fields, prewritten=prewritten)

            self._prev_dones = self.dones

            self.rollout_policy.reset(self.dones)

        # Horizon-end metadata. The boundary frame goes through the SAME pipeline as every row
        # (image augmentation, uint8 parity, injected codes): observe the final step's info (its
        # masks) and transform once; the stored last_obs and the bootstrap value below both use
        # this frame. ``_last_info`` is kept for the next horizon's first act on the same obs.
        self.rollout_policy.observe_step(self._last_info)
        boundary_obs = self.rollout_policy.transform_obs(self.current_obs)
        if is_dict:
            self.storage.set_last_obs(
                slot_start, slot_count,
                {k: boundary_obs[k] for k in buffer_obs_keys})
        else:
            self.storage.set_last_obs(slot_start, slot_count, boundary_obs[obs_keys[0]])
        self.storage.set_last_dones(slot_start, slot_count, self.dones)

        for k, buf in self._rnn_history.items():
            self.storage.set_batch_tensor(k, slot_start, slot_count, buf)

        # Terminal bootstrap MUST be here: rollout's recurrent critic has the right hidden state;
        # the learner's has been mutated by minibatch updates and would bootstrap from junk.
        # no_grad (not inference_mode): LSTM does in-place h.copy_(...); inference tensors crash next horizon's act().
        # Only a whole-horizon algorithm declares it; an off-policy actor has no value to estimate.
        if "terminal_value" in self.storage.extra_tensor_names():
            # This is the final reached public view; no environment step intervenes.
            critic_obs = (current_critic_obs
                          if self.rollout_policy.critic is not None
                          else None)
            # boundary_obs is already through transform_obs once; estimate_value never transforms.
            with torch.no_grad():
                terminal_value = self.rollout_policy.estimate_value(boundary_obs, critic_obs)
            self.storage.set_batch_tensor(
                "terminal_value", slot_start, slot_count, terminal_value,
            )

    def _split_control_obs(
        self,
        obs: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        """Pair TrainingEnv's actor pack with its freshly updated public critic view.

        Read the wrapper property so task-identity augmentation is preserved.
        """
        return obs, self.env.critic_obs

    def _observe_control_step(self, step: ControlStep) -> None:
        from .episode import compute_step_aggregates

        if self.rollout_policy.reward_statistics is not None:
            self.rollout_policy.reward_statistics.update_stats(step.reward, step.done, valid=step.valid)
        # The executor uses valid=None only for single-action decisions. This matches
        # _build_info_tensor_specs: one write/presence versus masked control sums/counts.
        if step.valid is None:
            self._ep_return += step.reward
            self._ep_steps += 1
            reduction_dtype = None
        else:
            self._ep_return += torch.where(step.valid, step.reward, 0.0)
            self._ep_steps += step.valid
            reduction_dtype = self.local_scalar_aggregates["ep_count"].dtype
        for key, value in compute_step_aggregates(
            self._ep_return,
            self._ep_steps,
            step.done,
            dtype=reduction_dtype,
        ).items():
            destination = self.local_scalar_aggregates[key][self._collection_step]
            if step.valid is None:
                # One control owns the row; preserve its original reduction and write.
                destination.copy_(value)
            else:
                destination.add_(value)
        self._ep_return[step.done] = 0.0
        self._ep_steps[step.done] = 0.0
        self.process_info_tensors_for_buffer(
            step.info,
            self._collection_step,
            self._collection_info,
            accumulate_scalars=step.valid is not None,
            valid=step.valid,
        )

    def process_info_tensors_for_buffer(
        self,
        infos: dict[str, Any],
        step: int,
        extra_data: dict[str, torch.Tensor],
        accumulate_scalars: bool = False,
        valid: torch.Tensor | None = None,
        valid_count: torch.Tensor | int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Reuse one validity count across all diagnostics from this control."""
        if not self.info_tensor_specs:
            return extra_data
        if valid_count is None:
            valid_count = self.config["envs_per_rollout"] if valid is None else valid.sum()
        return super().process_info_tensors_for_buffer(
            infos,
            step,
            extra_data,
            accumulate_scalars=accumulate_scalars,
            valid=valid,
            valid_count=valid_count,
        )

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
        spec = self.info_tensor_specs[name]
        count_key = spec.get("control_count_key")
        if count_key is None:
            super()._accumulate_scalar_info(
                name,
                tensor,
                step,
                accumulate_scalars=accumulate_scalars,
                valid=valid,
                valid_count=valid_count,
            )
            return
        accumulator = self.local_scalar_aggregates[name]
        num_envs = self.config["envs_per_rollout"]
        mask_rows = spec["mask_control_rows"]
        if mask_rows and (tensor.ndim == 0 or tensor.shape[0] != num_envs):
            raise ValueError("Counted info metrics must have one row per environment.")
        if valid_count is None:
            raise ValueError("Control metric reduction requires its shared validity count.")
        if not mask_rows:
            if tensor.numel() == 1:
                tensor = tensor.reshape(1).expand(num_envs)
            # Global scalars may arrive pre-broadcast or expand above. Reject real
            # environment vectors; with one environment either layout is equivalent.
            if tensor.shape != (num_envs,) or (num_envs > 1 and tensor.stride(0) != 0):
                raise ValueError(
                    f"Global info metric {name!r} requires a scalar expanded to {num_envs} rows; "
                    f"got shape={tuple(tensor.shape)}, stride={tensor.stride()}."
                )
            # Selecting the shared scalar avoids counting a larger worker as more
            # reported observations and does not copy its value.
            tensor = tensor[0]
        entry = reduce_control_metric(
            tensor,
            num_envs=num_envs,
            valid=valid if mask_rows else None,
            valid_count=valid_count if mask_rows else num_envs,
            dtype=accumulator.dtype,
        )
        if entry is None:
            raise ValueError(f"Unsupported control metric shape for {name!r}: {tuple(tensor.shape)}")
        total, count = entry
        accumulator[step] += total
        self.local_scalar_aggregates[count_key][step] += count

    def complete_rollout(self, slot_start: int, slot_count: int, policy_version: int) -> bool:
        if self.storage.config.replay_buffer.window_mode != "trailing":
            return super().complete_rollout(slot_start, slot_count, policy_version)
        # The writer's own claim identity, never re-read from shm: after a stale
        # reclaim the slots may carry a re-claimant's stamps (even under a reused
        # worker id), and adopting those would publish its half-filled horizon.
        claim = self.storage.writer_claim
        if claim is None or slot_start != self.storage.writer_slot_start:
            raise RuntimeError("complete_rollout called for a range that is not this writer's current claim")
        sequence, generation = claim
        if not self.storage.claim_is_current(slot_start, slot_count, sequence, generation, refresh=True):
            self._drop_trailing_rollout(slot_start, slot_count, sequence, generation, storage=self.storage)
            return False
        self._pending_rollouts.append((slot_start, slot_count, policy_version, sequence, generation, 0, self.storage))
        return True

    def _write_trailing_rows(
        self,
        slot_count: int,
        values: dict[str, torch.Tensor],
        *,
        complete: bool = True,
        prewritten: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Write borrowed inputs before stepping, then finish the reached-state row.

        The pre-step call supplies only decision inputs; the completion call's
        ``prewritten`` names exactly those inputs to avoid reading mutated views.
        Only completion advances the trailing offset or publishes the horizon.
        """
        pending = []
        for start, count, version, sequence, generation, offset, storage in self._pending_rollouts:
            steps = storage.config.trailing_steps
            length = max(steps.values())
            if count != slot_count:
                raise ValueError("environment batch changed while trailing rows are pending")
            if storage.is_shutdown_requested() or not storage.claim_is_current(start, count, sequence, generation, refresh=True):
                self._drop_trailing_rollout(start, count, sequence, generation, storage=storage)
                continue
            if complete:
                fields = {key: values[key] for key, rows in steps.items() if offset < rows and key not in prewritten}
            else:
                fields = {key: values[key] for key, rows in steps.items() if offset < rows and key in values}
            storage.write_timestep(start, count, storage.config.timesteps + offset, **fields)
            if not complete:
                pending.append((start, count, version, sequence, generation, offset, storage))
                continue
            if offset + 1 == length:
                if not storage.mark_complete(start, count, version, expected_claim=(sequence, generation)):
                    self._drop_trailing_rollout(start, count, sequence, generation, storage=storage)
            else:
                pending.append((start, count, version, sequence, generation, offset + 1, storage))
        self._pending_rollouts = pending

    def _drop_trailing_rollout(self, start: int, count: int, sequence: int, generation: int, *,
                              storage: SharedGPUStorage) -> None:
        storage.flush_pending_copies()
        storage.synchronize_writes(start, count)
        storage.abandon_slots(start, count, expected_claim=(sequence, generation))
        print(f"[Rollout] Pending trailing horizon DROPPED: slots[{start}:{start + count}] "
              f"claim {sequence} generation {generation} was reclaimed or cleared.", flush=True)

    def _discard_pending_rollouts(self, storage: SharedGPUStorage | None = None) -> None:
        if not self._pending_rollouts or self.storage is None:
            return
        kept = []
        for entry in self._pending_rollouts:
            start, count, _, sequence, generation, _, owner = entry
            if storage is not None and owner is not storage:
                kept.append(entry)
                continue
            owner.flush_pending_copies()
            owner.synchronize_writes(start, count)
            owner.abandon_slots(start, count, expected_claim=(sequence, generation))
        self._pending_rollouts = kept

    def release_storage_claims(self, storage: SharedGPUStorage) -> None:
        self._discard_pending_rollouts(storage)
        super().release_storage_claims(storage)

    def release_rollout_claims(self) -> None:
        self._discard_pending_rollouts()
        super().release_rollout_claims()

    def _check_storage_schema(self, storage: SharedGPUStorage) -> None:
        super()._check_storage_schema(storage)
        if storage.config.timesteps != self.rollout_policy.decision_horizon:
            raise ValueError(
                f"Buffer decision horizon T={storage.config.timesteps} does not match "
                f"policy decision_horizon={self.rollout_policy.decision_horizon}"
            )
        action_shape = self._action_storage_shape()
        if tuple(storage.config.output_shape) != action_shape:
            raise ValueError(
                f"Buffer action shape {tuple(storage.config.output_shape)} does not match "
                f"policy action shape {action_shape}"
            )

    def on_learner_connected(self) -> None:
        self._rnn_history.clear()
        if self.current_obs is not None:
            self.rollout_policy.reset(torch.ones_like(self.dones, dtype=torch.bool))
        # Keep the current frame's aux_info with current_obs across learner restarts.

    def connect_learner(self, *, timeout: float | None = None) -> None:
        super().connect_learner(timeout=timeout)
        # The base attachment holds the session lock through on_learner_connected.
        # Submit only after it releases that lock.
        published = self._env_info_cache.get("info_tensor_specs", self.info_tensor_specs)
        if self.info_tensor_specs != published:
            self.info_tensor_specs = published
            self._task_metric_sources = self._declared_task_metric_sources
            self.init_scalar_aggregates(published, self.storage.config.timesteps)
        schema = extend_info_schema(self.info_tensor_specs, self._discovered_info_specs)
        self._info_request = None
        if schema.keys() != self.info_tensor_specs.keys():
            mailbox = InfoSchemaMailbox(self._session, self._connection_generation)
            self._info_request = (mailbox, mailbox.submit(self._discovered_info_specs))
            print("[Rollout] Requested scalar Info expansion; collecting with published fields until committed",
                  flush=True)

    def collect_rollout(self) -> None:
        if self._info_request is not None:
            mailbox, operation = self._info_request
            specs = mailbox.result(operation)
            if specs is not None:
                self.storage.attach_info_tensors(specs)
                self.info_tensor_specs = specs
                self._task_metric_sources = self._declared_task_metric_sources
                self.init_scalar_aggregates(specs, self.storage.config.timesteps)
                self._info_request = None
                print(f"[Rollout] Info schema adopted: {len(specs)} fields", flush=True)
        super().collect_rollout()

    def on_shutdown(self) -> None:
        """Disconnect IPC before releasing rollout modules and transient state.

        Catch BaseException: an async KeyboardInterrupt must not skip
        super().on_shutdown(), which closes the buffer/policy_manager to unblock the learner.
        """
        if self._shutdown_complete:
            return
        from dex_scale.utils.memory import release_module_tensors

        try:
            self._publish_reward_statistics()
        except BaseException as error:
            # Final statistics must not prevent IPC drain or view release.
            print(f"[Rollout] Final reward statistics publication failed: {error!r}")
        try:
            # Disconnect clones imported aliases and reprimes RNN weights while
            # their original shapes are intact; module cleanup must follow it.
            self.disconnect_learner()
            rp = self.rollout_policy
            if rp is not None:
                for _name, net in rp.networks().items():
                    release_module_tensors(net)
            self.rollout_policy = None
            self._reward_statistics_store = None
            self.current_obs = None
            self.dones = None
            self._prev_dones = None
            # Observations and info can alias tensors owned by the retained
            # simulation. Drop our references without changing their storage.
            self._last_info = None
            self._ep_return = None
            self._ep_steps = None
            self._rnn_history = {}
            self._rnn_state_keys = set()
            self.local_scalar_aggregates.clear()
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except BaseException as e:
            print(f"[Rollout] Warning: pre-super cleanup interrupted: {e!r}")
        finally:
            super().on_shutdown()
            # The base may have completed a retry after the first IPC fence
            # failed. Only a successful final fence permits releasing staging.
            self._chunk_executor = None
            self._collection_info.clear()

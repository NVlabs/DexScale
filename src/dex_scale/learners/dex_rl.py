"""dex_rl learner implementation — algorithm-agnostic.

Async training loop: wait for a completed horizon on the GPU IPC buffer,
feed it to the algorithm, train on one acquired batch, publish weights, release slots.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import yaml
from dex_rl.algos.registry import assemble_algorithm, get_config_class
from dex_rl.buffers.compose import validate_replay_intake
from dex_rl.core.algorithm import Algorithm
from dex_rl.utils.checkpoint import (
    FINAL_CHECKPOINT_MARKER,
    BestCheckpointPolicy,
    CheckpointManager,
    get_best_selector,
)
from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator, make_transition_counter
from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides, load_dex_rl_cfg
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo
from dex_rl.utils.logger import (
    CompositeLogger,
    PrintLogger,
    WandbLogger,
    build_metrics,
    print_architecture,
)

from dex_scale.integrations.dex.asset_inputs import checkpoint_pins, configure_asset_trees, pins_state
from dex_scale.learners import Learner, register_learner
from dex_scale.lifecycle.info_schema import InfoSchemaMailbox, LearnerInfoSchema, extend_info_schema
from dex_scale.replay_buffers import SharedSlotBuffer, SharedStorageConfig, StorageTensorSpec
from dex_scale.utils import EnvInfoSharing, wandb_utils
from dex_scale.utils.aggregates import (
    check_reduced_contributions,
    merge_metric_specs,
    plan_reported_aggregates,
    reduce_info_metrics,
)
from dex_scale.utils.asset_trees import lineage_entry, prepare_asset_trees, record_input_checkpoints, with_tree_paths
from dex_scale.utils.async_console import async_perf_segment
from dex_scale.utils.debug import is_debug_enabled
from dex_scale.utils.nvtx import nvtx_range
from dex_scale.utils.startup_budgets import STARTUP_TIMEOUT_S
from dex_scale.utils.task_id import NUM_TASKS_KEY, bind_num_tasks, relabel_task_metrics, slot_labels

if TYPE_CHECKING:
    from dex_scale.elastic.replay import ReplayTotals
    from dex_scale.elastic.worker import ElasticWorker
    from dex_scale.replay_buffers.slot_buffer import AcquireReport, DrawReport


def plan_buffer_read(granularity: str, learner_batch_slots: int | None,
                     min_complete_slots: int | None) -> int | None:
    """Resolve the host's read size once the algorithm declares its granularity."""
    validate_replay_intake(granularity, min_complete_slots)
    if granularity == "slot":
        if learner_batch_slots is None:
            raise ValueError("NodeConfig.learner_batch_slots is required for a whole-horizon algorithm")
        return int(learner_batch_slots)
    if granularity == "window":
        if learner_batch_slots is not None:
            raise ValueError("NodeConfig.learner_batch_slots does not apply to a per-draw algorithm")
        return None
    raise ValueError(f"unknown consumer granularity: {granularity!r}")


def check_whole_rounds_per_shard(slots_per_shard: int, envs_per_rollout: int) -> None:
    """A run with an exploration module reads its shard's publications folded into whole
    writer rounds (``read_since(..., rounds=True)``); a shard boundary inside a round leaves
    both shards a partial round they refuse on every read, so the shard must tile the round.
    Checked at learner boot rather than at the first update."""
    if slots_per_shard % envs_per_rollout:
        raise ValueError(
            f"algo_cfg.exploration reads whole writer rounds per shard, but the per-rank shard of "
            f"{slots_per_shard} slots is not a multiple of envs_per_rollout={envs_per_rollout}: a claim "
            f"would straddle a shard boundary and both shards would refuse every folded read. Choose "
            f"capacity_slots so that capacity_slots / len(learner_gpus) is a multiple of envs_per_rollout.")


#: Checkpoint extra_state keys dextrah's readers take (dextrah.assets.trees ASSET_PINS_KEY /
#: ASSET_LINEAGE_KEY); tests/test_asset_trees.py keeps them equal.
_ASSET_PINS_KEY = "asset_pins"
_ASSET_LINEAGE_KEY = "asset_lineage"

@register_learner("dex_rl")
class DexRLLearner(Learner):
    """Run registered algorithms through core contracts and shared host storage."""

    algo: Algorithm | None = None
    buffer: SharedSlotBuffer | None = None
    _info_schema: LearnerInfoSchema | None = None
    _elastic: ElasticWorker | None = None
    _checkpoint_manager: CheckpointManager | None = None
    _checkpoint_coordinator: CheckpointCoordinator | None = None

    # dex_rl logs via wandb directly, not via the tensorboard bridge.
    _wandb_sync_tensorboard = False

    variant_keys: ClassVar[FrozenSet[str]] = frozenset({"algorithm"})
    learner_config_fields = frozenset(
        f"{section}.{field}"
        for section, fields in {
            "algo_cfg": ("optimizer", "lr_scheduler", "num_updates", "num_epochs",
                         "minibatch_size", "micro_batch_size", "batch_size", "gradient_steps",
                         "max_grad_norm", "clip_eps", "clip_value", "value_coef", "entropy_coef",
                         "bounds_loss_coef", "shuffle_data", "gae_impl", "nan_guard"),
            "critic": ("optimizer", "lr_scheduler", "num_epochs", "minibatch_size",
                       "micro_batch_size", "clip_value", "shuffle_data"),
            "q_critic": ("optimizer", "lr_scheduler"),
        }.items()
        for field in fields
    )

    @classmethod
    def _compute_variant_keys(cls) -> FrozenSet[str]:
        import dex_rl.algos  # noqa: F401
        try:
            import sf_zero.algos  # noqa: F401
        except ImportError:
            pass
        from dex_rl.algos.registry import all_variant_keys
        return frozenset({"algorithm"}) | all_variant_keys()

    # ─────────────────────── Learner hooks ───────────────────────

    def load_algorithm_config(self) -> Dict[str, Any]:
        if "window_mode" in (self.config.get("replay_buffer") or {}):
            raise ValueError(
                "Set window_mode in dex-rl buffer.window_mode or "
                "task_args['buffer.window_mode'], not NodeConfig.replay_buffer.")
        # YAML path comes from rollout via EnvInfoSharing, not gym.spec (Isaac Sim).
        config_path = self.config.get("config")
        if not config_path:
            print("[Learner] Discovering config path from rollout via "
                  "EnvInfoSharing...")
            buffer_name = self.config.get("env_info_name") or self.config.get("buffer_name", "default_buffer")
            (_, _, config_path, *_) = EnvInfoSharing.wait_for_env_info(
                buffer_name, timeout=self._startup.remaining() or self.config.get("startup_timeout", STARTUP_TIMEOUT_S)
            )
            self.config["config"] = config_path
            print(f"[Learner] ✓ Received config from rollout: {config_path}")

        cfg = load_dex_rl_cfg(
            config_path=config_path,
            algorithm=self.config.get("algorithm", "ppo"),
            extra_args=None,  # overrides applied in _apply_config_overrides
        )
        if cfg is None:
            raise SystemExit(f"Failed to load dex-rl YAML at {config_path}")
        if {"capacity_slots", "batch_slots", "learner_read"}.intersection(cfg.get("buffer") or {}):
            print(f"[Learner] buffer capacity/read settings in {config_path} apply to standalone; "
                  "dex_scale uses NodeConfig for those settings. buffer.window_mode is shared.")
        return cfg

    def _apply_config_overrides(self) -> None:
        # dex_rl uses algo_cfg/policy prefixes; route to dex_rl's rewriter.
        overrides = self.config.get("config_overrides") or []
        if overrides:
            apply_dex_rl_overrides(self.algorithm_config, overrides)
        # The host owns the one-hot width; a recipe deriving its per-task sizes from a root num_tasks takes it.
        if bind_num_tasks(self.algorithm_config, self.config.get("max_num_tasks"), overrides):
            print(f"[Learner] {NUM_TASKS_KEY} bound to the host's one-hot width "
                  f"{self.algorithm_config[NUM_TASKS_KEY]}")

    def _task_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        """The algorithm's slot-indexed per-task statistics under the host's task labels."""
        # Match the collectors' immutable reporting schema, including task_N for
        # slots first assigned after launch. Live admission must not rename history.
        labels = self.__dict__.get("_task_slot_labels")
        if labels is None:
            labels = self._task_slot_labels = slot_labels(
                self.config.get("task_index_map"), self.config.get("max_num_tasks"))
        return relabel_task_metrics(metrics, labels) if labels else metrics

    def replay_rules(self) -> dict[str, Any]:
        # algo_cfg.replay is the replay rules both hosts read; ``sampling`` is
        # the strategy the algorithm itself binds, so only the table-side keys
        # travel with the buffer.
        replay = dict(self._exp.algo_cfg.get("replay") or {})
        return {k: replay[k] for k in ("retention", "flow_control", "min_complete_slots") if k in replay}

    def resolved_algorithm_config(self) -> Dict[str, Any]:
        # TrainingRunConfig fills algo_cfg.replay / planner from the algorithm's table; the YAML W&B saw omits them.
        return {"algo_cfg": dict(self._exp.algo_cfg)}

    def _buffer_replay_config(self) -> dict[str, Any]:
        replay_buffer = super()._buffer_replay_config() or {}
        replay_buffer["window_mode"] = self._window_mode
        return replay_buffer

    def _init_distributed(self) -> None:
        """Start the default group the way ``create_policy``'s dex-rl context does; it reuses it afterwards."""
        if not dist.is_initialized():
            DistributedContext.from_env(device=str(self.device))

    def create_policy(self, env_info: Dict[str, Any]) -> None:
        from dex_rl.buffers.slot_buffer import split_buffer_block
        from dex_rl.utils.seed import set_seed
        cfg = self.algorithm_config
        # Pin all training declarations before assembly injects runtime objects.
        from dex_scale.utils.env_reuse import to_plain
        self._training_declarations = to_plain(cfg)
        algorithm = cfg.get("algorithm", self.config.get("algorithm", "ppo"))
        # Don't use `or 42` — it would clobber a legal seed=0 (matches rollout).
        seed = self.config.get("seed")
        if seed is None or seed == -1:
            seed = 42
        # Seed before building the IPC-copied policy, else its net init is unseeded.
        set_seed(seed, rank_offset=self.rank)

        self._exp = get_config_class(algorithm).from_dex_rl_cfg(
            cfg,
            task_id=self.task,
            algorithm=algorithm,
            num_envs=self.config["envs_per_rollout"],
            device=str(self.device),
            seed=seed,
            experiment_name=self.config.get("experiment_name"),
            teacher_ckpt=self.config.get("teacher_ckpt"),
            init_policy_ckpt=self.config.get("init_policy_ckpt"),
        )
        action_shape = tuple(env_info["action_shape"])

        dist_ctx = (
            DistributedContext.from_env(device=str(self.device))
            if self.distributed else DistributedContext(device=str(self.device))
        )
        self._exp.set_env_info(EnvInfo.from_dict(env_info)).resolve_env_info()

        _, _, _, self._window_mode = split_buffer_block(self._exp.buffer)
        if self._window_mode == "logical" and self.local_world_size != 1:
            raise ValueError("window_mode=logical currently requires one learner GPU/shard per node")

        # The recorded run config keeps its asset-tree references; assembly reads the resolved files.
        self._asset_pins = prepare_asset_trees(
            self.config.get("asset_trees") or {}, pinned_by=f"run {self.config.get('run_name')}"
        )
        configure_asset_trees(self._asset_pins, source=f"run {self.config.get('run_name')}")
        # build_teacher=False: rollouts run in separate processes, so the
        # learner never queries inference-only nets (e.g. DAgger teacher).
        assembly, self._asset_lineage = record_input_checkpoints(self._exp, dist_ctx)
        self.algo = assemble_algorithm(
            self._exp.algorithm,
            exp=with_tree_paths(assembly, self._asset_pins),
            dist_ctx=dist_ctx,
            buffer=None,
            build_teacher=False,
            resume=bool(self.config.get("checkpoint")),
        )
        learner_action_shape = tuple(self.algo.policy.predict_bus_specs["action"].shape)
        if learner_action_shape != action_shape:
            raise ValueError(
                f"Learner action shape {learner_action_shape} does not match "
                f"rollout/shared-buffer action shape {action_shape}"
            )
        self.config["horizon_length"] = self.algo.decision_horizon

        self._buffer_specs = self.algo.tensor_specs(self._window_mode)
        if self.algo.reward_statistics_config is not None:
            if self.config.get("elastic_connection") is not None:
                raise ValueError("Collector reward statistics require fixed learner membership")
            from dex_scale.replay_buffers.reward_statistics import RewardStatisticsStore, statistics_directory

            self.algo.bind_reward_statistics(RewardStatisticsStore(
                statistics_directory(self.config), session_id=self.config["run_name"],
                descriptor=self.algo.reward_statistics_config, owner=self.local_rank == 0))
        self.algo.validate_external_collection()
        self._dist_ctx = dist_ctx
        self._obs_keys: List[str] = list(self._exp.policy.get("obs_keys") or ["obs"])

        # Loop cap == LR-schedule horizon (same knob) so the two can't drift apart.
        self.max_iterations = self._exp.num_updates
        print(f"[Learner] max_iterations = {self.max_iterations} "
              f"(from exp.num_updates)")

        print(f"[Learner] ✓ Algorithm built: {type(self.algo).__name__} "
              f"({self._exp.algorithm})")

        self._print_architecture_and_memory()

    def _print_architecture_and_memory(self) -> None:
        # Param memory only; optimizer/grads/activations are 0 until iter 1.
        from dex_scale.utils.memory import fmt_mb, model_bytes

        info = self._exp.env_info
        print_architecture(
            self.algo.policy,
            critic=self.algo.critic,
            aux_heads=self.algo.aux_heads,
            num_envs=self._exp.num_envs,
            obs_dim=info.obs_dim,
            act_dim=info.action_dim,
            critic_obs_dim=info.critic_obs_dim,
        )

        parts: list = []
        nets_b = 0
        for name, mod in self.algo.networks().items():
            b = model_bytes(mod)
            nets_b += b
            parts.append(f"{name}={fmt_mb(b)}")

        aux = self.algo.aux_heads
        aux_b = model_bytes(aux) if aux is not None else 0
        if aux_b > 0:
            parts.append(f"aux_heads={fmt_mb(aux_b)}")
        param_total = nets_b + aux_b
        param_parts = ", ".join(parts)
        print(
            f"[Learner] Parameter memory: {param_parts} "
            f"(total={fmt_mb(param_total)}). "
            f"Optimizer state, gradients, and activations are 0 until "
            f"iter 1 — full memory line will print after the first step."
        )

    def _print_post_step_memory(self) -> None:
        from dex_scale.utils.memory import fmt_mb, model_bytes, optimizer_bytes

        nets_b = sum(model_bytes(mod) for _, mod in self.algo.networks().items())
        aux = self.algo.aux_heads
        aux_b = model_bytes(aux) if aux is not None else 0
        opt_b = sum(optimizer_bytes(opt) for opt in self.algo.optimizers().values())

        cur = torch.cuda.memory_allocated(self.device)
        peak = torch.cuda.max_memory_allocated(self.device)
        persistent = nets_b + aux_b + opt_b
        peak_activations = max(0, peak - persistent)

        print(
            f"[Learner] Memory after first step: "
            f"params={fmt_mb(nets_b + aux_b)}, "
            f"optimizer_state={fmt_mb(opt_b)}, "
            f"current_alloc={fmt_mb(cur)}, "
            f"peak_alloc={fmt_mb(peak)} "
            f"(of which ~{fmt_mb(peak_activations)} grads+activations)"
        )

    def get_extra_buffer_tensors(self, env_info: Dict[str, Any]) -> List[StorageTensorSpec]:
        """Translate the algorithm's declared specs into dex_scale TensorSpecs.

        Window-aligned specs (``time_steps > 0``) are declared
        ``per_timestep=False``; otherwise the rollout writes a full T×N tensor
        every horizon, whose IPC handle churn races consumer-side close.
        """
        core = {"action", "reward", "done"} | set(self._obs_keys)

        specs: List[StorageTensorSpec] = []
        for s in self._buffer_specs:
            if s.name in core:
                continue
            time_steps = s.time_steps
            if time_steps > 0:
                # Storage [N, time_steps, ...]; _build_data permutes for window_rollout.
                specs.append(StorageTensorSpec(
                    s.name, shape=(time_steps, *s.shape),
                    dtype=s.dtype, per_timestep=False,
                ))
            else:
                specs.append(StorageTensorSpec(
                    s.name, shape=s.shape, dtype=s.dtype,
                    per_timestep=s.per_timestep,
                ))
        return specs

    def get_networks_for_sharing(self) -> Dict[str, torch.nn.Module]:
        return self.algo.networks_for_sharing()

    def get_trailing_buffer_steps(self, env_info: dict[str, Any]) -> dict[str, int]:
        wire = {"action": "actions", "reward": "rewards", "done": "dones"}
        metadata = env_info["obs_shape_metadata"]
        primary = metadata["first_key"] if metadata["is_dict"] else self._obs_keys[0]
        wire.update({key: "observations" if key == primary else f"obs_{key}" for key in self._obs_keys})
        return {wire.get(s.name, s.name): s.trailing_steps
                for s in self._buffer_specs if s.trailing_steps}

    def _on_policy_manager_ready(self, policy_manager) -> None:
        # Algorithm rewrap (e.g. DAgger rebuilding the DDP wrapper) can break
        # IPC alias by allocating fresh storage; recheck alignment when it happens.
        self.algo.add_post_rewrap_hook(
            lambda attr_name, iter_count: policy_manager.recheck_alignment()
        )
        print(
            f"[Learner rank={self.local_rank}] Wired "
            f"policy_manager.recheck_alignment → algo.post_rewrap_hook"
        )

    # ─────────────────────── training loop ───────────────────────

    def _initial_info_specs(self, env_info: dict) -> dict:
        connection = self.config.get("elastic_connection") or {}
        return extend_info_schema(env_info.get("info_tensor_specs") or {}, connection.get("info_specs") or {})

    def build_storage_config(self, env_info: dict) -> SharedStorageConfig:
        # A joining owner exports the committed reporting fields before its
        # shard becomes visible. The environment/training fingerprint stays fixed.
        return super().build_storage_config({**env_info, "info_tensor_specs": self._initial_info_specs(env_info)})

    def _on_buffer_ready(self) -> None:
        info_specs = self._initial_info_specs(self.env_info)
        envs_per_rollout = self._exp.num_envs
        expected_slots = plan_buffer_read(
            self.algo.consumer_granularity, self.config.get("learner_batch_slots"),
            self.storage.config.replay_buffer.min_complete_slots)
        if expected_slots is None:
            expected_slots = envs_per_rollout
        else:
            # Each rank draws from its own shard in miniblocks of min(batch, fill)
            # slots: the batch must tile a worker fill and the shard must tile the
            # miniblock (SlotTable would otherwise refuse at the first acquire).
            miniblock = min(expected_slots, envs_per_rollout)
            if ((expected_slots % envs_per_rollout and envs_per_rollout % expected_slots)
                    or self.storage.slots_per_shard % miniblock):
                raise ValueError(
                    f"learner_batch_slots={expected_slots} must be a multiple OR a whole sub-multiple of "
                    f"a worker fill (envs_per_rollout={envs_per_rollout}), and the shard of "
                    f"{self.storage.slots_per_shard} slots must tile its {miniblock}-slot miniblocks.")
            print(f"[Learner] batch: {expected_slots} slots/rank "
                  f"({expected_slots * self.config['horizon_length']} decisions/rank)")
        block = min(expected_slots, envs_per_rollout)
        if self.algo.exploration is not None:
            check_whole_rounds_per_shard(self.storage.slots_per_shard, envs_per_rollout)

        self.buffer = SharedSlotBuffer(
            self.storage, specs=self._buffer_specs, obs_keys=self._obs_keys,
            slots=expected_slots, block=block, info_specs=info_specs)
        self.algo.bind_buffer(self.buffer)
        if self._session is not None:
            self._info_schema = LearnerInfoSchema(
                self.storage, self.buffer, info_specs,
                InfoSchemaMailbox(self._session, self._connection_generation))

    def _before_ready(self) -> None:
        connection = self.config.get("elastic_connection")
        if connection is None:
            return
        from dex_scale.elastic.worker import ElasticWorker, LearnerConnection
        from dex_scale.utils.env_reuse import to_plain

        assert self.algo is not None and self.policy_manager is not None
        declarations = {
            "training": self._training_declarations, "environment": self.env_info,
            "batch_slots": self.config.get("learner_batch_slots"),
            "specs": [asdict(spec) for spec in self._buffer_specs],
        }
        digest = hashlib.sha256(json.dumps(to_plain(declarations), sort_keys=True).encode()).hexdigest()
        connection = LearnerConnection(**connection)
        self._elastic = ElasticWorker(
            connection, self.algo, self.storage, configuration_digest=digest,
            release_leadership=self._release_leadership,
            assume_leadership=self._assume_leadership,
            info_schema=self._info_schema,
        )
        self._elastic.apply(self._elastic.connection.generation)
        self._adopt_membership()

    def _adopt_membership(self) -> None:
        assert self.algo is not None
        self.collective_context = self._dist_ctx
        self.rank, self.world_size = self._dist_ctx.global_rank, self._dist_ctx.world_size
        self.distributed = self.world_size > 1
        self.current_iteration = self.algo.completed_updates
        if self._info_schema is not None:
            self._info_schema.force = True

    def _after_ready(self) -> None:
        if self._iteration_stop is not None:
            self._iteration_stop.info_schema = self._info_schema
        if self._elastic is not None:
            assert self._iteration_stop is not None
            self._iteration_stop.resize_request = self._elastic.pending
            self._elastic.ready()

    def _begin_iteration(self) -> bool:
        while True:
            stop = self.should_stop()
            if self._elastic is None:
                return not stop
            assert self._iteration_stop is not None
            generation = self._iteration_stop.resize_generation
            if generation <= self._elastic.generation:
                return not stop
            if not self._elastic.apply(generation):
                self.rank = -1  # Retiring owners never write a terminal checkpoint.
                self._retiring = True  # on_shutdown retires the shard, not the allocation
                return False
            self._adopt_membership()
            self._publish_policy()
            self._elastic.ready()
            # Joiners enter through their first iteration; survivors repeat the
            # same combined boundary vote before either cohort starts training.

    def _on_storage_drained(self) -> None:
        if self._elastic is not None:
            self._elastic.publish_snapshot(final=True)

    def _finish_iteration(self, report: AcquireReport | DrawReport,
                          replay_counters: tuple[int, int]) -> tuple[int, int, ReplayTotals | None]:
        """Fence completed reads across ranks and collect allocation accounting."""
        if self._elastic is not None:
            # The totals reduction follows lease release on every member and
            # supplies the same fence as the fixed-cohort barrier.
            totals = self._elastic.replay_totals(report)
            return totals.inserted_transitions, totals.trained_transitions, totals
        if self.distributed and self.world_size > 1:
            # Metrics were reduced while leases were held. Retain the separate
            # release fence before any rank checks its next batch's readiness.
            if self.collective_context is not None:
                self.collective_context.barrier()
            else:
                dist.barrier()
        inserted, trained = replay_counters
        return inserted, trained, None

    def _release_leadership(self) -> bytes:
        """Save recovery state and yield reporting ownership at a resize boundary."""
        assert self.algo is not None and self._composite is not None
        checkpoint = self._checkpoint_manager
        if checkpoint is None:
            raise RuntimeError("The reporting learner has no checkpoint manager")
        path = checkpoint.save_final(self.algo.completed_updates, self.algo)
        self._checkpoint_saved(path, False)
        stream = io.BytesIO()
        torch.save({"checkpoint": checkpoint.selection_state(), "wandb": wandb_utils.release_wandb_run()}, stream)
        self._composite.close()
        self._composite = CompositeLogger([])
        return stream.getvalue()

    def _assume_leadership(self, payload: bytes) -> None:
        """Keep the survivor's training state and adopt only reporting history."""
        assert self._composite is not None
        # Like membership checkpoints, reporting comes from the trusted cohort.
        # Custom selectors may use arbitrary hashable objects as bucket keys.
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        self._adopt_membership()
        if state["wandb"] is not None:
            wandb_utils.resume_wandb_run(state["wandb"])
        self._composite.close()
        self._setup_loggers()
        # Every rank built its manager; the new owner only takes over reporting.
        self._attach_checkpoint_reporting(fresh_start=False)
        assert self._checkpoint_manager is not None
        self._checkpoint_manager.restore_selection_state(state["checkpoint"])

    def _publish_policy(self) -> None:
        if self.policy_manager is not None:
            if self._elastic is None:
                self.policy_manager.publish()
            else:
                assert self.algo is not None
                self.policy_manager.publish(version=self.algo.completed_updates + 1)

    def run(self) -> None:
        # SIGUSR1 → all-threads traceback dump for NCCL hang diagnosis.
        from dex_scale.utils.hang_debug import install as install_hang_debug
        install_hang_debug()
        if self._elastic is None and self._iteration_stop is not None and self._session is not None:
            from dex_scale.lifecycle.modification import LiveLearnerModification
            self._iteration_stop.modification = LiveLearnerModification(
                self, session=self._session, generation=self._connection_generation)

        print(f"[Learner] Starting {self._exp.algorithm} training "
              f"(updates={self.max_iterations}, envs={self._exp.num_envs})...")

        self._setup_loggers()
        self._setup_checkpointing()
        if self.rank == 0 and self._checkpoint_manager is not None:
            self._attach_checkpoint_reporting(fresh_start=True)
        if self._checkpoint_coordinator is not None and (
            self._elastic is None or self._elastic.connection.generation == 1
        ):
            # One mode-independent exchange of the schedule digests before the
            # first update collective. Joiners enter through membership instead.
            self._checkpoint_coordinator.agree_startup(restored=self._restored_checkpoint)
        info_specs = self._reporting_specs()
        if self.algo.consumer_granularity == "window":
            self._run_per_draw(info_specs)
            return
        total_env_steps = 0
        total_decisions = 0
        # Fresh vs replayed: per-iteration deltas of the table's transition counters.
        # Fresh / replayed rates share learner_fps's sliding window: inserts
        # land in whole rounds, so a per-iteration rate flaps between 0 and a
        # burst under a slow writer and reads as "no fresh data".
        win_inserted = win_trained = 0
        win_t = time.perf_counter()
        completed = clean = False
        last_inserted = 0
        try:
            while self._begin_iteration():
                ckpt_mgr = self._checkpoint_manager
                self._settle_checkpoint()  # the previous save's outcome, agreed on every rank
                t0 = time.perf_counter()

                # Dead-worker GC at a steady per-iteration cadence: the wait loop only
                # runs it while blocked, but in async the learner rarely blocks.
                self.storage.detect_and_clear_stale_slots()

                # Acquire here rather than through algo.update() so the batch's
                # acquisition record outlives the block; slots are consumed on exit.
                with self.buffer.acquire() as batch:
                    # Env-info readiness precedes IPC attachment and collection.
                    # Wait for actual batches on the existing CPU stop group so
                    # NCCL cannot block a peer's late IPC export. Copy-out counts too.
                    t_batch_ready = time.perf_counter()
                    if self.should_stop():
                        break
                    batch.report.wait_seconds += time.perf_counter() - t_batch_ready
                    with nvtx_range("algo_update"):
                        metrics = self._task_metrics(self.algo.train_on(batch))
                    t_algo_update = time.perf_counter()
                    # Staleness reference, read before this iteration's publish bumps it.
                    ref_version = (self.policy_manager.current_version
                                   if self.policy_manager is not None else 0)
                    # Publish before the acquire exit frees the slots: a lockstep
                    # rollout claims the moment they free and syncs right after.
                    with nvtx_range("policy_save"):
                        self._publish_policy()
                    t_policy_save = time.perf_counter()
                    report = batch.report
                    # Reduce before the exit frees the slots: the all_reduce doubles as
                    # the cross-rank fence, so no shard frees until every rank has trained.
                    episode_metrics, replay_counters = self._reduce_episode_metrics(
                        info_specs, report.info, report.contributions,
                        (report.inserted_transitions, report.trained_transitions))
                    metrics.update(episode_metrics)
                    t_post = time.perf_counter()
                t_rollout = t0 + report.wait_seconds
                complete_by_shard = report.complete_by_shard
                samples_this_iter = report.horizon * report.num_slots
                total_decisions += samples_this_iter * self.world_size
                total_env_steps += samples_this_iter * self.algo.action_chunk_size * self.world_size

                # NaN fail-fast is opt-in and owned by the algorithm (dex-rl PPO's
                # algo_cfg.nan_guard, default off): update() raises on a non-finite
                # metric only when enabled, so a run isn't killed by default.

                if not getattr(self, "_post_step_memory_logged", False):
                    try:
                        self._print_post_step_memory()
                    except Exception as e:
                        print(f"[Learner] post-step memory report skipped: {e}")
                    self._post_step_memory_logged = True

                # The slots were consumed when the acquire exited; barrier so no rank
                # races ahead to the next all_shards_ready on a slow rank's shard.
                inserted, trained, replay_totals = self._finish_iteration(report, replay_counters)
                if replay_totals is not None:
                    total_decisions = trained
                    total_env_steps = trained * self.algo.action_chunk_size
                t_end = time.perf_counter()

                # Data-plane telemetry (Perf/*): throughput, replay/staleness,
                # pool occupancy. Every Perf/* key is defined once in
                # docs/data_plane_metrics.md — keep that the source of truth. The
                # per-draw loop below emits the same keys; differences there are
                # pool_fill, drawn_versions (drawn slots, not held), and idle =
                # pool-wait. Async-correct throughput (decisions/sec vs wall
                # clock), the overlap signal (idle = fraction of the iter spent
                # waiting on rollout), and producer-ahead (batches staged).
                tput_win, _ = self._update_throughput(total_decisions, t_end, iter_start=t0)
                # learner_fps counts transitions ACQUIRED per second — under a
                # retaining policy that includes re-reads, so it is not learning
                # throughput; the fresh/replayed split below is. (Was also logged
                # as acquired_transitions_per_s — an exact alias, now dropped.)
                metrics["Perf/learner_fps"] = tput_win
                dt = max(t_end - win_t, 1e-6)
                fresh = inserted - win_inserted
                drawn = trained - win_trained
                metrics["Perf/fresh_transitions_per_s"] = fresh / dt
                metrics["Perf/replayed_transitions_per_s"] = max(drawn - fresh, 0) / dt
                if dt >= 30.0:
                    win_inserted, win_trained, win_t = inserted, trained, t_end
                if inserted:
                    metrics["Perf/replay_ratio"] = trained / inserted
                metrics["Perf/batch_times_trained_mean"] = float(report.slot_times_trained.mean())
                metrics["Perf/writers_filling_fraction"] = report.filling_slots / report.round_slots
                if replay_totals is not None:
                    metrics["Perf/replay_capacity_slots"] = replay_totals.capacity_slots
                    metrics["Perf/replay_shards"] = replay_totals.shards
                metrics["Perf/learner_idle_ratio"] = (t_rollout - t0) / max(t_end - t0, 1e-6)
                if complete_by_shard:
                    metrics["Perf/backlog_batches"] = min(complete_by_shard) / report.num_slots
                # Staleness of THIS batch: learner updates between the acquired
                # rounds' collection and now (a re-read under a retaining policy
                # is as old as the round, not the read). resident_gap_max is the
                # pool's reach — the oldest round still held, whether read or not.
                # Clamped to ≥0 (the producing policy is never newer than the
                # consuming learner); only the owner rank holds a real version.
                if self.policy_manager is not None:
                    # Versions were stamped inside the acquire; the slots may be
                    # refilled by now, so nothing is read live here.
                    gap = np.maximum(ref_version - report.slot_versions, 0)
                    metrics["Perf/policy_version"] = ref_version
                    if self.policy_manager.inference_policy == "frozen":
                        metrics["Perf/frozen_publish_skips"] = self.policy_manager.frozen_publish_skips
                    metrics["Perf/version_gap_max"] = int(gap.max())
                    metrics["Perf/version_gap_mean"] = float(gap.mean())
                    if report.oldest_resident_version is not None:
                        metrics["Perf/resident_gap_max"] = max(ref_version - report.oldest_resident_version, 0)

                # Per-phase timing — gated off the default W&B Perf tab (DEX_SCALE_DEBUG=1).
                if is_debug_enabled():
                    metrics["Perf/t_rollout_wait_ms"] = report.wait_seconds * 1000
                    metrics["Perf/t_algo_update_ms"] = (t_algo_update - t_rollout) * 1000
                    metrics["Perf/t_policy_save_ms"] = (t_policy_save - t_algo_update) * 1000
                    metrics["Perf/t_post_ms"] = (t_post - t_policy_save) * 1000
                    metrics["Perf/t_consume_ms"] = (t_end - t_post) * 1000
                    metrics["Perf/t_iteration_ms"] = (t_end - t0) * 1000

                structured = self._log_metrics(
                    metrics,
                    env_steps=total_env_steps,
                    ckpt_mgr=ckpt_mgr,
                )
                self._checkpoint_step(structured, inserted - last_inserted)
                self._dispatch_hooks_first_update()
                last_inserted = inserted
                self.current_iteration += 1
                self.mark_training_started()
            completed = (self.max_iterations is not None
                         and 0 < self.max_iterations <= self.current_iteration)
            clean = True
        finally:
            self._save_terminal_checkpoint(completed, clean=clean)
            self.on_shutdown()


    # ─────────────────────── per-draw training loop (SAC / TD3) ───────────────────────

    def _wait_ready_to_draw(self) -> float:
        """Block until this shard holds ``min_complete_slots`` COMPLETE slots
        (every rank waits on its own shard; DDP then steps together). Returns
        the seconds spent waiting."""
        backing = self.buffer
        t0 = time.perf_counter()
        last_log = t0
        while not backing.ready_to_draw():
            if self.storage.is_shutdown_requested():
                raise RuntimeError("Shutdown requested while waiting for the replay pool to fill")
            self.storage.detect_and_clear_stale_slots()
            now = time.perf_counter()
            if now - last_log >= 10.0:
                print(f"[Learner rank={self.local_rank}] waiting for the pool: "
                      f"{backing.complete_slots}/{backing.min_complete_slots} complete slots "
                      f"({now - t0:.0f}s)")
                last_log = now
            time.sleep(0.01)
        return time.perf_counter() - t0

    def _run_per_draw(self, info_specs: Dict[str, Dict[str, Any]]) -> None:
        backing = self.buffer
        print(f"[Learner] window updates; first draw after {backing.min_complete_slots} complete "
              f"slots per shard ({self.storage.num_shards} shard(s))")
        # Fresh / replayed rates share learner_fps's 30 s window (see run()).
        win_inserted = win_trained = 0
        win_t = time.perf_counter()
        completed = clean = False
        last_inserted = 0
        try:
            while self._begin_iteration():
                ckpt_mgr = self._checkpoint_manager
                self._settle_checkpoint()
                t0 = time.perf_counter()
                self.storage.detect_and_clear_stale_slots()
                waited = self._wait_ready_to_draw()
                # Reuse the CPU stop group while peers fill replay, leaving CUDA
                # free for IPC attachment. Process-group startup has already finished.
                t_pool_ready = time.perf_counter()
                if self.should_stop():
                    break
                waited += time.perf_counter() - t_pool_ready
                with nvtx_range("algo_update"):
                    # draws through the backing; leases end at the copy event
                    metrics = self._task_metrics(self.algo.update())
                t_update = time.perf_counter()
                # Read before this iteration's publish bumps it, as run() does, so
                # Perf/policy_version and version_gap_* mean the same in both loops.
                ref_version = (self.policy_manager.current_version
                               if self.policy_manager is not None else 0)
                with nvtx_range("policy_save"):
                    self._publish_policy()
                report = backing.draw_report()
                episode_metrics, replay_counters = self._reduce_episode_metrics(
                    info_specs, report.info, report.contributions,
                    (report.inserted_transitions, report.trained_transitions))
                metrics.update(episode_metrics)
                inserted, trained, replay_totals = self._finish_iteration(report, replay_counters)
                t_end = time.perf_counter()

                # Data-plane telemetry (Perf/*) — same keys as the whole-round
                # loop above; defined once in docs/data_plane_metrics.md. Here:
                # pool_fill is per-draw-only, version_gap_* reads drawn_versions
                # (the slots the windows landed in, not whole rounds), and idle =
                # the pool wait.
                # learner_fps: transitions the learner drew per second (replay inclusive);
                # env steps: nominal transitions reserved by writer claims, over all shards.
                tput_win, _ = self._update_throughput(trained, t_end, iter_start=t0)
                metrics["Perf/learner_fps"] = tput_win
                dt = max(t_end - win_t, 1e-6)
                fresh = inserted - win_inserted
                drawn = trained - win_trained
                metrics["Perf/fresh_transitions_per_s"] = fresh / dt
                metrics["Perf/replayed_transitions_per_s"] = max(drawn - fresh, 0) / dt
                if dt >= 30.0:
                    win_inserted, win_trained, win_t = inserted, trained, t_end
                if inserted:
                    metrics["Perf/replay_ratio"] = trained / inserted
                metrics["Perf/writers_filling_fraction"] = report.filling_slots / report.round_slots
                metrics["Perf/pool_fill"] = report.complete_slots / (backing.min_complete_slots or 1)
                if replay_totals is not None:
                    metrics["Perf/replay_capacity_slots"] = replay_totals.capacity_slots
                    metrics["Perf/replay_shards"] = replay_totals.shards
                metrics["Perf/learner_idle_ratio"] = waited / max(t_end - t0, 1e-6)
                if self.policy_manager is not None:
                    metrics["Perf/policy_version"] = ref_version
                    if self.policy_manager.inference_policy == "frozen":
                        metrics["Perf/frozen_publish_skips"] = self.policy_manager.frozen_publish_skips
                    if report.drawn_versions is not None and report.drawn_versions.size:
                        gap = np.maximum(ref_version - report.drawn_versions, 0)
                        metrics["Perf/version_gap_max"] = int(gap.max())
                        metrics["Perf/version_gap_mean"] = float(gap.mean())
                    if report.oldest_resident_version is not None:
                        metrics["Perf/resident_gap_max"] = max(ref_version - report.oldest_resident_version, 0)
                if is_debug_enabled():
                    metrics["Perf/t_pool_wait_ms"] = waited * 1000
                    metrics["Perf/t_algo_update_ms"] = (t_update - t0 - waited) * 1000
                    metrics["Perf/t_iteration_ms"] = (t_end - t0) * 1000

                structured = self._log_metrics(
                    metrics, env_steps=inserted, ckpt_mgr=ckpt_mgr)
                self._checkpoint_step(structured, inserted - last_inserted)
                self._dispatch_hooks_first_update()
                last_inserted = inserted
                self.current_iteration += 1
                self.mark_training_started()
            completed = (self.max_iterations is not None
                         and 0 < self.max_iterations <= self.current_iteration)
            clean = True
        finally:
            self._save_terminal_checkpoint(completed, clean=clean)
            self.on_shutdown()

    # ─────────────────────── checkpointing ───────────────────────

    def get_checkpoint_state(self) -> Dict[str, Any]:
        return self.algo.checkpoint_state()

    def _settle_checkpoint(self) -> None:
        if self._checkpoint_coordinator is not None:
            self._checkpoint_coordinator.settle()

    def _checkpoint_step(self, structured: dict[str, float], fresh_decision_rows: int) -> None:
        """One update's checkpoint work on every rank: rank 0 writes, peers run the matched hooks."""
        ckpt_mgr, coordinator = self._checkpoint_manager, self._checkpoint_coordinator
        if ckpt_mgr is None or coordinator is None:
            return
        # Checkpoint cadence and the persisted training counter use physical controls.
        coordinator.advance(max(fresh_decision_rows, 0) * self.algo.action_chunk_size)
        if ckpt_mgr.prepare_step(self.current_iteration, structured):
            coordinator.periodic(self.current_iteration, structured, on_saved=self._checkpoint_saved)

    def _save_terminal_checkpoint(self, completed: bool, *, clean: bool) -> None:
        """The run's last checkpoint. A clean exit runs the agreed protocol and marks
        completion only when the budget was exhausted; an exception path saves a rank-0
        recovery checkpoint without collectives (a peer may be unwinding) and no marker."""
        ckpt_mgr, coordinator = self._checkpoint_manager, self._checkpoint_coordinator
        if ckpt_mgr is None or coordinator is None or getattr(self, "_retiring", False):
            return  # a retiring elastic owner handed its state over at the resize boundary
        try:
            if clean:
                coordinator.settle()
                coordinator.final(self.current_iteration, completed=completed, on_saved=self._checkpoint_saved)
            elif self.rank == 0:
                path = ckpt_mgr.save_final(self.current_iteration, self.algo)
                self._checkpoint_saved(path, False)
        except Exception as e:
            print(f"[Learner] Warning: final checkpoint failed: {e}")

    def _checkpoint_saved(self, path: str | None, selection_changed: bool) -> None:
        super()._checkpoint_saved(path, selection_changed)
        if self.rank == 0 and self.config.get("wandb_run_id") and self.config.get("wandb_project"):
            if self._checkpoint_manager is not None and (path is not None or selection_changed):
                from dex_scale.utils.checkpoint_selection import persist_selection

                run_dir = Path(self.config.get("logdir", "logs/experiments")) / self.run_name
                persist_selection(run_dir, self._checkpoint_manager.selection_state())

    def _checkpoint_attachments(self, path: str) -> dict[str, str]:
        import shutil

        from dex_rl.utils.checkpoint import checkpoint_attachment_path

        from dex_scale.utils.revision_pins import LAUNCH_CONFIG

        source = Path(self.config.get("logdir", "logs/experiments")) / self.run_name / LAUNCH_CONFIG
        if not source.is_file():
            return {}
        destination = checkpoint_attachment_path(path, "_" + LAUNCH_CONFIG)
        shutil.copyfile(source, destination)
        return {"_" + LAUNCH_CONFIG: destination}

    def _check_task_slots(self, extra_state: Optional[Dict[str, Any]]) -> None:
        """A multi-task checkpoint resumes only under the task -> slot map it was trained with."""
        saved = (extra_state or {}).get("task_slots")
        declared = (getattr(self, "config", None) or {}).get("task_index_map")  # restore runs on partially built learners too
        if saved and declared and {k: int(v) for k, v in saved.items()} != {k: int(v) for k, v in declared.items()}:
            raise ValueError(
                f"checkpoint task_slots {saved} differ from this run's task_index_map {declared}: the one-hot "
                f"task_id would be permuted. Relaunch with the checkpoint's task_slots.")
        if saved and not declared:
            print(f"[Learner] Checkpoint carries task_slots {saved}; this run declares none (single-task or legacy map)")

    def _asset_pin_state(self) -> dict[str, str]:
        """The run's pinned roots: this learner's, plus trees collectors added after launch."""
        pins = getattr(self, "_asset_pins", {})  # restore runs on partially built learners too
        return pins_state({**self._added_asset_trees(pins), **pins})

    def _added_asset_trees(self, bound: dict[str, str]) -> dict[str, str]:
        """Trees ``rollout add`` brought to this run, from the launch record the orchestrator updates.

        Read only when a checkpoint records its pins. The learner's own trees win; the
        orchestrator refuses a differing root, so a difference here means a stale record.
        """
        from dex_scale.utils.revision_pins import LAUNCH_CONFIG

        config = getattr(self, "config", None) or {}
        run_name = getattr(self, "run_name", None) or config.get("run_name")
        if not run_name:
            return {}
        path = Path(config.get("logdir", "logs/experiments")) / run_name / LAUNCH_CONFIG
        try:
            recorded = json.loads((yaml.safe_load(path.read_text()) or {}).get("asset_trees") or "{}")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, yaml.YAMLError) as error:
            print(f"[Learner] Warning: cannot read the run's asset trees from {path}: {error}")
            return {}
        differing = sorted(tree for tree in recorded.keys() & bound.keys() if recorded[tree] != bound[tree])
        if differing:
            print(f"[Learner] Warning: {path} pins {differing} differently from this learner; recording the learner's")
        return {tree: root for tree, root in recorded.items() if tree not in bound}

    def _asset_extra_state(self) -> dict[str, Any]:
        """The checkpoint's asset record: the run's pins and the consumed inputs' lineage."""
        pins = self._asset_pin_state()
        lineage = getattr(self, "_asset_lineage", {})  # restore runs on partially built learners too
        state: dict[str, Any] = {_ASSET_PINS_KEY: pins} if pins else {}
        if pins or lineage:
            state[_ASSET_LINEAGE_KEY] = dict(lineage)
        return state

    def _saved_extra_state(self) -> dict[str, Any] | None:
        """The extra state a save writes, with the run's current trees (collectors may have added some)."""
        self._checkpoint_extra_state.update(self._asset_extra_state())
        return self._checkpoint_extra_state or None

    def _check_extra_state(self, extra_state: dict[str, Any] | None) -> None:
        """Resume on the same task slots (differing tree versions are reported); later checkpoints keep the resumed
        run's lineage, with this launch's inputs recorded over it."""
        self._check_task_slots(extra_state)
        self._check_asset_pins(extra_state)
        restored = (extra_state or {}).get(_ASSET_LINEAGE_KEY) or {}
        self._asset_lineage = {**restored, **getattr(self, "_asset_lineage", {})}
        self._checkpoint_extra_state.update(self._asset_extra_state())

    def validate_checkpoint_input(self, checkpoint: dict[str, Any]) -> None:
        """Validate live checkpoint inputs before any rank changes its policy (task slots; tree versions are reported)."""
        extra_state = checkpoint.get("extra_state")
        self._check_task_slots(extra_state)
        self._check_asset_pins(extra_state)

    def _check_asset_pins(self, extra_state: dict[str, Any] | None) -> None:
        """Report a checkpoint trained on other tree versions; swapping assets is allowed.

        Resume and live swaps run on this run's trees. Later checkpoints record those pins, and
        the input's own pins stay in ``asset_lineage``.
        """
        if extra_state is None or extra_state.get(_ASSET_PINS_KEY) is None:
            return  # written before runs recorded their trees
        saved = checkpoint_pins(extra_state, source="checkpoint")
        bound = self._asset_pin_state()
        if saved != bound:
            differing = sorted(tree for tree in saved.keys() | bound.keys() if saved.get(tree) != bound.get(tree))
            print(
                f"[Learner] checkpoint asset_pins differ from this run's asset_trees for {differing}: checkpoint "
                f"{ {tree: saved.get(tree) for tree in differing} }, run { {tree: bound.get(tree) for tree in differing} }; "
                "continuing on this run's trees")

    def checkpoint_input_applied(self, ref: str, sha256: str, checkpoint: dict[str, Any]) -> None:
        """Record an accepted live policy replacement as this run's ``live_checkpoint`` input."""
        entry = lineage_entry(ref, Path(ref).name, sha256, checkpoint.get("extra_state") or {})
        self._asset_lineage = {**self._asset_lineage, "live_checkpoint": entry}
        self._checkpoint_extra_state.update(self._asset_extra_state())

    def load_checkpoint(self, path: str) -> None:
        """Resume through dex-rl's checkpoint protocol: file load, rank-shard preflight, learner
        restore (with the task-slot and asset-pin checks), rank-shard restore and the cadence
        cursor, each step agreed across ranks before the next."""
        self._setup_checkpointing()
        resumed = self._checkpoint_coordinator.resume(path, extra_state_restorer=self._check_extra_state)
        self.current_iteration = resumed.start_update
        print(f"[Learner] Restored algorithm checkpoint at update {resumed.start_update}")


    def _reporting_specs(self) -> dict:
        """Agree on reporting declarations once, before any update collective."""
        if self._info_schema is not None:
            # The existing first-boundary vote commits a common reporting union,
            # including new tasks. This dictionary is updated in place thereafter.
            return self._info_schema.specs
        specs = self.env_info.get("info_tensor_specs") or {}
        if self._elastic is not None:
            # Admission already compared the full schema. A late entrant must
            # not enter an extra collective while survivors run their loop.
            return specs
        rank_specs = [specs]
        if self.distributed and dist.is_initialized():
            rank_specs = [None] * dist.get_world_size()
            dist.all_gather_object(rank_specs, specs)
        return merge_metric_specs(rank_specs)

    def _reduce_episode_metrics(self, info_specs: dict[str, dict[str, Any]], info: dict[str, torch.Tensor],
                                contributions: int, replay_counters: tuple[int, int],
                                ) -> tuple[dict[str, float], tuple[int, int]]:
        """Reduce episode metrics and fixed-cohort replay counters together.

        Numerators and divisors cover the same shards; a zero divisor omits
        the metric for this interval. Node-shared replay counters contribute once per
        node and reuse the metrics' collective and host readback.
        """
        pending: List["torch.Tensor"] = []

        def _defer(t: "torch.Tensor | None") -> int:
            """Stage a local scalar (None → 0); return its reduce slot."""
            local = (torch.zeros((), device=self.device, dtype=torch.float32) if t is None
                     else t.float().sum().to(self.device))
            pending.append(local)
            return len(pending) - 1

        derived_plan, suppress = plan_reported_aggregates(info_specs, info, _defer)
        info_plan: List[Tuple[str, int]] = []
        counts: List[float] = []
        for name in sorted(info_specs):
            key = f"info_{name}"
            if key in suppress:
                continue
            value = info.get(key)
            numerator = None
            count = 0.0
            if value is not None and value.numel() > 0:
                if info_specs[name].get("is_scalar_aggregate", False):
                    # Each fresh horizon adds a time series to the aggregate.
                    numerator = value.float().mean()
                    count = float(contributions)
                else:
                    # Sampled payloads already contain individual observations.
                    numerator = value
                    count = float(value.numel())
            info_plan.append((f"Info/{name}", _defer(numerator)))
            counts.append(count)
        # Missing fields contribute neither a numerator nor a denominator.
        count_offset = len(pending)
        count_indices = {name: count_offset + i for i, (name, _) in enumerate(info_plan)}
        idx_contrib = count_offset + len(counts)
        counts.append(float(contributions))
        rank, world_size = 0, 1
        if self.distributed:
            if self.collective_context is not None:
                rank, world_size = self.collective_context.global_rank, self.collective_context.world_size
            elif dist.is_initialized():
                rank, world_size = dist.get_rank(), dist.get_world_size()

        counter_offset = count_offset + len(counts)
        counter_shifts: tuple[int, ...] = ()
        if self._elastic is None and world_size > 1:
            # Float32 sums must preserve the exact integer counters, including
            # unit increments beyond 2**53. Bound each limb's sum below 2**24.
            counter_bits = 24 - (world_size - 1).bit_length()
            if counter_bits < 1:
                raise ValueError("Reporting counters require fewer than 2**24 learner ranks")
            counter_shifts = tuple(range(0, 64, counter_bits))
            mask = (1 << counter_bits) - 1
            local_counters = replay_counters if self.local_rank == 0 else (0, 0)
            for counter in local_counters:
                counts.extend((counter >> shift) & mask for shift in counter_shifts)

        count_tensor = torch.tensor(counts, device=self.device, dtype=torch.float32)
        values = torch.stack(pending) if pending else count_tensor.new_empty(0)
        stacked = torch.cat((values, count_tensor))
        if self.distributed:
            if self.collective_context is not None:
                self.collective_context.all_reduce(stacked, op=dist.ReduceOp.SUM)
            elif dist.is_initialized():
                dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        reduced = stacked.tolist()
        raw_contrib = check_reduced_contributions(
            reduced, idx_contrib, rank=rank, world_size=world_size,
            local=torch.cat((values, count_tensor)).tolist() if not math.isfinite(reduced[idx_contrib]) else [],
        )

        if counter_shifts:
            # Reuse the metrics' existing readback; no accounting collective or
            # extra device-to-host synchronization is needed.
            width = len(counter_shifts)
            inserted = sum(int(reduced[counter_offset + i]) << shift
                           for i, shift in enumerate(counter_shifts))
            trained = sum(int(reduced[counter_offset + width + i]) << shift
                          for i, shift in enumerate(counter_shifts))
            replay_counters = inserted, trained
        num_contrib = max(raw_contrib, 1)
        metrics: Dict[str, float] = {}
        for name, n_idx, d_idx in derived_plan:
            if reduced[d_idx] > 0:
                metrics[name] = reduced[n_idx] / reduced[d_idx]
        metrics.update(reduce_info_metrics(
            info_plan, reduced, num_contrib, raw_contrib, count_indices=count_indices))
        return metrics, replay_counters

    def _setup_loggers(self) -> None:
        # CompositeLogger drives metrics fan-out AND checkpoint uploads. Rank > 0: empty.
        loggers = []
        if self.rank == 0:
            # extra_segments needs a dex-rl with the hook; older dex-rl just
            # loses the async console fields instead of crashing the learner.
            kwargs = {}
            if "extra_segments" in inspect.signature(PrintLogger.__init__).parameters:
                kwargs["extra_segments"] = [async_perf_segment]
            else:
                print("[Learner] dex-rl PrintLogger lacks extra_segments — "
                      "async console fields disabled (update dex-rl to see them)")
            loggers.append(
                PrintLogger(num_updates=self.max_iterations, force_color=True,
                            **kwargs)
            )
            if self.config.get("wandb_project"):
                try:
                    loggers.append(WandbLogger(attach=True))
                    print("[Learner] ✓ W&B logger attached")
                except (ImportError, RuntimeError) as e:
                    print(f"[Learner] W&B logger disabled: {e}")
        self._composite = CompositeLogger(loggers)

    def _upload_checkpoint_to_wandb(self) -> None:
        """CheckpointManager owns checkpoint and manifest uploads for this learner."""

    def _setup_checkpointing(self) -> None:
        """Build the manager and dex-rl's coordinator once, on EVERY rank: the manager holds the
        cadence predicate every rank evaluates and the coordinator's hooks run everywhere; only
        rank 0 writes files (``_attach_checkpoint_reporting``)."""
        if self._checkpoint_manager is not None:
            return
        if self.algo.writes_rank_shards and self.config.get("resume_own_run"):
            raise ValueError("own-run recovery does not support rank-shard checkpoints; the recovery bundle holds rank 0 only")
        if self.algo.writes_rank_shards and self.config.get("elastic_connection") is not None:
            # Shards are bound to the saving run's world size; a resize changes it.
            raise ValueError(
                f"{type(self.algo).__name__} writes rank-shard checkpoints, which cannot be resumed at "
                "another world size; elastic learners are not supported with rank shards")
        logdir = self.config.get("logdir", "logs/experiments")
        run_dir = os.path.join(logdir, self.run_name)
        nn_dir = os.path.join(run_dir, "nn")
        os.makedirs(nn_dir, exist_ok=True)
        save_interval = (
            self.config.get("save_freq")
            or self._exp.save_interval
            or 100
        )
        save_best_after = getattr(self._exp, "save_best_after", 100)
        save_best = getattr(self._exp, "save_best", False)
        # Keep only the newest periodic checkpoint (best_* always kept) so the
        # run dir doesn't accrue one full ~Nx-param .pth every save_interval and
        # blow the pod's ephemeral storage. 0 = keep all.
        keep_last = getattr(self._exp, "save_keep_last", 1)
        # dict → declarative spec; str → registered name; None → reward default.
        sel = getattr(self._exp, "best_selector", None)
        if isinstance(sel, dict):
            best_policy = BestCheckpointPolicy.from_dict(sel)
        elif isinstance(sel, str):
            best_policy = get_best_selector(sel)
        else:
            best_policy = None
        task_slots = self.config.get("task_index_map")
        extra_state = {"task_slots": dict(task_slots)} if task_slots else {}
        extra_state.update(self._asset_extra_state())
        self._checkpoint_extra_state = extra_state  # a resume carries the restored lineage into it
        save_interval_transitions = getattr(self._exp, "save_interval_transitions", None)
        transitions_provider, counter = make_transition_counter(self.algo, save_interval_transitions)
        ckpt_mgr = CheckpointManager(
            nn_dir, self.config.get("wandb_run_id") or self.run_name,
            save_interval=save_interval,
            save_interval_transitions=save_interval_transitions,
            transitions_provider=transitions_provider,
            save_best_after=save_best_after,
            save_best=save_best,
            keep_last=keep_last,
            best_policy=best_policy,
            # The task -> one-hot slot map and the asset record; a resume checks the slots and pins
            # (_check_extra_state). Read at save time: a resume or live swap can add lineage later.
            extra_state_provider=self._saved_extra_state,
            checkpoint_attachment_writer=self._checkpoint_attachments,
            # Rank shards commit after rank 0's write; the coordinator prunes once every rank has.
            prune_on_save=not self.algo.writes_rank_shards,
            pruning_guard=self._session.checkpoint_pruning_guard if self._session is not None else None,
        )
        if (
            self.config.get("wandb_run_id")
            and self.config.get("wandb_project")
            and (self._elastic is None or self._elastic.connection.generation == 1)
        ):
            from dex_rl.utils.distributed import distributed_phase

            from dex_scale.utils.checkpoint_selection import load_selection

            # A fresh learner still belongs to the same run: never reset its best-score history.
            # Later elastic joiners receive that history from the surviving owner instead.
            with distributed_phase(self._dist_ctx, "checkpoint selection history"):
                if self.rank == 0:
                    selection = load_selection(
                        self.config.get("wandb_entity"), self.config["wandb_project"], self.config["wandb_run_id"]
                    )
                    if selection is not None:
                        ckpt_mgr.restore_selection_state(selection)
        self._checkpoint_manager = ckpt_mgr
        self._checkpoint_coordinator = CheckpointCoordinator(
            ckpt_mgr, self.algo, self._dist_ctx, transition_counter=counter)

    def _attach_checkpoint_reporting(self, *, fresh_start: bool) -> None:
        """Rank 0 owns the files: clear a reused directory's completion marker at startup,
        route uploads through the logger and record the experiment config beside the checkpoints."""
        ckpt_mgr = self._checkpoint_manager
        assert ckpt_mgr is not None
        if fresh_start:
            # An explicit run_name may reuse a completed run's directory.
            Path(ckpt_mgr.log_dir, FINAL_CHECKPOINT_MARKER).unlink(missing_ok=True)
        ckpt_mgr.set_logger(self._composite)
        # Writes configs/dex_rl_exp.yaml, required by load_run_config / PolicyPlayer.
        from dex_scale.cluster.launch_provenance import playback_task_overrides

        metadata = self._exp.to_dict()
        metadata["task_overrides"] = playback_task_overrides(
            Path(ckpt_mgr.log_dir).parent, metadata.get("task_overrides") or [])
        ckpt_mgr.save_metadata(metadata)

    def _log_metrics(
        self,
        metrics: Dict[str, float],
        *,
        env_steps: int = 0,
        ckpt_mgr: CheckpointManager | None = None,
    ) -> Dict[str, float]:
        info_extras = {k[5:]: v for k, v in metrics.items() if k.startswith("Info/")}
        structured = build_metrics(
            logs=metrics,
            episode_reward=metrics.get("episode_reward"),
            episode_length=metrics.get("episode_length"),
            env_steps=env_steps,
            info_extras=info_extras or None,
        )
        # Per-bucket bests → W&B summary + metrics.json.
        if ckpt_mgr is not None:
            for tag, score in ckpt_mgr.best_scores.items():
                structured[f"Best/{tag}" if tag else "Best/score"] = float(score)
        self._composite.log(structured, self.current_iteration)
        self._write_metrics_file(structured)
        return structured

    # ─────────────────────── shutdown ───────────────────────

    def on_shutdown(self) -> None:
        import traceback

        if self._elastic is not None:
            self._elastic.stop_requests()

        def _safe_close(label: str, obj) -> None:
            if obj is None:
                return
            try:
                obj.close()
            except BaseException:            # /kill injects KeyboardInterrupt at any bytecode
                print(f"[Learner] {label}.close() failed:")
                traceback.print_exc()

        # Close the buffer adapter BEFORE the algorithm: its T×N views else
        # pin the full last-horizon shard.
        _safe_close("buffer", self.buffer)
        self.buffer = None
        if self.algo is not None:
            _safe_close("algo", self.algo)
            self.algo = None
        if hasattr(self, "_composite"):
            _safe_close("logger", self._composite)
            self._composite = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            super().on_shutdown()
        finally:
            if self._elastic is not None:
                self._elastic.close()

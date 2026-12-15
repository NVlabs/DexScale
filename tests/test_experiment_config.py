# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Tests for ExperimentConfig Pydantic models."""

import importlib.util
from pathlib import Path

import pytest

try:
    from pydantic import ValidationError
except ImportError:
    pytest.skip("pydantic not installed", allow_module_level=True)

# Import cluster.config directly to avoid triggering dex_scale.__init__ heavy deps
import importlib

pytestmark = [pytest.mark.replay_buffer]

_config_mod = importlib.import_module("dex_scale.cluster.config")
Dep = _config_mod.Dep
ExperimentConfig = _config_mod.ExperimentConfig
NodeSelectionMatch = _config_mod.NodeSelectionMatch
NodeConfig = _config_mod.NodeConfig
WandbConfig = _config_mod.WandbConfig


def _minimal_config(**overrides):
    """Helper to create a minimal valid config."""
    defaults = dict(
        name="test_experiment",
        tasks=["Isaac-Ant"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=1024,
            replay_buffer={"capacity_slots": 1024}, learner_batch_slots=1024,
        ),
    )
    defaults.update(overrides)
    return ExperimentConfig(**defaults)


class TestMinimalConfig:
    def test_minimal_config_validates(self):
        config = _minimal_config()
        assert config.name == "test_experiment"
        assert config.tasks == ["Isaac-Ant"]
        assert config.learner == "dex_rl"  # default
        assert config.seed == 42  # default

    def test_config_without_node_selection(self):
        config = _minimal_config(node_selection=None)
        assert config.node_selection is None
        assert config.world_size == 1  # default for no node_selection

    def test_defaults_applied(self):
        config = _minimal_config()
        assert config.lifecycle == "persistent"
        assert config.master_port == 0
        assert config.runner is None  # auto-detected
        assert config.resolved_runner == "dex_scale.runners.single_task_orchestrator"
        assert config.deps == []
        assert config.rollout_setup_scripts == []
        assert config.task_args == {}
        assert config.per_task_args == {}
        assert config.wandb is None


class TestRoundTrip:
    def test_json_round_trip(self):
        config = _minimal_config(
            deps=[Dep(path="/workspace/foo", repo="org/foo", branch="main")],
            task_args={"env.use_camera": True, "env.dict_obs": False},
            wandb=WandbConfig(project="test", entity="example-entity"),
        )
        json_str = config.model_dump_json()
        restored = ExperimentConfig.model_validate_json(json_str)
        assert restored.name == config.name
        assert restored.task_args == config.task_args
        assert restored.deps[0].branch == "main"
        assert restored.wandb.project == "test"


class TestComputedFields:
    def test_world_size_default(self):
        config = _minimal_config()
        assert config.world_size == 1  # no node_selection → default 1

    def test_world_size_match(self):
        config = _minimal_config(
            node_selection=NodeSelectionMatch(
                task="Test-Task", total_envs=4096, count=4
            ),
        )
        assert config.world_size == 4

    def test_num_rollout_workers(self):
        config = _minimal_config(
            per_node=NodeConfig(
                rollout_gpus=["cuda:0", "cuda:1", "cuda:2"],
                learner_gpus=["cuda:3"],
                envs_per_rollout=2048,
                replay_buffer={"capacity_slots": 6144}, learner_batch_slots=2048,
            ),
        )
        assert config.per_node.num_rollout_workers == 3


class TestGetServers:
    def test_always_raises(self):
        """Servers always come from CLI --servers, never from config."""
        config = _minimal_config()
        with pytest.raises(ValueError, match="--servers"):
            config.get_servers()

    def test_with_match_raises(self):
        config = _minimal_config(
            node_selection=NodeSelectionMatch(
                task="Test-Task", total_envs=4096, count=2
            ),
        )
        with pytest.raises(ValueError, match="--servers"):
            config.get_servers()


class TestBuildArgs:
    @pytest.mark.parametrize("per_task", [False, True])
    @pytest.mark.parametrize("value", [None, {"optional": None}, [1, None]])
    def test_optional_task_args_round_trip(self, per_task: bool, value: object) -> None:
        from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides

        args = {"algo_cfg.target_ratio_clip": value}
        if per_task:
            config = _minimal_config(tasks=["TaskA"], per_task_args={"TaskA": args})
            overrides = config.build_per_task_args_list()[2:]
        else:
            config = _minimal_config(task_args=args)
            overrides = config.build_task_args_list()
        parsed = {"algo_cfg": {"target_ratio_clip": 2.0}}
        apply_dex_rl_overrides(parsed, overrides)
        assert parsed["algo_cfg"]["target_ratio_clip"] == value

    def test_build_task_args_list(self):
        config = _minimal_config(
            task_args={
                "env.use_camera": True,
                "agent.params.config.learning_rate": 0.0001,
            },
        )
        args = config.build_task_args_list()
        assert "env.use_camera=True" in args
        assert "agent.params.config.learning_rate=0.0001" in args

    def test_build_task_args_list_empty(self):
        config = _minimal_config()
        assert config.build_task_args_list() == []

    def test_build_per_task_args_list(self):
        config = _minimal_config(
            tasks=["TaskA", "TaskB"],
            per_task_args={
                "TaskA": {"env.foo": 1, "env.bar": 2},
                "TaskB": {"env.baz": 3},
            },
        )
        args = config.build_per_task_args_list()
        assert "--per_task_args" in args
        assert "TaskA" in args
        assert "env.foo=1" in args
        assert "TaskB" in args

    def test_build_per_task_args_list_empty(self):
        config = _minimal_config()
        assert config.build_per_task_args_list() == []


class TestValidation:
    def test_per_task_args_rejects_undeclared_task(self):
        with pytest.raises(ValidationError, match="per_task_args names unknown tasks"):
            _minimal_config(per_task_args={"TaskA": {"env.foo": 1}})

    def test_missing_name_raises(self):
        with pytest.raises(ValidationError):
            ExperimentConfig(
                tasks=["Test"],
                per_node=NodeConfig(
                    rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=1024,
                ),
            )

    def test_missing_tasks_raises(self):
        with pytest.raises(ValidationError):
            ExperimentConfig(
                name="test",
                per_node=NodeConfig(
                    rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=1024,
                ),
            )

    def test_invalid_lifecycle_raises(self):
        with pytest.raises(ValidationError):
            _minimal_config(lifecycle="invalid")

    def test_no_node_selection_is_valid(self):
        config = _minimal_config()
        assert config.node_selection is None


class TestSampleConfigs:
    """Test that the sample experiment config files validate correctly."""

    @staticmethod
    def _load_config(path_str: str):
        path = Path(path_str).resolve()
        if not path.exists():
            pytest.skip(f"Config file not found: {path}")
        spec = importlib.util.spec_from_file_location("cfg", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.config

    def test_dex_ddp(self):
        config = self._load_config("experiments/configs/dex_ddp.py")
        assert isinstance(config, ExperimentConfig)
        assert config.node_selection is None  # servers via CLI
        assert config.learner == "dex_rl"
        # Only ``dex`` is declared as a dep — the rest
        # (dex-rl, dex-tensors, fabrics-sim) were trimmed from all
        # experiment configs in commit a778815 ("Temporarily remove
        # deps from all configs") because OSMO submissions install
        # them via the workflow yaml's git-checkout block instead.
        assert [d.path for d in config.deps] == ["dex"]

    def test_ant(self):
        config = self._load_config("experiments/configs/ant.py")
        assert isinstance(config, ExperimentConfig)
        assert config.tasks == ["Isaac-Ant-Direct"]
        assert config.get_per_node(0).num_rollout_workers == 1

    def test_newton_physx_cotrain(self):
        config = self._load_config("experiments/configs/dextrah_kuka_allegro_cotrain_reuse.py")
        assert isinstance(config, ExperimentConfig)
        assert config.node_selection is None  # servers passed via CLI
        assert config.world_size == 1  # default when no node_selection
        assert config.tasks == ["Dextrah-KukaAllegro-Pose-Lift-Program"]
        node = config.get_per_node(0)
        assert node.num_rollout_workers == 2
        # One task on two backends: each worker slot selects its own physics.
        assert node.physics == {"0:0": "newton_mjwarp", "1:0": "physx"}


class TestNodeConfigSchema:
    def test_learner_gpus_required(self):
        with pytest.raises(ValueError, match="learner_gpus must be non-empty"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=[],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=1024)

    def test_learner_gpus_no_duplicates(self):
        with pytest.raises(ValueError, match="duplicates"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:1"],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=512)

    def test_learner_batch_slots_exceeding_shard_raises(self):
        # batch > buffer: writers fill the buffer, the learner can never assemble
        # the batch, both deadlock. Must fail loud at config import, not at runtime.
        with pytest.raises(ValueError, match="exceeds the per-shard capacity"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                    envs_per_rollout=8192, replay_buffer={"capacity_slots": 8192}, learner_batch_slots=81920)

    def test_learner_batch_slots_equal_capacity_is_lockstep_ok(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                       envs_per_rollout=8192, replay_buffer={"capacity_slots": 8192}, learner_batch_slots=8192)
        assert node.learner_batch_slots == node.capacity_slots

    def test_learner_batch_slots_per_shard_not_whole_buffer(self):
        # capacity splits across ranks: a batch of 8192 fits the 8192 buffer but NOT
        # a 4096 shard (8192 // 2 ranks) — a naive batch<=capacity check would miss this.
        with pytest.raises(ValueError, match="exceeds the per-shard capacity"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:2"],
                    envs_per_rollout=4096, replay_buffer={"capacity_slots": 8192}, learner_batch_slots=8192)

    def test_learner_batch_slots_must_tile_worker_fill(self):
        # The learner raises this at boot; a config that can never boot must die at import.
        for batch in (3000, 6144):
            with pytest.raises(ValueError, match="sub-multiple"):
                NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                        envs_per_rollout=4096, replay_buffer={"capacity_slots": 81920}, learner_batch_slots=batch)

    def test_learner_batch_slots_sub_multiple_ok(self):
        # Sub-fill batches are deliberate: a rank may draw part of one worker fill.
        NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                envs_per_rollout=4096, replay_buffer={"capacity_slots": 8192}, learner_batch_slots=2048)
        NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:2"],
                envs_per_rollout=4096, replay_buffer={"capacity_slots": 8192}, learner_batch_slots=1024)

    def test_tiling_is_per_rank_and_the_shard_must_tile_the_miniblock(self):
        # 3 ranks x 2048 on a 4096 fill: a whole sub-multiple per rank, shard 8192 tiles 2048.
        NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:2", "cuda:3"], envs_per_rollout=4096,
                replay_buffer={"capacity_slots": 24576}, learner_batch_slots=2048)
        with pytest.raises(ValueError, match="sub-multiple"):     # 6144 per rank never tiles a 4096 fill
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:2"], envs_per_rollout=4096,
                    replay_buffer={"capacity_slots": 81920}, learner_batch_slots=6144)
        with pytest.raises(ValueError, match="sub-multiple"):     # 3072 straddles two fills
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"] * 1 + ["cuda:2", "cuda:3", "cuda:4"],
                    envs_per_rollout=4096, replay_buffer={"capacity_slots": 12288}, learner_batch_slots=3072)
        with pytest.raises(ValueError, match="tile its"):         # shard 6144 does not tile 4096-slot miniblocks
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:2"], envs_per_rollout=4096,
                    replay_buffer={"capacity_slots": 12288}, learner_batch_slots=4096)

    @pytest.mark.parametrize("bad", [0, 0.0, -5.0])
    def test_stale_timeout_must_be_positive(self, bad):
        with pytest.raises(ValueError, match="stale_timeout_s"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=64,
                    replay_buffer={"capacity_slots": 128, "stale_timeout_s": bad})

    @pytest.mark.parametrize("bad", ["abc", -1, 3.7, True])
    def test_replay_seed_is_validated_at_import(self, bad):
        with pytest.raises(ValueError, match="seed"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=64,
                    replay_buffer={"capacity_slots": 128, "seed": bad})

    def test_replay_buffer_metadata_lock_timeout_is_a_host_knob(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=1024,
                       replay_buffer={"capacity_slots": 1024, "metadata_lock_timeout_s": 10})
        assert node.metadata_lock_timeout_s == 10
        assert "metadata_lock_timeout_s" not in node.buffer_args   # a per-process bound, not a replay rule
        with pytest.raises(ValueError, match="metadata_lock_timeout_s"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=1024,
                    replay_buffer={"capacity_slots": 1024, "metadata_lock_timeout_s": 0})

    def test_minimal_replay_buffer_derives_round_slots(self):
        # The minimal dict must still reach the learner: round_slots sizes flow
        # control's tolerance and Perf/writers_filling_fraction by one node's fill.
        node = NodeConfig(rollout_gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"], learner_gpus=["cuda:4"],
                       envs_per_rollout=4096,
                       replay_buffer={"capacity_slots": 81920, "stale_timeout_s": 60})
        assert node.buffer_args == {"round_slots": 4096 * 4}
        assert node.stale_timeout == 60

    def test_p2p_queue_size_is_a_top_level_transport_knob(self):
        # Peer of rollout_policy_sync_strategy/frozen_policy_publish — the
        # sim-GPU ↔ buffer-GPU comm channel, not a replay_buffer sub-key.
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                       envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024},
                       p2p_queue_size=256)
        assert node.p2p_queue_size == 256

    def test_p2p_queue_size_defaults_to_100(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                       envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024})
        assert node.p2p_queue_size == 100

    def test_p2p_queue_size_rejects_non_positive(self):
        with pytest.raises(ValueError, match="p2p_queue_size"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024},
                    p2p_queue_size=0)

    def test_physics_defaults_to_the_task_configuration(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                       envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024})
        assert node.physics is None

    def test_physics_accepts_one_name_or_a_per_slot_map(self):
        kw = {"rollout_gpus": ["cuda:0", "cuda:1"], "learner_gpus": ["cuda:2"],
              "envs_per_rollout": 1024, "replay_buffer": {"capacity_slots": 1024}}
        assert NodeConfig(**kw, physics="newton_mjwarp").physics == "newton_mjwarp"
        per_slot = {"0:0": "newton_mjwarp", "1:0": "physx"}
        assert NodeConfig(**kw, physics=per_slot).physics == per_slot

    @pytest.mark.parametrize("bad, match", [
        ({"0": "newton_mjwarp"}, "worker slot"),
        ({"cuda:0:0": "newton_mjwarp"}, "worker slot"),
        ({"3:0": "newton_mjwarp"}, "not in rollout_gpus"),
        ({"0:0": ""}, "non-empty preset name"),
        ("", "NodeConfig.physics must be"),
        (["newton_mjwarp"], "NodeConfig.physics must be"),
    ])
    def test_physics_rejects_malformed_specs(self, bad, match):
        with pytest.raises(ValueError, match=match):
            NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:2"],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, physics=bad)

    def test_camera_renderer_defaults_to_the_task_configuration(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                       envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024})
        assert node.camera_renderer is None

    def test_camera_renderer_accepts_one_name_or_a_per_slot_map_beside_physics(self):
        kw = {"rollout_gpus": ["cuda:0", "cuda:1"], "learner_gpus": ["cuda:2"],
              "envs_per_rollout": 1024, "replay_buffer": {"capacity_slots": 1024}}
        assert NodeConfig(**kw, camera_renderer="isaacsim_rtx").camera_renderer == "isaacsim_rtx"
        per_slot = {"0:0": "isaacsim_rtx", "1:0": "rtx"}
        assert NodeConfig(**kw, camera_renderer=per_slot).camera_renderer == per_slot
        node = NodeConfig(**kw, physics="newton_mjwarp", camera_renderer=per_slot)
        assert (node.physics, node.camera_renderer) == ("newton_mjwarp", per_slot)

    @pytest.mark.parametrize("bad, match", [
        ({"0": "isaacsim_rtx"}, "worker slot"),
        ({"cuda:0:0": "isaacsim_rtx"}, "worker slot"),
        ({"3:0": "isaacsim_rtx"}, "not in rollout_gpus"),
        ({"0:0": ""}, "non-empty preset name"),
        ("", "NodeConfig.camera_renderer must be"),
        (["isaacsim_rtx"], "NodeConfig.camera_renderer must be"),
    ])
    def test_camera_renderer_rejects_malformed_specs(self, bad, match):
        with pytest.raises(ValueError, match=match):
            NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:2"],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, camera_renderer=bad)

    def test_p2p_backpressure_timeout_defaults_and_rejects_non_positive(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                       envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024})
        assert node.p2p_backpressure_timeout == 0.001
        for bad in (0, -0.5):
            with pytest.raises(ValueError, match="p2p_backpressure_timeout"):
                NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                        envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024},
                        p2p_backpressure_timeout=bad)

    def test_frozen_publish_drain_s_defaults_and_rejects_non_positive(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                       envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024})
        assert node.frozen_publish_drain_s == 5.0
        with pytest.raises(ValueError, match="frozen_publish_drain_s"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024},
                    frozen_publish_drain_s=0)

    def test_buffer_gpu_warning_when_not_in_rollout_or_learner(self):
        # Phase A: buffer_gpu outside learner_gpus is now a hard error (not just a warning),
        # because the buffer must be sharded across learner GPUs. The UserWarning for
        # "not in rollout_gpus/learner_gpus" fires first, then the ValueError fires for
        # "not in learner_gpus". Both should trigger together for a truly foreign GPU.
        with pytest.raises(ValueError, match="must be in learner_gpus"):
            with pytest.warns(UserWarning, match="not in rollout_gpus/learner_gpus"):
                NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                        buffer_gpu="cuda:7", envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=1024)

    def test_colocated_gpus_computed_from_overlap(self):
        node = NodeConfig(rollout_gpus=["cuda:0", "cuda:1", "cuda:2"],
                       learner_gpus=["cuda:0", "cuda:2"],
                       envs_per_rollout=4096, replay_buffer={"capacity_slots": 12288}, learner_batch_slots=2048)
        assert node.colocated_gpus == ("cuda:0", "cuda:2")

    def test_no_colocation_when_disjoint(self):
        node = NodeConfig(rollout_gpus=["cuda:0", "cuda:1"],
                       learner_gpus=["cuda:2", "cuda:3"],
                       envs_per_rollout=4096, replay_buffer={"capacity_slots": 8192}, learner_batch_slots=2048)
        assert node.colocated_gpus == ()

    def test_buffer_gpu_defaults_to_learner_gpus_zero(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:2"],
                       envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=512)
        # buffer_gpu stays None at the dataclass level; consumers default it
        # to learner_gpus[0] at use time. Validate the None default here.
        assert node.buffer_gpu is None

    def test_learner_gpu_field_removed(self):
        # Hard cut: old `learner_gpu` keyword is no longer accepted.
        with pytest.raises(TypeError, match="learner_gpu"):
            NodeConfig(rollout_gpus=["cuda:0"], learner_gpu="cuda:1",
                    envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=1024)

    def test_shard_devices_derived_from_learner_gpus(self):
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:0", "cuda:1"],
                       envs_per_rollout=4096, replay_buffer={"capacity_slots": 4096}, learner_batch_slots=2048)
        assert node.shard_devices == ["cuda:0", "cuda:1"]
        assert len(node.shard_devices) == 2

    def test_buffer_gpu_must_be_in_learner_gpus(self):
        # buffer_gpu in rollout_gpus but NOT in learner_gpus → ValueError
        with pytest.raises(ValueError, match="must be in learner_gpus"):
            NodeConfig(rollout_gpus=["cuda:0", "cuda:1"],
                    learner_gpus=["cuda:2"],
                    buffer_gpu="cuda:0",  # in rollout but not in learner
                    envs_per_rollout=4096, replay_buffer={"capacity_slots": 8192}, learner_batch_slots=4096)

    def test_buffer_gpu_in_learner_gpus_is_valid(self):
        # buffer_gpu that IS in learner_gpus should be accepted silently
        node = NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1", "cuda:2"],
                       buffer_gpu="cuda:1", envs_per_rollout=1024, replay_buffer={"capacity_slots": 1024}, learner_batch_slots=512)
        assert node.buffer_gpu == "cuda:1"

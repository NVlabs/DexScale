"""The host owns the one-hot width: a recipe's root ``num_tasks`` is bound to it on every node, and the
learner reports dex-rl's slot-indexed per-task statistics under the host's task labels."""

import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import yaml
from dex_rl.config import TrainingRunConfig
from dex_rl.config_data import config_root
from dex_rl.utils.env import EnvInfo
from neural_blocks.utils.yaml_load import load_yaml

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.utils.task_id import bind_num_tasks, relabel_task_metrics, slot_labels

REACH, GRASP = "Task-Reach", "Task-Grasp"


def test_bind_sets_a_spelled_root_num_tasks_and_leaves_a_recipe_without_it_alone():
    recipe = {"num_tasks": 32, "task_key": "task_code", "algo_cfg": {}}
    assert bind_num_tasks(recipe, 6, []) is True
    assert recipe["num_tasks"] == 6
    plain = {"algo_cfg": {}}
    assert bind_num_tasks(plain, 6, []) is False
    assert "num_tasks" not in plain
    # single-task launch (no width) binds nothing
    assert bind_num_tasks({"num_tasks": 32}, None, []) is False


def test_bind_refuses_an_operator_token_that_disagrees_with_the_host():
    with pytest.raises(ValueError, match="disagrees with the host's one-hot width 6"):
        bind_num_tasks({"num_tasks": 32}, 6, ["algo_cfg.lr=1e-4", "num_tasks=32"])
    recipe = {"num_tasks": 32}
    assert bind_num_tasks(recipe, 6, ["num_tasks=6"]) is True and recipe["num_tasks"] == 6


@pytest.mark.parametrize("host", ["rollout", "learner"])
@pytest.mark.parametrize("overrides", [[], ["num_tasks=6"], ["num_tasks=32"]])
def test_host_config_load_binds_task_width_before_resolving_interpolations(
    host: str, overrides: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    recipe = load_yaml(config_root() / "ant" / "dex_rl_ppo_cfg.yaml")
    recipe["num_tasks"] = 32
    recipe["policy"]["obs_specs"]["task_code"] = {"shape": ["${num_tasks}"], "dtype": "float32"}
    recipe["algo_cfg"]["task"] = {"index_key": "task_code", "num_tasks": "${num_tasks}"}
    recipe["policy"]["graph"]["task_slice"] = {
        "type": "SapgSliceBlock", "start": "${eval:'-${num_tasks}'}",
        "inputs": {"x": "obs"}, "outputs": {"embedding": "task_embedding"},
    }
    recipe["policy"]["graph"]["action_head"]["num_sigma_blocks"] = "${eval:'3 * ${num_tasks}'}"
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    monkeypatch.setitem(gym.registry, REACH, gym.envs.registration.EnvSpec(
        REACH, kwargs={"dex_rl_entry_point_cfg": f"dex_scale:{path}"},
    ))
    config = {
        "task": REACH, "algorithm": "ppo", "config": str(path), "max_num_tasks": 6,
        "device": "cpu", "policy_device": "cpu", "config_overrides": overrides,
    }

    def load() -> dict:
        if host == "rollout":
            return DexRLRollout(config)._load_task_config()
        learner = DexRLLearner(config)
        learner.algorithm_config = learner.load_algorithm_config()
        learner._apply_config_overrides()
        return learner.algorithm_config

    if overrides == ["num_tasks=32"]:
        with pytest.raises(ValueError, match="disagrees with the host's one-hot width 6"):
            load()
        return
    resolved = load()
    assert resolved["num_tasks"] == 6
    exp = TrainingRunConfig.from_dex_rl_cfg(
        resolved, task_id=REACH, algorithm="ppo", num_envs=2, device="cpu",
    ).set_env_info(EnvInfo(
        obs_dim=36, action_dim=8, obs_groups={"obs": ["obs", "task_code"]},
        obs_space_shapes={"obs": (36,), "task_code": (6,)},
    )).resolve_env_info()
    assert exp.policy["obs_specs"]["task_code"]["shape"] == [6]
    assert exp.algo_cfg["task"]["num_tasks"] == 6
    assert exp.policy["graph"]["task_slice"]["start"] == -6
    assert exp.policy["graph"]["action_head"]["num_sigma_blocks"] == 18


def test_slot_labels_name_declared_slots_and_reserve_the_rest():
    assert slot_labels({REACH: 0, GRASP: 2}, 4) == {0: REACH, 1: "task_1", 2: GRASP, 3: "task_3"}
    assert slot_labels(None, None) == {}


@pytest.mark.parametrize("predeclared", [False, True])
def test_learner_metric_names_remain_stable_when_a_reserved_task_starts(predeclared):
    initial_map = {REACH: 0, **({GRASP: 1} if predeclared else {})}
    learner = DexRLLearner({"task": REACH, "task_index_map": initial_map, "max_num_tasks": 2, "device": "cpu"})
    label = GRASP if predeclared else "task_1"
    metrics = {"Info/task/1/return": 2.0, "Info/task_frac_1": 0.5}
    expected = {f"Info/{label}/learner/return": 2.0, f"Info/{label}/learner/task_frac": 0.5}
    assert learner._task_metrics(metrics) == expected
    # Even an updated identity map cannot change this allocation's reporting schema.
    initial_map[GRASP] = 1
    assert learner._task_metrics(metrics) == expected


def test_relabel_moves_slot_metrics_under_the_tasks_learner_segment_and_keeps_the_rest():
    labels = slot_labels({REACH: 0, GRASP: 1}, 3)
    metrics = {
        "Info/task/0/return": 1.0,
        "Info/task/1/kl": 0.1,
        "Info/task/2/clip_frac": 0.2,
        "Info/task_frac_0": 0.5,
        "Info/task_frac_1": 0.5,
        "Train/lr": 3e-4,
        "Info/task_emb/u_norm/mean": 2.0,
    }
    out = relabel_task_metrics(metrics, labels)
    assert out == {
        f"Info/{REACH}/learner/return": 1.0,
        f"Info/{GRASP}/learner/kl": 0.1,
        "Info/task_2/learner/clip_frac": 0.2,
        f"Info/{REACH}/learner/task_frac": 0.5,
        f"Info/{GRASP}/learner/task_frac": 0.5,
        "Train/lr": 3e-4,
        "Info/task_emb/u_norm/mean": 2.0,
    }
    assert relabel_task_metrics(metrics, {}) is metrics


def test_relabeled_keys_cannot_collide_with_a_collectors_per_task_report():
    """A collector field named like a dex-rl per-task statistic lands beside it, not over it."""
    labels = slot_labels({REACH: 0}, 1)
    algo = relabel_task_metrics({"Info/task/0/return": 1.0}, labels)
    collectors = {f"Info/{REACH}/return": 7.0}
    merged = {**algo, **collectors}
    assert merged == {f"Info/{REACH}/learner/return": 1.0, f"Info/{REACH}/return": 7.0}


def test_learner_manager_forwards_the_width_beside_the_slot_map():
    """``_build_learner_args`` is the one argv builder torchrun and direct launches share."""
    attrs = dict(
        buffer_name="buf",
        capacity_slots=16,
        checkpoint=None,
        config_file=None,
        elastic_connection=None,
        wandb_run_id=None,
        resume_own_run=False,
        envs_per_rollout=8,
        experiment_name="exp",
        frozen_policy_publish="blocking",
        frozen_publish_drain_s=5.0,
        hooks_json=None,
        asset_trees_json=None,
        learner_batch_slots=8,
        learner_config=None,
        learner_config_digest=None,
        learner_gpus=["cuda:0"],
        learner_inference_policy="live",
        learner_name="dex_rl",
        learner_ready_timeout=0,
        logdir="/tmp/x",
        metadata_lock_timeout_s=None,
        p2p_backpressure_timeout=0.5,
        p2p_queue_size=4,
        replay_buffer=None,
        run_name="run",
        seed=1,
        setup_script=None,
        shard_layout=None,
        stale_timeout=None,
        startup_timeout=900,
        task=REACH,
        task_args=None,
        wandb_entity=None,
        wandb_group=None,
        wandb_name=None,
        wandb_notes=None,
        wandb_project=None,
        wandb_tags=[],
        task_index_map={REACH: 0, GRASP: 1},
        max_num_tasks=4,
    )
    manager = SimpleNamespace(**attrs)
    args = LearnerManager._build_learner_args(manager)
    assert json.loads(args[args.index("--task_index_map") + 1]) == {REACH: 0, GRASP: 1}
    assert args[args.index("--max_num_tasks") + 1] == "4"
    manager.max_num_tasks = None
    assert "--max_num_tasks" not in LearnerManager._build_learner_args(manager)

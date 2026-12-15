"""dex recipes supply an experiment's task_args and asset trees through dextrah's own parser."""

import runpy
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("dextrah")
# A dex checkout without the recipe parser fails here instead of skipping.
from dextrah.training.launch import REPO_ROOT, load_recipe
from dextrah.training.stage_source import HOST_OWNED_FLAGS

from dex_scale.integrations.dex import fabrics_tree_roots, recipe_asset_roots, recipe_task_args
from dex_scale.integrations.dex.recipes import _RUN_VARIANT_FLAGS

CHAIN = "configs/train/insertion/kuka_allegro_insertion_posttrain_fmb.yaml"
ROOT = Path(__file__).resolve().parents[1]
RECIPE_BACKED = sorted(
    str(path.relative_to(ROOT))
    for folder in ("experiments/configs",)
    for path in (ROOT / folder).glob("*.py")
    if "recipe_task_args" in path.read_text()
)


@pytest.fixture
def recipe(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text(
        textwrap.dedent("""\
        task: Test-Task
        algorithm: dagger
        distill_modality: vision
        teacher_ckpt: ???
        config_path: test_agent.yaml
        num_envs: 64
        seed: 123
        experiment_name: recipe_identity
        wandb_project: recipe_project
        hydra_args:
          rollout_horizon: 2
          algo_cfg.minibatch_size: 128
          env.enabled: false
          env.scales: [1.0, 2.5]
        """)
    )
    return path


def test_a_recipe_supplies_its_algorithm_settings_and_overrides_win(recipe):
    assert recipe_task_args(str(recipe), {"teacher_ckpt": "/t.pth", "algo_cfg.minibatch_size": 96, "env.x": True}) == {
        "algorithm": "dagger",
        "distill_modality": "vision",
        "teacher_ckpt": "/t.pth",
        "rollout_horizon": 2,
        "algo_cfg.minibatch_size": 96,
        "env.enabled": False,
        "env.scales": [1.0, 2.5],
        "env.x": True,
    }


@pytest.mark.parametrize("overrides", [{}, {"teacher_ckpt": None}, {"teacher_ckpt": ""}])
def test_a_required_recipe_value_must_be_stated(recipe, overrides):
    with pytest.raises(ValueError, match=r"state \['teacher_ckpt'\] in the overrides"):
        recipe_task_args(str(recipe), overrides)


@pytest.mark.parametrize("setting", ["task", "num_envs", *HOST_OWNED_FLAGS])
def test_the_experiments_own_settings_are_not_task_args(recipe, setting):
    with pytest.raises(ValueError, match=rf"state \['{setting}'\] on the experiment"):
        recipe_task_args(str(recipe), {"teacher_ckpt": "/t.pth", setting: 1})


def test_the_agent_yaml_is_the_tasks_registered_one_not_a_task_arg(recipe):
    with pytest.raises(ValueError, match="config_path is not a task_arg; dex-scale builds the task's registered"):
        recipe_task_args(str(recipe), {"teacher_ckpt": "/t.pth", "config_path": "other.yaml"})


@pytest.mark.parametrize(
    "line, match",
    [
        ("retries: 3", r"\['retries'\] have no task_args equivalent"),
        ("hydra_args:\n  pbt.num_policies: 4", "pbt"),
        ("mounts:\n  - swift://host/data/:dex/data", "mounts .* are job data"),
    ],
)
def test_recipe_settings_task_args_cannot_carry_are_refused(recipe, line, match):
    recipe.write_text(recipe.read_text() + f"\n{line}\n")
    with pytest.raises(ValueError, match=match):
        recipe_task_args(str(recipe), {"teacher_ckpt": "/t.pth"})


def test_a_stage_chain_needs_dextrahs_launcher():
    with pytest.raises(Exception, match="stages: recipe has no single command"):
        recipe_task_args(CHAIN, {"teacher_ckpt": "/t.pth"})


def test_run_variant_flags_are_the_keys_dex_rl_reads():
    from dex_rl.algos.registry import all_variant_keys

    assert set(_RUN_VARIANT_FLAGS) == {"algorithm"} | set(all_variant_keys())


def test_recipe_asset_roots_preserve_the_declared_versions(recipe):
    first = "hf://datasets/example/assets@" + "a" * 40 + "/objects/test_objects/v1"
    second = "hf://datasets/example/assets@" + "b" * 40 + "/textures/test_textures/v2"
    assert recipe_asset_roots(str(recipe)) == {}
    recipe.write_text(recipe.read_text() + f"\nassets:\n  test_objects: {first}\n  test_textures: {second}\n")
    assert recipe_asset_roots(str(recipe)) == {"test_objects": first, "test_textures": second}


def test_fabrics_roots_select_requested_table_entries_and_refuse_unknown_trees(monkeypatch):
    from dextrah.assets import trees

    root = "hf://datasets/example/assets@" + "a" * 40 + "/robots/kuka_allegro/v1"
    pins = {"kuka_allegro": root}
    monkeypatch.setattr(trees, "robot_tree_pins", lambda: pins)
    assert fabrics_tree_roots("kuka_allegro") == {"kuka_allegro": root}
    assert fabrics_tree_roots() == {}
    with pytest.raises(ValueError, match=r"pins no \['scene_objects'\]"):
        fabrics_tree_roots("kuka_allegro", "scene_objects")


@pytest.mark.parametrize("config", RECIPE_BACKED)
def test_a_recipe_backed_config_matches_its_registered_task(config):
    """Each config runs its recipe's task on the recipe's agent YAML and binds exactly the trees they declare.

    dex-scale builds the task's registered agent YAML and binds only ExperimentConfig.asset_trees, so a
    recipe naming another YAML, or a declared tree the config leaves out, would fail or train wrongly.
    """
    pytest.importorskip("isaaclab")
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg, resolve_dex_rl_entry_point
    from dextrah.assets.trees import run_trees

    runpy.run_path(str(ROOT / "scripts/workflows/register_dex_tasks.py"))
    namespace = runpy.run_path(str(ROOT / config))
    recipes = [value for value in namespace.values() if isinstance(value, str) and value.endswith(".yaml")]
    assert len(recipes) == 1, config
    stage = load_recipe(recipes[0]).single_stage
    experiment = namespace["config"]
    task = stage.cli_args["task"]
    assert experiment.tasks == [task], config
    algorithm = experiment.task_args.get("algorithm", "ppo")
    registered = resolve_dex_rl_entry_point(task, algorithm, experiment.task_args.get("distill_modality", "vision"))
    assert Path(registered).resolve() == (REPO_ROOT / stage.cli_args["config_path"]).resolve(), config
    agent_cfg = load_dex_rl_cfg(config_path=registered, algorithm=algorithm)
    assert set(experiment.asset_trees) == set(run_trees(task, agent_cfg)), config

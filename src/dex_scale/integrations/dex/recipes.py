"""``task_args`` and asset trees from a dex training recipe.

A dex recipe (``configs/train/<task>/<name>.yaml``) states a stage's
algorithm settings, environment overrides and the asset trees it pins. An experiment takes
those as its ``task_args`` base and ``asset_trees``, and states only what it changes::

    TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

    asset_trees={**recipe_asset_roots(TEACHER), **fabrics_tree_roots("kuka_allegro", "fabrics_objects")},
    task_args=recipe_task_args(TEACHER, {"algo_cfg.num_epochs": 1}),

The experiment still states its own ``tasks``, ``envs_per_rollout``, seed and W&B identity.
A recipe never names the trees fabrics-sim pins (a robot's models, the fabric world's
primitives); the experiment names the ones its task reads with :func:`fabrics_tree_roots`. The
recipe is read with dextrah's parser (``launch.load_recipe``), which imports no torch, dex-rl or
simulator code, so loading an experiment stays light on the CLI host.
"""

from __future__ import annotations

from collections.abc import Mapping

#: Recipe flags that select the run's algorithm variant; dex-rl reads them from ``task_args``.
_RUN_VARIANT_FLAGS = ("algorithm", "distill_modality", "teacher_ckpt", "init_policy_ckpt")
#: Recipe flags the experiment states itself (tasks, env count, seed, run identity).
_EXPERIMENT_FLAGS = ("task", "num_envs", "seed", "wandb_project", "wandb_tags", "experiment_name")
#: dex-scale builds the task's registered agent YAML. This helper does not compare it with
#: config_path; tests/test_dextrah_recipes.py checks that agreement for the shipped configs.
_AGENT_YAML_FLAG = "config_path"


def recipe_task_args(recipe: str, overrides: Mapping[str, object] | None = None) -> dict[str, object]:
    """The recipe's run variants and hydra overrides, then ``overrides`` on top.

    Args:
        recipe: A single-stage recipe under dex's ``configs/train/``,
            relative to the dex checkout importable where the experiment is loaded.
        overrides: ``task_args`` entries that replace the recipe's. A value the recipe leaves
            ``???`` (such as ``teacher_ckpt``) must be stated here.

    The recipe's ``config_path`` is not forwarded. Callers must use a recipe whose agent YAML
    matches the registered task; the shipped recipe-backed configs are checked in tests.

    Raises:
        ValueError: the recipe sets a flag this mapping does not know, needs mounts or
            population-based training, ``overrides`` names a setting the experiment states itself
            or the agent YAML, or a required value is left unstated.
    """
    from dextrah.training.launch import load_recipe
    from dextrah.training.required_values import REQUIRED_MARKER
    from dextrah.training.stage_source import HOST_OWNED_FLAGS

    loaded = load_recipe(recipe)
    stage = loaded.single_stage
    stated_elsewhere = sorted(set(overrides or {}) & {*_EXPERIMENT_FLAGS, *HOST_OWNED_FLAGS})
    if stated_elsewhere:
        raise ValueError(f"{recipe}: state {stated_elsewhere} on the experiment, not in task_args")
    if _AGENT_YAML_FLAG in (overrides or {}):
        raise ValueError(
            f"{recipe}: {_AGENT_YAML_FLAG} is not a task_arg; dex-scale builds the task's registered agent YAML"
        )
    unknown = sorted(set(stage.cli_args) - {*_RUN_VARIANT_FLAGS, *_EXPERIMENT_FLAGS, _AGENT_YAML_FLAG})
    if unknown:
        raise ValueError(f"{recipe}: recipe flags {unknown} have no task_args equivalent")
    if loaded.mounts:
        raise ValueError(
            f"{recipe}: mounts {loaded.mounts} are job data; provision them as the experiment's "
            "osmo_datasets or Dep datasets"
        )
    population = sorted(key for key in stage.hydra_args if key.startswith("pbt."))
    if population:
        raise ValueError(f"{recipe}: {population} need dextrah's own launcher (population-based training)")
    args = {flag: stage.cli_args[flag] for flag in _RUN_VARIANT_FLAGS if flag in stage.cli_args}
    args.update(stage.hydra_args)
    required = [key for key, value in args.items() if value == REQUIRED_MARKER]
    args.update(overrides or {})
    missing = sorted(key for key in required if args[key] in (REQUIRED_MARKER, None, ""))
    if missing:
        raise ValueError(f"{recipe}: state {missing} in the overrides")
    return args


def recipe_asset_roots(recipe: str) -> dict[str, str]:
    """The asset trees the recipe pins (tree name -> commit-pinned folder); none without ``assets:``."""
    from dextrah.training.launch import load_recipe

    return dict(load_recipe(recipe).single_stage.assets)


def fabrics_tree_roots(*trees: str) -> dict[str, str]:
    """The roots fabrics-sim's tree table pins for ``trees`` (tree name -> commit-pinned folder).

    A recipe never restates these; the experiment names the ones its task reads.

    Raises:
        ValueError: fabrics-sim's table pins no tree of that name.
    """
    from dextrah.assets.trees import fabrics_tree_pins

    pins = fabrics_tree_pins(trees)
    if unpinned := sorted(set(trees) - pins.keys()):
        raise ValueError(f"fabrics-sim's tree table pins no {unpinned}")
    return pins

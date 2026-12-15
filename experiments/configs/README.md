# Experiment recipes

The Dex recipes use the `dex`, `dex-rl` and `fabrics-sim` checkouts on
`release/1.0.0`. `scripts/workflows/register_dex_tasks.py` registers their task
IDs. Isaac Lab recipes use the tasks provided by the installed Isaac Lab runtime.

The Ant, Cartpole and Shadow Hand configs train Isaac Lab core tasks and need no setup script.

Legacy `dextrah_lab` FMB, tube-insertion and depth recipes are no longer shipped.
The Dex program-task recipes below are separate training configurations, not drop-in
replacements for those legacy tasks.

The `dex.py`, `dex_*`, `dextrah_async_vanilla_ppo` and `dextrah_kuka_allegro_{cotrain,newton}*`
configs take their `task_args` from dex's own training recipes
(`configs/train/*/*.yaml` in that repo, distinct from these dex-scale experiment
recipes) with `recipe_task_args(recipe, {...})`, and state only what they change; their
`asset_trees` are the recipe's pins (`recipe_asset_roots(recipe)`) plus the trees fabrics-sim pins
for the robot's models and the fabric world's primitives (`fabrics_tree_roots("kuka_allegro",
"fabrics_objects")`). Their tasks and env counts stay
explicit (see AGENTS.md, "dex recipes" and "Commit-pinned asset trees").

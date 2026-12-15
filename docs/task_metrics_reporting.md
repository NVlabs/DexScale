# Current task metric names

Multi-task dex-rl launches report scalar metrics as `Info/<configured task name>/<metric>`
(for example, `Info/newton_task/adr_num_increments`). Internal storage columns and
denominators remain indexed by `task_N`; aggregation semantics are unchanged.
The orchestrator sends the initial task-name mapping to every collector. Names must
be nonempty, contain no `/`, and not collide with unnamed reserved `task_N` labels.
Standalone rollouts without `--task_index_map` retain indexed report names.

Metric names are fixed at initial submission. Tasks added into previously unnamed
reserved slots during a run retain `Info/task_N/...` until a new launch includes
them in its initial mapping. Existing W&B history is unchanged; dashboards and
task-specific checkpoint metric references must use the new names for new runs.
This applies to both collector reports and learner statistics under
`Info/task_N/learner/...`. Declare future tasks in `ExperimentConfig.task_slots`
at launch if their metrics need task names when their collectors are added later.

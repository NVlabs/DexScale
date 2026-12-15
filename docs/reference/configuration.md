# Experiment configuration reference

Generated from `src/dex_scale/cluster/config.py` by
`scripts/docs/gen_config_reference.py`. Do not edit the field tables by hand.
Types and defaults describe the Python configuration surface; construction and
algorithm binding apply additional validation.

Read [Configure an experiment](../guides/configuration.md) for ownership,
override precedence and worked examples. `NodeConfig.replay_buffer` is a mapping;
its [mechanism keys](../replay_buffer.md#configuration) are validated separately.
Algorithm-specific `task_args` belong to the resolved DexRL task configuration.

`learner="dex_rl"` and `rollout="dex_rl"` select the two implementations
independently. `agent` is no longer accepted by `ExperimentConfig`.

`required` means no Python default. `factory: ...` identifies a value computed
when the configuration is constructed. Mutable defaults in Pydantic models are
handled by Pydantic. Derived dataclass fields are omitted from these input tables.


## ExperimentConfig

[Source](../../src/dex_scale/cluster/config.py#L680).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | `required` | Experiment name used for logging and identification. |
| `tasks` | `list[str]` | `required` | Isaac Lab task name(s). Single entry for single-task, multiple for multi-task. For multi-task, tasks are assigned to rollout workers round-robin. The first task is used by the learner for config loading. |
| `learner` | `str` | `'dex_rl'` | Registered learner implementation (e.g. dex_rl). |
| `rollout` | `str` | `'dex_rl'` | Registered rollout implementation; selected independently of the learner. |
| `runner` | `Optional[str]` | `None` | Orchestrator entry point, as a dotted module name started with `python -m` on the server (or a script path on the server's disk). Auto-detected if None: one task slot → `dex_scale.runners.single_task_orchestrator`, several tasks or reserved slots (`max_num_tasks`) → `dex_scale.runners.multi_task_orchestrator`. |
| `seed` | `int` | `42` | Random seed (-1 for random). |
| `master_port` | `int` | `0` | Job rendezvous port; 0 selects an available port on the master node. |
| `startup_timeout` | `float` | `STARTUP_TIMEOUT_S` | Node-local seconds the orchestrator + learner + rollout wait during startup for env-info exchange, learner-buffer ready, and policy metadata sync. Bump this for tasks with long Isaac Sim warmup (asset baking, large scenes, etc.). Same default as the runners' `--startup_timeout` (`dex_scale.utils.startup_budgets`). |
| `learner_ready_timeout` | `float` | `LEARNER_READY_TIMEOUT_S` | Fleet startup barrier deadline (s), multi-node under torchrun: every learner rank publishes readiness once its node's rollouts have written env_info and waits, on the elastic agent's store, until ALL ranks have, before the first torch collective. Covers env-build skew between nodes. With one node there is nobody to wait for: the runners forward this value unchanged and `BaseOrchestrator` (from `--distributed` / `world_size`) turns it off. 0 disables (each node joins the process group as soon as its own rollouts are up). Override with `--set learner_ready_timeout=...`. |
| `rdzv_timeout` | `float` | `RDZV_TIMEOUT_S` | torchrun c10d rendezvous JOIN window (s): every node's learner process must join before it expires. Covers pod-boot / launch-loop skew only (learners start before any env build). Override with `--set rdzv_timeout=...`. |
| `pg_timeout` | `float` | `PG_TIMEOUT_S` | torch process-group timeout (s) for `init_process_group` and the NCCL watchdog. With the barrier on every rank reaches `init_process_group` together, so this only has to cover the collective itself and real hangs. Reaches the learner as DEXRL_PG_TIMEOUT_S (`setdefault`: an operator-set value wins); today the base learner's `init_process_group` reads it, dex-rl's `DistributedContext.from_env` does not read it yet. |
| `lifecycle` | `Literal['persistent', 'clean']` | `'persistent'` | persistent: Isaac Sim stays alive after run, git ops skipped on re-launch. clean: full teardown before and after. |
| `deps_root` | `str` | `factory: _default_deps_root` | Root directory for deps. Dep paths are resolved as `deps_root/dep.path` (Python's `os.path.join` handles absolute Dep paths correctly, so a Dep with `path="/abs/path"` bypasses this entirely). |
| `node_selection` | `Optional[NodeSelectionMatch]` | `None` | Auto-select nodes matching criteria. If None, servers must be passed via CLI --servers. |
| `deps` | `list[Dep]` | `[]` | Git dependencies to install on each node. |
| `osmo_datasets` | `list[OsmoDataset]` | `[]` | OSMO datasets that aren't tied to a specific Dep — e.g. shared task assets used by multiple experiments. For dep-specific datasets, attach a `DepDataset` to the relevant `Dep` instead (refactor-safe relative paths). |
| `asset_trees` | `dict[str, str]` | `{}` | Commit-pinned asset trees the run reads: tree name -> pinned root (`hf://datasets/<org>/<repo>@<40-hex>/<folder>`) covering every task the run hosts and its agent config; `dex_scale rollout add --asset_trees` adds a later task's trees, and a name keeps one root for the run. Nonempty mappings require Dex for checkpoint pins, even for generic environments. `dex_scale launch` fetches each on every server; the rollouts, learner and evaluator prepare them before building an env or a policy (fetching a tree their host lacks), `asset-tree://<tree>/<path>` values in the agent config resolve to the prepared files, and learner checkpoints record the prepared pins (see `dex_scale.utils.asset_trees`). |
| `rollout_setup_scripts` | `list[str]` | `[]` | Scripts to run on rollout workers before training (e.g. register tasks). Passed as --rollout_setup_script to the orchestrator. |
| `learner_setup_scripts` | `list[str]` | `[]` | Scripts to run on the learner before training (e.g. register networks). Passed as --learner_setup_script. Use for framework-specific initialization. |
| `checkpoint` | `str \| None` | `None` | Learner checkpoint to restore before training (full algorithm state). Either a path that exists on every learner rank, or a W&B artifact file `wandb-artifact://<entity>/<project>/<artifact>:<alias>/<path/inside>` that each rank downloads into `<deps_root>/wandb_artifacts` first. Passed as --checkpoint to the orchestrator. |
| `per_node` | `Union[NodeConfig, list[NodeConfig]]` | `required` | Per-node GPU and environment layout. Single NodeConfig: same layout for all servers. List of NodeConfig: one per server (must match --servers count). |
| `task_args` | `dict[str, object]` | `{}` | Training overrides passed to the orchestrator as Hydra-style args. Keys like "env.use_camera" become "env.use_camera=True". |
| `per_task_args` | `dict[str, dict[str, object]]` | `{}` | Per-task overrides for multi-task training. Outer key is task name. |
| `max_num_tasks` | `int \| None` | `None` | One-hot size of the orchestrator's task id (`task_id` obs key). `None` = the number of distinct tasks (or the highest declared slot + 1 with `task_slots`). Set it above that count to add tasks to a running learner later; setting it at all selects the multi-task orchestrator even for one task. |
| `task_slots` | `dict[str, int] \| None` | `None` | Declared task -> one-hot slot map, the checkpoint's task ABI. Every node and every later-added collector uses these slots; `rollout add` refuses a task outside the map. With `None`, multi-node runs share slots numbered by first appearance in `tasks`. Single-node runs number their collectors' tasks (`NodeConfig.tasks` when set) and may admit new tasks into the reserved `max_num_tasks` width. |
| `teacher_obs_stats` | `dict[str, ObsStatChoice] \| None` | `None` | The learner's choice, per student channel, of where a co-trained student's normalizer statistics come from when its collectors' `teacher_obs_slices` differ: `"teacher"` takes the one teacher span the collectors that report a span agree on, `"own"` keeps the student's own statistics. A declared channel uses its choice even when every collector agrees. `None` declares nothing, and collectors that disagree on a channel are refused at learner construction (see `dex_scale.utils.surgery_metadata`). |
| `hooks` | `list[HookSpec]` | `[]` |  |
| `evaluation` | `Optional[EvaluationConfig]` | `None` | Agent-lifecycle hooks (see `dex_scale.lifecycle`). |
| `wandb` | `Optional[WandbConfig]` | `None` | W&B configuration. None disables W&B. |
| `osmo_config` | `str` | `'scripts/osmo/osmo_dex_servers.json'` | Path to OSMO server registry JSON. |

## NodeConfig

[Source](../../src/dex_scale/cluster/config.py#L277).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `rollout_gpus` | `list[str]` | `required` | GPU devices for rollout workers (e.g. ["cuda:0", "cuda:1", "cuda:2"]). |
| `learner_gpus` | `list[str]` | `required` | GPU devices for learner DDP ranks (e.g. ["cuda:3", "cuda:4"]). |
| `envs_per_rollout` | `int` | `required` | Environments per rollout worker. |
| `replay_buffer` | `dict` | `required` | The replay buffer, in units the experiment already knows: |
| `learner_batch_slots` | `int \| None` | `None` | Slots each learner rank consumes per iteration (one slot = one env horizon): required for a whole-horizon (slot-granular) algorithm, forbidden for a per-draw one, which sets `algo_cfg.replay.min_complete_slots` instead — validated where the algorithm's granularity is known, at learner start. |
| `elastic` | `bool` | `False` | Allow persistent membership changes; learner_gpus is the initial placement. |
| `buffer_gpu` | `Optional[str]` | `None` | Optional GPU override for replay buffer (defaults to learner_gpus[0] at use time). |
| `rollout_policy_sync_strategy` | `Literal['auto', 'alias', 'copy']` | `'auto'` | *How* the rollout receives the learner's weights (transport). See docs/policy_sharing.md. |
| `learner_inference_policy` | `Literal['shared', 'frozen']` | `'shared'` | *Which* weights the rollout reads. See docs/policy_sharing.md. |
| `frozen_policy_publish` | `Literal['best_effort', 'blocking']` | `'best_effort'` | Frozen-snapshot publish discipline (`learner_inference_policy="frozen"` only). See docs/policy_sharing.md. "best_effort" (default): at publish the learner try-locks the frozen buffer; if a rollout is mid-read it skips publication and keeps training. "blocking" waits up to `frozen_publish_drain_s` for readers to drain before publishing, which can delay the learner loop; past that bound it skips like best_effort. Both modes wait for successful GPU snapshot copies; neither guarantees that every rollout consumes every published version. |
| `frozen_publish_drain_s` | `float` | `5.0` | Seconds a "blocking" publish waits for snapshot readers to drain before it skips. A reader still inside its guard this long died there (the count is not robust to a rollout dying mid-copy), so waiting longer stalls every publish. |
| `reload_modules` | `list[str]` | `factory: list` | Explicit task modules to reload before each submitted rollout starts. |
| `rollout_stage` | `Literal['fresh', 'reuse']` | `'fresh'` | How the incoming rollout starts. "fresh" (default) replaces the retained SimulationContext and USD stage before starting. "reuse" adopts a compatible context and stage, rebuilding environment objects; a cold worker or an incompatible build starts fresh. Both modes retain the successful rollout's simulation, stage and timeline while the worker waits for the next script. |
| `p2p_queue_size` | `int` | `100` | Depth of the cross-GPU P2P copy queue — the communication channel between the sim (rollout) GPU and the replay-buffer (learner) GPU. The writer's copy process drains this queue; a deeper queue absorbs more in-flight copies before the writer has to wait. Default 100 is ample; raise it only if the P2P status line shows the queue pinned near full with rising Blocked/Dropped (writer outrunning the copy process, e.g. large image obs at high env counts). |
| `p2p_backpressure_timeout` | `float` | `0.001` | Seconds a writer waits for space in a full P2P copy queue before the write fails. The write raises rather than publishing a horizon with rows that were never written, so the rollout script exits and its claim is abandoned. Raise this (or p2p_queue_size) only when the P2P status line shows the queue pinned near full. |
| `physics` | `str \| dict[str, str] \| None` | `None` | Physics preset applied at environment construction; the task must declare it. A string selects it for every rollout on this node; a dict keyed by the pool slot `"<gpu>:<worker_index>"` selects per rollout. Unlisted slots and `None` keep the task's own physics configuration. Every listed slot must belong to a discovered worker used by the run. `dex_scale launch --physics` overrides this field on every node after `--set`. Worker startup does not select physics. |
| `camera_renderer` | `str \| dict[str, str] \| None` | `None` | Camera-sensor renderer selected at environment construction, in the same string/slot-map forms as `physics`. Names match Isaac Lab: `rtx`, `isaacsim_rtx` and `newton_renderer`. Unlisted slots and `None` keep the task's own renderer. `dex_scale launch --enable_cameras NAME` overrides this field on every node after `--set`. RTX needs a worker started with bare `dex_scale serve --enable_cameras` or a Kit viewport; Newton camera rendering does not. The knob is `camera_renderer`, not `renderer`: Isaac Lab's `AppLauncher` forwards a CLI key of that name to Kit as the RTX render mode. |
| `tasks` | `list[str] \| None` | `None` | Multi-task: the task each collector GPU runs, aligned with `rollout_gpus`. `None` = the experiment's `tasks` list cycled over this node's collectors (the orchestrator default). |

## EvaluationConfig

[Source](../../src/dex_scale/cluster/config.py#L590).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `every_checkpoints` | `int` | `1` |  |
| `num_envs` | `int` | `64` |  |
| `num_episodes` | `int` | `64` |  |
| `gpu` | `Optional[str]` | `None` |  |
| `video_source` | `Optional[str]` | `None` |  |
| `video_length` | `int` | `200` |  |
| `success_key` | `Optional[str]` | `None` |  |
| `wandb` | `bool` | `True` |  |
| `recorder` | `bool` | `False` |  |
| `recorder_envs` | `int` | `4` |  |
| `recorder_every_versions` | `int` | `100` |  |
| `recorder_video_source` | `Optional[str]` | `None` |  |
| `recorder_video_length` | `int` | `300` |  |

## WandbConfig

[Source](../../src/dex_scale/cluster/config.py#L629).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `project` | `str` | `required` |  |
| `entity` | `str` | `required` |  |
| `name` | `Optional[str]` | `None` |  |
| `description` | `Optional[str]` | `None` |  |
| `tags` | `list[str]` | `[]` |  |
| `group` | `Optional[str]` | `None` |  |
| `run_id` | `Optional[str]` | `None` |  |
| `resume_own_run` | `bool` | `False` |  |
| `checkpoint_artifact` | `bool` | `False` |  |
| `checkpoint_artifact_freq` | `str` | `'best'` |  |
| `video_log` | `bool` | `False` |  |
| `video_freq` | `int` | `5000` |  |
| `video_resolution` | `tuple[int, int]` | `(256, 256)` |  |

## Dep

[Source](../../src/dex_scale/cluster/config.py#L213).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `path` | `str` | `required` | Repo directory name (e.g. 'dex'). Resolved against deps_root. |
| `repo` | `str` | `''` | Short repo name or full URL for cloning (optional). |
| `branch` | `str` | `'main'` | Git branch to check out when no immutable commit is pinned. |
| `commit` | `str \| None` | `None` | Full commit SHA; checked out detached, independent of branch movement. |
| `osmo_datasets` | `list[DepDataset]` | `[]` | OSMO datasets needed by this dep. Each becomes an `osmo data download` + `ln -sfn` step at setup time. Symlinks are anchored to this Dep's resolved path. |

## DepDataset

[Source](../../src/dex_scale/cluster/config.py#L149).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | `required` | Local dataset directory name. |
| `uri` | `str` | `required` | Required storage URI — see `OsmoDataset.uri`. |
| `symlink_relative` | `str` | `required` | Symlink target relative to the parent Dep's resolved path, without `..` components. Combined with `<deps_root>/<dep.path>` to form the absolute symlink_to path. |
| `symlink_subpath` | `Optional[str]` | `None` | Sub-path inside the downloaded dataset — see `OsmoDataset.symlink_subpath`. |
| `target` | `Optional[str]` | `None` | Absolute parent directory for the download. When `None` (default), inherits the parent `ExperimentConfig`'s `deps_root` — i.e. the dataset lands alongside the dep on disk. Override only when you need the data to live somewhere else (e.g. a separate SSD for large assets). |

## OsmoDataset

[Source](../../src/dex_scale/cluster/config.py#L103).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | `required` | Local dataset directory name, e.g. `"my-dataset"`. |
| `uri` | `str` | `required` | Required storage URI for OSMO 6.4, e.g. `s3://bucket/data/`. Service-side dataset names are not resolved by this CLI. |
| `target` | `Optional[str]` | `None` | Absolute parent directory on the remote. The download runner creates a `<name>/` directory inside, so the dataset itself lands at `<target>/<name>/`. When `None` (default), inherits the parent `ExperimentConfig`'s `deps_root` — the dataset lands alongside the deps. Override only when you need the data to live somewhere else. |
| `symlink_to` | `Optional[str]` | `None` | Absolute path on the remote where a symlink to the downloaded asset should be created, without `..` components. `None` skips the symlink step. |
| `symlink_subpath` | `Optional[str]` | `None` | Relative sub-path without `..` inside the downloaded dataset that `symlink_to` points at (e.g. `"data"` when the dataset wraps its useful content in a `data/` sub-folder). When `None`, the symlink points at the dataset root. |

## NodeSelectionMatch

[Source](../../src/dex_scale/cluster/config.py#L266).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | `Literal['match']` | `'match'` |  |
| `task` | `str` | `required` |  |
| `total_envs` | `int` | `required` |  |
| `count` | `int` | `required` |  |
| `fallback` | `Literal['setup', 'fail']` | `'setup'` |  |

## Derived values and validation

`NodeConfig.colocated_gpus` is the intersection of rollout and learner GPUs.
`capacity_slots`, timeout fields and `buffer_args` are derived from
`replay_buffer`; do not pass them as separate constructor arguments.
`NodeConfig.total_envs` counts environments on a node; `shard_devices` lists the
learner GPU owners.

`ExperimentConfig.resolved_runner` chooses a single-task or multi-task
orchestrator when `runner` is unset. `world_size` is a node count: it follows
`node_selection.count`, then the length of a `per_node` list, otherwise one.
It is not the number of DDP learner ranks. An explicit `launch --servers` list
determines the launched node count; a shorter list uses only the first
`per_node` layouts, while more servers than layouts raises. Review both lists
together instead of relying on equal-length validation.

`deps_root`'s factory reads `DEX_SCALE_DEPS_ROOT` and otherwise
uses `/dex_ws`. CLI overrides apply after loading the authored config.

The host validates slot geometry, worker presets and mechanism keys at setup.
Checks that depend on the algorithm's granularity, TensorSpecs or resolved replay
rules finish at binding before collection. See [replay composition](../replay_buffer.md)
and [compatibility](compatibility.md) for host limits.

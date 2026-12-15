# Choose an algorithm

Use `learner="dex_rl", rollout="dex_rl"` for the shared DexRL integration, then set
`task_args["algorithm"]`. The task must register a YAML entry point for the
selected algorithm. Adding an algorithm name to the experiment does not create
a task configuration for it.

| Algorithm | Training data | Required sizing | Starting example |
| --- | --- | --- | --- |
| PPO (`ppo`) | Whole horizons, with algorithm-side returns and advantage computation | `NodeConfig.learner_batch_slots` | [First-run Ant](../../experiments/configs/ant_quickstart.py) |
| DAgger (`dagger`) | Whole horizons with teacher supervision for student learning | `learner_batch_slots`, compatible teacher and student inputs | [Distillation](../../experiments/configs/dex_distill.py) |
| SAC (`sac`) | Window draws from retained experience | `algo_cfg.batch_size` and `algo_cfg.replay.min_complete_slots` | [Ant SAC](../../experiments/configs/ant_sac.py) |
| TD3 (`td3`) | Window draws from retained experience | Same per-draw sizing contract | [Ant TD3](../../experiments/configs/ant_td3.py) |

SAC and TD3 use DexRL's off-policy implementation and its configured variants.
Targets, entropy handling, return assembly and optimizer behavior remain there.
dex-scale supplies the processes and storage.

## PPO and policy lag

Independent collection and optimization can train on data from older policies.
Policy transport and replay retention both affect that lag. Frozen sharing
provides a stable copied inference policy; it does not make collection lockstep.

PPO normally consumes whole-horizon batches. Retaining and repeatedly training
those batches requires a composition that declares staleness tolerance or bounds
replay. DexRL validates the combination. Do not assume that replacing
`FreeAfterUse` with `RecycleOldest` is an equivalent PPO experiment.

The larger [Ant config](../../experiments/configs/ant.py) sets a target-anchored
surrogate explicitly. The first-run config uses the task's PPO defaults. These
are different experiment choices, and their learning results need separate
evaluation.

## SAC and TD3 replay windows

The shipped Ant and Shadow Hand off-policy YAMLs select logical windows.
The `*_trailing.py` examples explicitly override them to trailing mode. Other
task YAMLs may differ; inspect the resolved configuration.

| Mode | What changes | Main limit |
| --- | --- | --- |
| `default` | Draws stay within one physical slot | Boundary rows can lack context and become ineligible |
| `logical` | Context follows trajectory fragments across slots without duplicating payload | One learner shard per node |
| `trailing` | The collector adds the future rows declared by the algorithm | Supported feed-forward SAC/TD3 path; delayed publication and extra storage |

Do not set `learner_batch_slots` for a window consumer. Retaining replay and a
valid intake threshold are required. Startup checks account for per-shard
placement and missing context. The [window guide](../replay_windows.md) details
recurrent eligibility, memory costs and flow-control constraints.

To inspect a short SAC run on an already prepared two-GPU runtime:

```bash
dex_scale launch experiments/configs/ant_sac.py --servers localhost:9000 \
    --set wandb=null 'task_args={"algo_cfg.num_updates":20}'
```

The shipped example uses GPU 0 for rollouts and GPU 1 for learning. Provision
the rollout worker and check its memory needs before launch. Lowering the
iteration budget does not lower replay allocation or the startup intake.

## DAgger and teacher checkpoints

The rollout wrapper produces teacher supervision while collecting student
experience. The learner trains the student through the algorithm contract;
it does not need to build inference-only teacher networks. Teacher checkpoint
references, task assets, observation groups and camera capability must agree
with the chosen distillation configuration.

Use the [distillation experiment](../../experiments/configs/dex_distill.py)
as a worked configuration, and configure your checkpoint and asset locations.
Vision and state distillation use different task YAMLs. A vision teacher/student
pipeline also needs the [camera startup configuration](physics-cameras.md).

## Models and observations

DexRL resolves policy and critic declarations after discovering environment
dimensions. Its policy configuration uses a graph of named blocks with declared
inputs and outputs. Observation groups determine which environment fields reach
the actor, critic and auxiliary components.

The algorithm declares replay data through `TensorSpec`; fields may be
per-step, per-slot boundary data, recurrent snapshots or selectively extended
trailing rows. The host allocates those declarations. Changing observation
groups or model shapes changes the storage contract and is not a learner-only
restart override.

<div id="extend-dex-rl"></div>

## Extend DexRL

To implement new learning behavior, follow [adding an algorithm](../tutorial_add_algorithm.md).
The extension surface is DexRL's `Algorithm`, `Buffer`, policy and replay
contracts. Supporting a new capability may require a declared contract change
in both hosts; it should not introduce an algorithm-specific loss branch in
dex-scale.

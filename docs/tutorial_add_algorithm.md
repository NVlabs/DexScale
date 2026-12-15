# Run a new algorithm through the shared contracts

Write algorithm math once against DexRL's core contracts. DexScale can then run
it with independent rollout workers and learners using the supported storage
layouts. Assembly selects the host; the algorithm does not import either host's
concrete buffer class.

This tutorial describes that extension path. An algorithm using existing
capabilities can scale through configuration, as in
`experiments/configs/ant_sac.py`. New storage capabilities require a declared
contract and host implementations; unsupported layouts must fail at binding.

## Prerequisites and source map

First implement and validate the local learning method using
[Extend DexRL](/dex-rl/extending.md). Complete the
[first DexScale experiment](getting-started/first-run.md), then use this guide
to check the additional distributed-host contract.

| Source | What to inspect |
| --- | --- |
| [DexRL extension guide](/dex-rl/extending.md) | Algorithm registration, core interfaces and local tests |
| [DexRL learner adapter](../src/dex_scale/learners/dex_rl.py) | Environment discovery, declaration, binding and training dispatch |
| [DexRL rollout adapter](../src/dex_scale/rollouts/dex_rl.py) | Independent collection and policy loading |
| [Ant SAC experiment](../experiments/configs/ant_sac.py) | A shipped window-consuming integration |
| [Replay package map](../src/dex_scale/replay_buffers/README.md) | Storage ownership and reader responsibilities |

## The mental model

- **DexRL owns the algorithm**: losses, targets, return assembly (GAE, n-step),
  replay sampling, retention, flow control and the network modules.
- **dex-scale owns scale**: the GPU/SHM slot storage, the persistent workers, the
  learner/rollout split, IPC, and the cluster tooling.
- Runtime integration uses the **core `Algorithm`, `Buffer` and policy
  contracts**. The algorithm registry supplies assembly functions; it is setup
  wiring, not a runtime data interface. Dex-scale must not branch on the
  algorithm's name to implement its math.

Return assembly lives in your algorithm: PPO's `compute_gae` and off-policy's
`draw_nstep` + `compute_n_step_rewards` (the draw picks the rows, the critic step
reduces them) both run algorithm-side. The buffer offers generic primitives:
`acquire`, `draw_anchors`, `gather`, `gather_boundary` and `end_draw`.

<div id="the-extension-checklist-dex-rl"></div>

## The extension checklist (DexRL)

For an algorithm using existing capabilities, the implementation belongs in
**DexRL**; dex-scale needs only the experiment configuration.

1. **Config dataclass.** A config describing your knobs (see
   `dex_rl/algos/off_policy/config.py` as a model). Fields you want to sweep from
   a dex-scale config are read from `task_args["algo_cfg.*"]`.

2. **The algorithm class.** Subclass `dex_rl.core.algorithm.Algorithm` for your
   `update()` / loss / target math. It reads minibatches from a `Buffer` through
   the generic primitives only. If your
   target needs an n-step return or a bootstrap, assemble it here (see
   `dex_rl/algos/off_policy/replay.py::draw_nstep`, which draws the transition
   window and the bootstrap row over `draw_anchors` + `gather` + `gather_boundary`,
   and `OffPolicy.reduce_windows`, which discounts and masks it inside the critic
   step so a CUDA-graph recording replays it). Do **not** put any of that in the
   buffer.
   Implement the core optimizer, checkpoint and external-collection hooks for
   the capabilities you expose. The host must not discover them by checking
   concrete optimizer or normalizer attribute names.

3. **Register assembly functions.** The registry uses algorithm and rollout
   assemblers; a local buffer assembler is optional when the default host fits:
   - `assemble_algorithm(*, exp, dist_ctx, buffer=None, **_)` → the learner-side
     algorithm (policy + critics + optimizer + your loss). With no buffer,
     explicit rollout geometry lets it declare data before storage is allocated.
   - `assemble_rollout_policy(*, exp, env=None, dist_ctx=None, **_)` → the
     inference wrapper the rollout worker runs, including collection-time value
     estimates or recurrent state when declared. It has no training optimizer
     or buffer ownership.
   - `assemble_buffer(*, exp, device, **_)` → a `SlotBuffer` whose **mechanism**
     comes from the top-level `buffer` block and whose **replay rules** come from
     `algo_cfg.replay`. In almost every case you reuse the shipped one.

4. **Register it.** In your algorithm package's `__init__.py`:
   ```python
   from dex_rl.algos.registry import register_algorithm
   register_algorithm(
       "my_algo",
       cls=MyAlgo,
       assemble_algorithm=assemble_my_algo,
       assemble_rollout_policy=assemble_my_rollout_policy,
       assemble_buffer=assemble_my_buffer,   # optional local-host customization
   )
   ```
   `register_algorithm` also takes `config_class`, `config_family`,
   `variant_keys`, `requires_teacher` — see its docstring.

5. **A registered task YAML.** For `my_algo`, the DexScale rollout looks for
   `gym.spec(task_id).kwargs["dex_rl_my_algo_entry_point_cfg"]`. Point that key
   at your task's YAML; naming a file `dex_rl_my_algo_cfg.yaml` alone does not
   register it. The YAML owns the task's network shape, horizon and `algo_cfg`
   defaults. Select it with `task_args={"algorithm": "my_algo"}` in the
   DexScale experiment. Standalone DexRL also supports `--config_path` and
   algorithm `config_family` aliases; the current DexScale rollout resolves
   the entry point from the algorithm name, so register that key explicitly.

6. **Import registration in both processes.** Installing a plugin makes it
   importable; its registry calls still have to execute. Supply a small Python
   setup script that imports your algorithm and required model/task registration.
   Set both `ExperimentConfig.learner_setup_scripts` and
   `ExperimentConfig.rollout_setup_scripts` to that script's path on each
   server. Learner setup must run without starting Isaac Sim, so keep
   simulator-dependent task imports in the rollout script when separate scripts
   are needed. See [setup scripts](tutorials/12_lifecycle_hooks.md) for execution
   order. The learner also needs access to the YAML path published by the
   rollout.

Keep algorithm-specific behavior in those components. If the existing contract
cannot express required data or operations, extend that contract and validate
host support instead of adding an algorithm-name branch in dex-scale.

## Declaring data: TensorSpecs

Your algorithm declares `dex_rl.core.types.TensorSpec` fields through
`algo.tensor_specs(window_mode)`. These declarations are available after
environment discovery, before shared storage is allocated. Setup then constructs
`SharedSlotBuffer` and calls `algo.bind_buffer(reader)` before training. A local
caller can also pass an allocated `SlotBuffer` to the algorithm constructor.

The field kinds are:

- **Per-step** (`per_timestep=True`, the default): one value per `(t, slot)` —
  `obs`, `action`, `reward`, `terminated`, `truncated`, `done`, and any extra
  per-step signal your loss needs.
- **Per-slot boundary** (`per_timestep=False`): one value per slot, written once
  at the end of the horizon. The convention is `terminal_<field>`. The most
  common is `terminal_<obs>` — the bootstrap observation `s_T` after the last
  in-slot step. This supplies one boundary observation; multi-step targets also
  need their future rewards, end flags and bootstrap inputs.
- **Trailing rows** (`trailing_steps=k` on a per-step field): the rollout writes
  `k` extra rows before completing a slot. The algorithm declares just the fields
  its targets require. See [window modes](replay_windows.md) for eligibility and
  mode restrictions.

The algorithm uses canonical field names for these. The single-process `SlotBuffer`
and the dex-scale `SharedSlotBuffer` expose the same field names. The host
translates declarations into `StorageTensorSpec` fields for `SharedGPUStorage`,
mapping the obs/done boundary onto `last_obs` / `last_dones` and keeping other
declared boundary fields under their own names. Shared parity cases
(`dex-rl/tests/buffer_knob_table.py`, run by both hosts)
check supported behavior, including the `s_T` boundary read. Logical mode does
not support per-slot boundary declarations; validate the chosen mode's
capabilities before launching.

Replay samplers inherit `dex_rl.core.replay_sampler.ReplaySampler` and choose
resident slots or window anchors. Retention and flow control are separate plugin
families with `core.retention.Retention` and `core.flow_control.FlowControl`
contracts. `MinibatchPlanner` orders the selected training batch. The
[replay package map](../src/dex_scale/replay_buffers/README.md) lists the host
components and their responsibilities.

## Scaling through configuration

For a registered window-consuming algorithm using supported capabilities, copy
an off-policy experiment config and point it at your algorithm. This template
requires your task, registered algorithm and task YAML; it is not a bundled task:

```python
# experiments/configs/my_task_my_algo.py
from dex_scale.cluster.config import ExperimentConfig, NodeConfig

config = ExperimentConfig(
    name="my_task_my_algo",
    tasks=["Isaac-My-Task-Direct"],
    learner="dex_rl", rollout="dex_rl",
    per_node=[NodeConfig(
        rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
        envs_per_rollout=4096,
        replay_buffer=dict(capacity_slots=65536, learner_read="copy_out", stale_timeout_s=60),
        # per-draw (SAC/TD3-style) algorithms set no learner_batch_slots;
        # whole-horizon (PPO/DAgger-style) algorithms set it.
    )],
    task_args={
        "algorithm": "my_algo",
        # Replay rules: my_algo's REPLAY_DEFAULTS apply; state a key only to differ.
        "algo_cfg.replay.min_complete_slots": 24576,
    },
    wandb=None,
)
```

```bash
dex_scale launch experiments/configs/my_task_my_algo.py --servers localhost:9000
```

The **mechanism** (pool size, rollout/learner split, GPU topology) is dex-scale's
`NodeConfig`; the **replay configuration** (`sampling`, `retention`, `flow_control`,
`min_complete_slots`) is your algorithm's `algo_cfg.replay`, read identically by
the standalone DexRL trainer and by dex-scale. Your algorithm's `REPLAY_DEFAULTS`
fill every key a config omits, so a config states only what differs
(`min_complete_slots` has no default). `experiments/configs/ant_sac.py`,
`ant_td3.py`, `shadow_hand_sac.py`, and `shadow_hand_td3.py` are worked examples.

## Config split, at a glance

| Concern | Where | Examples |
| --- | --- | --- |
| Mechanism | dex-scale `NodeConfig` | `capacity_slots`, `learner_batch_slots`, `learner_read`, GPUs, `frozen_policy_publish` |
| Replay rules | dex-rl `algo_cfg.replay` | `sampling`, `retention`, `flow_control`, `min_complete_slots` |
| Window layout | dex-rl `buffer.window_mode`, overridden by `task_args` | `default`, `logical`, `trailing` |
| Algorithm | dex-rl `algo_cfg.*` + task YAML | losses, `n_step`, `gamma`, `batch_size`, network shape |

Declare new data with `TensorSpec` and choose plugins through the existing
configuration blocks. If a new operation is necessary, add it to the relevant
core contract and implement the supported host paths. Algorithm code must not
inspect `SharedSlotBuffer.storage`, a slot table or any private host state.

## Verify one host integration before distributing it

1. Check the algorithm's `validate_external_collection()` implementation. A
   method requiring local ordered collection must refuse this host. A registry
   entry alone does not establish distributed support.
2. Start with one rollout worker and one learner rank. Set a positive, small
   `algo_cfg.num_updates` in `task_args`, using the algorithm's declared budget.
   Ensure the task, algorithm and model registration is loaded by both processes.
3. Confirm that setup resolves the environment schema, calls
   `tensor_specs(window_mode)`, allocates shared storage and binds the reader
   before collection begins. Unsupported layout, retention or pacing combinations
   should fail during binding.
4. Check learner updates, a clean budgeted checkpoint and policy playback.
   Verify checkpoint restoration and required normalization state before using
   learner replacement. Keep recovery checkpoints separate from completion evidence.
5. Compare the learning result with the local baseline, then follow
   [multiple nodes and GPUs](tutorials/05_multi_node_training.md). Independent
   collection changes scheduling and policy lag; matching the loss does not
   establish equivalent learning behavior.

Use the [replay window contracts](replay_windows.md) to identify supported
compositions and constraints. A new algorithm or storage feature needs its own
targeted validation; existing coverage does not automatically qualify extensions.

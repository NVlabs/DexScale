# Change PPO settings while training

**Revise the learner without rebuilding the experiment.** Start one Ant worker
and one PPO learner, change the entropy coefficient between updates, then check
that training continues in the same learner generation with the same collector.

| Before | Live change | After |
| --- | --- | --- |
| PPO with `entropy_coef=0.0` | Apply `entropy_coef=0.001` at an update boundary | The new coefficient is active; processes and replay allocations are retained |

This walkthrough demonstrates an accepted, observable training change. It does
not claim that this coefficient improves Ant's return. Evaluating the effect
requires a separate controlled comparison.

## Before you begin

- Complete [runtime installation](../getting-started/installation.md) and
  [your first experiment](../getting-started/first-run.md).
- Use one NVIDIA GPU with room for the worker and learner together. Work from
  the DexScale checkout in two terminals with the same activated runtime.
- Use matching DexScale and DexRL builds that support live learner modification.
  This example uses **fixed learner membership** and uncompiled PPO.
- Prepare both configuration files below before starting training. The
  **10,000-update ceiling** leaves room to interact; you will stop the run after
  confirming the edit and a few subsequent updates.

## 1. Prepare the initial experiment and its edit

Save this complete experiment as `experiments/configs/ant_live_edit.py`:

```python
from dex_scale.cluster.config import ExperimentConfig, NodeConfig

config = ExperimentConfig(
    name="ant_live_edit",
    tasks=["Isaac-Ant-Direct"],
    learner="dex_rl",
    rollout="dex_rl",
    seed=42,
    per_node=NodeConfig(
        elastic=False,
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:0"],
        envs_per_rollout=1024,
        physics="isaacsim_physx",
        replay_buffer={"capacity_slots": 2048, "learner_read": "zero_copy"},
        learner_batch_slots=1024,
        learner_inference_policy="frozen",
        rollout_policy_sync_strategy="copy",
    ),
    task_args={
        "algorithm": "ppo",
        "rollout_horizon": 16,
        "algo_cfg.num_updates": 10000,
        "algo_cfg.minibatch_size": 8192,
        "algo_cfg.entropy_coef": 0.0,
        "algo_cfg.compile_mode": None,
        "algo_cfg.cuda_graph": False,
    },
    wandb=None,
)
```

This uses the single-GPU quickstart's geometry: 1,024 environment-horizon slots
per learner batch, 16 steps per horizon, and two 8,192-transition minibatches.
W&B is disabled. The explicit entropy coefficient makes the intended change
visible in both configurations. Uncompiled execution avoids the compiled-path
restriction on live changes; disabling CUDA graphs also keeps this first
walkthrough free of graph recapture.

Create a second file:

```bash
cp experiments/configs/ant_live_edit.py experiments/configs/ant_live_edit_modified.py
```

In `ant_live_edit_modified.py`, change only this line:

```diff
-        "algo_cfg.entropy_coef": 0.0,
+        "algo_cfg.entropy_coef": 0.001,
```

Keep the experiment name, task, budget, layout and all other settings identical.
The modify command compares the complete resolved experiment with the last
accepted configuration. It accepts supported `algo_cfg` changes and rejects
unrelated changes. Removing an override is not a way to restore its default;
provide the desired value explicitly.

## 2. Launch and capture the run identity

In **terminal 1**, start the worker pool:

```bash
python -m dex_scale serve --gpus 0:1 --http_port 9000
```

In **terminal 2**, wait for readiness and launch the initial file:

```bash
dex_scale wait_ready --servers localhost:9000 --timeout 900
dex_scale launch experiments/configs/ant_live_edit.py --servers localhost:9000
dex_scale status --servers localhost:9000
```

By default, launch confirms the first completed learner update before returning.
Copy this launch's timestamped run name from its output or status, then inspect
both the learner and collector:

```bash
RUN_NAME='ant_live_edit_ACTUAL_TIMESTAMP'
dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json
dex_scale rollout status "$RUN_NAME" --servers localhost:9000 --json
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100
```

**Before the edit:** record the learner's `generation` and `learner_pid`, and the
collector's `worker_id` and `rollout_idx`. The learner must have
`state="ready"`, `learner_alive=true`, and no pending lifecycle operation.
Keep these outputs with the run name for the comparison below.

A budget is an update count, not a wall-clock duration. If the run has already
completed, its learner cannot accept a live change. Start a new bounded trial
and capture its new run name before continuing.

## 3. Apply the entropy change

Submit the prepared edited experiment:

```bash
dex_scale learner modify "$RUN_NAME" \
    --config experiments/configs/ant_live_edit_modified.py \
    --servers localhost:9000 --json
```

**Check the receipt:** a successful response contains `ok: true`,
`changes: {"entropy_coef": 0.001}`, an `operation_id` and the `iteration` at
which the change was applied. Retain that receipt. The command's exit status is
nonzero when modification is rejected or the transport outcome is unknown.

All learner ranks validate before any rank mutates. The training loop pauses at
an update boundary for coordination, then continues with the new coefficient.
This command does not stop or recreate the collector or learner.

## 4. Verify what changed and what stayed live

```bash
dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json
dex_scale rollout status "$RUN_NAME" --servers localhost:9000 --json
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100
```

Compare with the outputs from step 2:

| Evidence | Expected result |
| --- | --- |
| Modification receipt | `ok=true` and `entropy_coef=0.001` at a recorded iteration |
| Learner identity | Same `generation` and `learner_pid` |
| Collector identity | Same `worker_id` and `rollout_idx` |
| Learner logs | Applied-modification record, followed by later learner updates |
| Training state | Optimizer state, normalizers and update counters continue; no checkpoint was loaded |
| Experience and policy storage | Existing replay and policy allocations remain owned by the same learner |

On the server, inspect the audit record for the exact returned operation ID:

```bash
OPERATION_ID='paste-the-operation_id-from-the-receipt'
cat "logs/experiments/$RUN_NAME/learner_modifications/$OPERATION_ID.json"
```

The record includes the accepted experiment and its change receipt. Preserve it
alongside the initial configuration. Editing a live learner does not rewrite the
startup settings that a later learner restart would use; supply the intended
updated configuration when performing a separate restart workflow.

After a few later learner updates, the walkthrough's runtime check is complete.
For a learning comparison, collect an explicit checkpoint and evaluate it under
the same conditions as a baseline using [policy evaluation](03_playing_policies.md).
The receipt proves that the edit was applied, not that behavior improved.

## 5. End this trial

Stop this exact run; there is no need to wait for the 10,000-update ceiling:

```bash
dex_scale stop "$RUN_NAME" --servers localhost:9000
dex_scale status --servers localhost:9000
```

Verify confirmed cleanup and an idle worker. Press Ctrl+C in terminal 1 to
release the pool when finished. An intentionally early-stopped run can save a
recovery checkpoint but does not write the clean-budget `final_checkpoint.txt`
marker. Keep its modification record and diagnostic outputs regardless.

## If the change is rejected or the reply is lost

| What you see | What to do |
| --- | --- |
| A path outside supported `algo_cfg` settings changed | Compare the two complete files; retain identical task, topology, replay and dependency settings |
| Compiled execution or elastic membership is rejected | Use the fixed, uncompiled configuration above; changing those modes is not a live learner edit |
| The learner is no longer ready | Inspect learner/rollout status and errors; do not treat a completed run as an active target |
| A timeout reports an unknown outcome | Query learner status and inspect `modification.request` / `modification.last` for the operation ID before any further mutation |

Do not resubmit a timed-out operation blindly: it may already have been applied.
A validation rejection leaves training settings unchanged. An unexpected failure
during application stops the learner cohort; it does not promise rollback.

## Explore the other live controls

| Next change | Guide | State boundary |
| --- | --- | --- |
| Another supported PPO, SAC or TD3 setting | [Live learner modification](../live_learner_modification.md) | Settings change between updates; fixed membership is required |
| Revised task or reward code in one collector | [Collector replacement](../collector_replacement.md) | That collector rebuilds its wrappers and restarts its episode; old replay remains |
| New learner allocations restored from a checkpoint | [Learner lifecycle](../guides/learner-lifecycle.md) | Loaded rollout environments stay available; replay is recreated |
| More or fewer learner GPUs in an elastic experiment | [Elastic learners](../elastic_learners.md) | A separately configured elastic job changes membership; it cannot use this live-modification path |

The [agent workflow](../guides/agent-workflows.md) connects these controls to a
repeatable research loop: define, train, inspect, evaluate, then choose the next
supported intervention.

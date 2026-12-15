# Build an agent-driven learning loop

**Use behavioral evidence to evolve the experiment.** DexScale's disaggregated,
live-editable design lets human researchers and LLM agents steer learning through
the same CLI and API. They inspect policies, revise tasks or training choices,
and build on evaluated checkpoints. Each intervention must identify which
simulation, replay and training state remains compatible with the change.

The research loop is **define → train → inspect → evaluate → revise or retain**.
The finalized paper and overview demonstrate reward editing and elastic
cotraining within that workflow. This checkout exposes
[live learner modification](../live_learner_modification.md),
[collector replacement](../collector_replacement.md), and
[elastic learners](../elastic_learners.md). Each operation has its own supported
state changes and validation limits. Follow this loop as a researcher or use its
recorded decisions and outcomes to structure an LLM agent's work.

```{figure} /assets/diagrams/agent-research-loop.svg
:alt: An agent defines a task, trains a policy, evaluates behavior, and revises the experiment or retains an evaluated checkpoint.
:figclass: dex-diagram

Every iteration carries evidence forward: the task definition, observed behavior,
resolved configuration and selected checkpoint.
```

## 1. Define the experiment and its acceptance criteria

Start with a task that runs in Isaac Lab and a compatible DexRL configuration.
For a new task, validate reset, observations, actions and reward calculation in
a small run before distributing collection. The
[standalone DexRL quickstart](/dex-rl/quickstart.md) is the shortest route to
checking the learning pipeline; [custom task setup](../tutorials/04_dextrah_local_training.md)
covers external task registration and dependencies.

Before launch, record the task/build revision, seed, training budget and the
evaluation that will determine whether the policy improved. Use task success
and failure behavior alongside reward. A changed reward scale alone is not
evidence of a better robot policy.

## 2. Launch a named, bounded trial

Use the prepared worker from [your first experiment](../getting-started/first-run.md).
From the dex-scale checkout:

```bash
dex_scale wait_ready --servers localhost:9000 --timeout 900
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000 \
    --set name=ant_agent_baseline 'task_args={"algo_cfg.num_updates":500}'
```

This extends the starter's training budget while retaining its explicit
`learner="dex_rl", rollout="dex_rl"`, single-GPU placement and disabled W&B configuration. Wait for
the previous experiment to release its worker before starting this trial.

Capture the timestamped run identity returned by the server or shown in the
`Run` field of status. Learner controls accept an exact experiment name or exact
run name; they do not match prefixes. Use the timestamped run name throughout
an agent workflow so repeated trials cannot make the selector ambiguous.

## 3. Inspect state before choosing an action

```bash
dex_scale status --servers localhost:9000
```

In the same terminal, replace the placeholder with the exact `Run` value for
this trial, then inspect that run:

```bash
RUN_NAME='paste-the-exact-Run-value-here'
dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json
dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100
```

The learner status command returns one JSON document and a nonzero exit status
on failure. Read it before another lifecycle action. `logs` prefers an exact run
or script name; an experiment name selects its newest active run, or its newest
completed run when none is active. It never matches a neighboring experiment by
prefix. `stop` refuses an experiment name when multiple active runs match, so
keep using the exact run identity for control operations. A failed server query
is reported and returns nonzero even when reachable peers were handled.
Use logs for the failure cause, and the [dashboard](../tutorials/11_dashboards.md) for inspection of jobs
and resources.

Distinguish three outcomes: startup never reached learner readiness; updates are
running but learning is weak; or a completed run has a policy ready to evaluate.
Those require different interventions. For errors:

```bash
dex_scale logs "$RUN_NAME" --servers localhost:9000 --stderr --tail 100
dex_scale server errors localhost:9000
```

A control timeout leaves an unknown operation outcome. Inspect status and the
reported operation ID before retrying; use the
[lifecycle recovery protocol](learner-lifecycle.md#recover-a-control-operation)
when a cohort reservation needs recovery.

## 4. Evaluate the exact artifact

After a checkpoint is available, run bounded playback on a runtime with room
for evaluation. Keep the saved configuration and attachments with the weights.
From a DexScale checkout with a sibling DexRL checkout:

```bash
python ../dex-rl/scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint /path/to/run/nn/checkpoint.pth \
    --num_envs 4 --num_episodes 5 --max_steps 5000 \
    physics=isaacsim_physx
```

The native player reconstructs inference from the selected checkpoint and its
saved configuration. See [playback](../tutorials/03_playing_policies.md) for
remote evaluation and task-conditioned policies.

For comparisons, keep the task, evaluation settings and checkpoint selection
explicit. Record failure cases and inspect behavior visually with a supported
viewer. Five episodes are a quick inspection, not a robust success-rate estimate.
Use a larger, consistent evaluation budget when deciding between policies.

## 5. Choose the operation that matches the change

| Proposed change | Operation in this checkout | State consequence |
| --- | --- | --- |
| Continue monitoring the same experiment | Status/log queries | Training continues |
| Change a supported learner training field | [Learner modify](../live_learner_modification.md) with the edited experiment config | Fixed membership; replay, policy allocations and collectors remain live |
| Leave simulation loaded during a learning gap | `learner stop`, then `learner start` | Learner allocations are released and recreated |
| Change compatible task/reward code | [Collector replace](../collector_replacement.md) with explicit reload modules | That collector rebuilds its environment; replay remains and can mix old/new rewards |
| Change observation/action schema, model or replay geometry | Prepare a new compatible experiment | Requires the corresponding environment/model/storage setup |
| Change learner placement | [Learner resize](../elastic_learners.md) in an elastic experiment | Surviving allocations stay alive; supported membership changes happen at a training boundary |
| Finish the experiment | `dex_scale stop` | Both learner and rollout scripts stop; the worker service remains available |

For a learner replacement that intentionally rebuilds replay, put this learner-only overlay on **every learner server**:

```yaml
algo_cfg:
  num_updates: 1000
  num_epochs: 4
```

While the experiment is still running, use a compatible existing checkpoint:

```bash
dex_scale learner restart "$RUN_NAME" --servers localhost:9000 \
    --checkpoint /path/to/run/nn/checkpoint.pth \
    --config /path/to/learner-update.yaml
```

The checkpoint and overlay paths must exist on each learner node, and every
server in the cohort must be listed. Checkpoint optimizer and scheduler state
remain authoritative when restored. A fresh optimizer requires an intentional
fresh start; changing its YAML alone does not override restored state.

The [learner lifecycle guide](learner-lifecycle.md) describes validation,
draining, compatible fields and recovery. Ordinary budget completion ends the
experiment, so perform an in-run replacement before that completion boundary.

## 6. Retain the result and its provenance

Keep the checkpoint, resolved learning configuration, launch record and
evaluation notes together. Record what changed, what was measured and why the
next trial follows from that evidence. For a W&B-backed run, the
[policy library](../tutorials/15_policy_library.md) records a checkpoint
reference, metrics snapshot, provenance and optional parent relationship.
The no-W&B example above remains a local run and is not automatically promoted
to that registry.

Continual experimentation carries useful results into the next decision.
Compatible simulation reuse preserves expensive setup; an evaluated checkpoint
preserves learned behavior. Keep each artifact's configuration and lineage so a
researcher or agent can decide what to retain, what to revise and what to measure
next.

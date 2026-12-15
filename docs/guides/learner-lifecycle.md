# Stop and restart learners

These commands replace a fixed learner cohort and recreate its allocations.
For supported changes that preserve allocations, use
[live learner modification](../live_learner_modification.md). For opt-in
membership changes, use [elastic learners](../elastic_learners.md).

Learner lifecycle commands let you release learner allocations while keeping
rollout scripts and their environments loaded. A replacement learner owns fresh
replay and policy allocations. Restore training state with a checkpoint or
explicitly request a fresh start.

Run these commands before ordinary budget completion ends the experiment. Use
the exact experiment or timestamped run name, and include **every server** in
the learner cohort.

## Inspect the cohort

```bash
dex_scale learner status ant_training --servers localhost:9000 --json
```

JSON output is one parseable stdout document; failures have a nonzero exit code.
`monitor_paused` is orchestration bookkeeping. It is not a state in which a live
learner has merely paused consumption.

## Stop now, start later

```bash
dex_scale learner stop ant_training --servers localhost:9000
```

Healthy distributed learners coordinate a stop at an iteration boundary. Owners
enter draining, clients release replay/policy mappings, and every owner waits for
a successful drain before its allocation is closed. Rollouts wait for a new
ready generation while preserving their environments.

After a successful stop, choose an existing checkpoint on the learner server:

```bash
dex_scale learner start ant_training --servers localhost:9000 \
    --checkpoint /checkpoints/ant/latest.pth
```

The path is an example; replace it with the actual checkpoint path. On multiple
nodes, it must exist on **each learner node**. `start` requires the entire cohort
to be stopped and drained; it does not stop the old learner a second time.

To discard training state intentionally:

```bash
dex_scale learner start ant_training --servers localhost:9000 --fresh_start
```

## Replace a running learner in one operation

```bash
dex_scale learner restart ant_training --servers localhost:9000 \
    --checkpoint /checkpoints/ant/latest.pth
```

The CLI prepares all nodes before any stop, stops peers concurrently, starts
replacements concurrently for rendezvous, and resumes monitoring after all
nodes are ready. Checkpoint restoration precedes initial policy publication.
Replay data is discarded; publication cursors and policy comparisons reset to
the new allocation generation.

## Change permitted training settings

Start/restart accepts a **learner-only YAML overlay** with `--config`. For example,
save this on every learner server as `/configs/learner-update.yaml`:

```yaml
algo_cfg:
  num_updates: 1000
  num_epochs: 4
```

```bash
dex_scale learner restart ant_training --servers localhost:9000 \
    --checkpoint /checkpoints/ant/latest.pth \
    --config /configs/learner-update.yaml
```

The adapter's `learner_config_fields` defines the permitted fields. Environment,
model, normalization, horizon, replay and topology stay fixed. The overlay
applies after existing experiment settings and task overrides; all nodes must
validate the same digest. Checkpoint optimizer/scheduler restoration remains
authoritative. Use an explicit fresh start when you intend to initialize new
optimizer settings instead of restoring them.

## Recover a control operation

First inspect `learner status --json` and retain the operation ID reported by a
failed command. A transport timeout does not cancel the operation, and unknown
outcomes are not automatically retried.

`learner abort NAME --operation_id ID` releases an orphaned reservation after
cleanup. `learner complete NAME --operation_id ID` recovers final acknowledgement
failures when replacements are already ready. Include the complete server list.
Follow the [detailed recovery protocol](../learner_lifecycle_design.md#operator-commands)
before issuing a recovery command against an uncertain operation.

Process signals are timeout/fault cleanup, not evidence of a successful client
drain. On physical multi-node systems, set `GLOO_SOCKET_IFNAME` to a reachable
**exact interface name** in each server parent's environment; NCCL prefix and
exclusion syntax is not valid there. Multi-host GPU/NCCL restart remains outside
the completed validation scope.

## End the entire experiment

```bash
dex_scale stop ant_training --servers localhost:9000
```

This also stops rollout scripts that are waiting while no learner is running.
It differs from `learner stop`, and both differ from `--rollout_stage reuse`,
which governs simulation adoption between separate rollout scripts. See the
[architecture lifetime table](../concepts/architecture.md#two-independent-lifetimes).

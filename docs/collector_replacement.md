# Replace a collector in a running experiment

`dex_scale rollout replace` confirms outgoing collector cleanup and submits a new
invocation on the same worker, retaining its GPU claim, learner, replay and W&B
run. Environment wrappers and IPC attachments are rebuilt; the episode restarts.
The job's existing `rollout_stage` setting and compatibility checks select reuse
or fresh simulation construction.

## Usage

Push your reward edit, then create a deps-only config on the launcher. Paths name
existing checkouts on the **collector host**:

```python
# reward_deps.py
from dex_scale.cluster.config import Dep, DepsConfig

config = DepsConfig(
    deps_root="/dex_ws",
    deps=[Dep(path="dex", branch="feature/reward-edit")],
)
```

```bash
dex_scale rollout status RUN --servers localhost:8000
dex_scale rollout replace RUN --worker_id 1234 \
  --config reward_deps.py \
  --reload_modules my_task.reward_nodes my_task.task_graph \
  --servers localhost:8000 --wait 120
```

Use actual module names, dependencies first. `--gpu cuda:0` also works if it selects
exactly one collector. Fixed multi-node jobs address the owning node with
`--servers`; elastic jobs address the coordinator and use `--server HOST:PORT`
for a remote collector.

`--config` requires explicit reload modules. It updates existing task checkouts
only: no installs, cloning, datasets, submodule or infrastructure updates. A
`Dep(commit="<full SHA>")` pins a revision instead of the branch tip. The worker
rejects tracked edits, fetches all revisions, checks out detached commits and holds
checkout locks through module reload. Each Git command has a 120-second timeout.
Partial checkout changes are not rolled back on failure.

Without `--config`, update files yourself. Omitted `--reload_modules` inherits the
previous selection; an explicit empty list clears it. Replacement allocates a new
monotonic index and seed using the node's offset. Recovery retains module selection
but does not fetch branch tips again.

## Status and failures

`rollout status RUN --servers ... --json` exposes `setup_complete`, `held_for_retry`,
`reload_revisions` (source hashes) and `dependency_revisions` (Git commits).
Revisions also reach experiment logs and `dex_scale journal` through health polling.

- A replacement stays held until health confirms successful setup, regardless of
  `--wait 0` or an expired CLI wait. Startup failure retains the record and claim
  for operator retry; it neither auto-restarts nor triggers lost-task/all-finished
  shutdown. Correct the source and replace again, or explicitly remove it.
- Reload failures can taint the worker and require its restart. There is no rollback
  to the previous environment. Other learner/collective deadlines still apply if
  collection remains unavailable; this is not an indefinite learner pause.
- Unconfirmed outgoing cleanup prevents submission and retains the old assignment.
  Unsupported workers and invalid selectors/configs fail before interruption.
- Concurrent lifecycle operations use the existing reservation. Lost replies are
  queried, not resubmitted: `dex_scale rollout operation RUN --operation_id ID
  --servers ...`. Operation journals do not survive orchestrator restart.

## Scope

**Replay is retained:** old and new rewards can coexist within an update, including
PPO. There is no fleet-wide reward-switch barrier or per-transition reward-version
column. Replace other collectors explicitly to update them.

**Other collectors keep their loaded modules**, but share the changed files. Lazy
imports or asset reads can see the new revision. This is not source-version
isolation. Do not run concurrent checkout/sync commands, particularly
`dex_scale sync --no_idle_check`, which flushes other workers' modules.

Task arguments, observation/action schemas, environment count, replay layout,
policy and learner settings remain fixed. Metadata rejects incompatible shapes
and groups; it cannot detect same-shaped semantic changes. New scalar Info fields
can be admitted through the learner's schema protocol and attached between
horizons; existing fields cannot change meaning, dtype or shape, and new
per-environment payload fields are refused. Pending fields are not backfilled.
See [reporting admission](elastic_learners.md#collectors-on-the-go).
Avoid import-time side effects on retained simulator state.

All added work runs at replacement or existing health polling, with no per-step
GPU synchronization, replay copying or learner collective.

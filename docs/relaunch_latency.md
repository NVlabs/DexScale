# Reward relaunch startup

The startup target is **under 10 seconds from launch invocation to the initial
W&B link/status row**. First training update latency is a separate measurement.
The startup row carries no reward, success rate, training iteration or FPS.

Warm learner startup is enabled by default. The optional server launch endpoint reduces
external round trips:

```bash
dex_scale serve <existing pool options>
dex_scale launch experiment.py --servers localhost:8058 --server_launch --rollout_stage reuse
```

Use `--skip_setup` only when the pool already has the intended dependencies and
paths. Updating dependencies still costs time even when setup runs inside the pod.
The server and launcher must both include these changes. Restart the server when
updating Torch or the warm-launch implementation.

## Server-owned launch

With an explicit single server, `--server_launch` submits one external POST to
`/server/launch`. The server validates GPU placement, waits for ready workers,
claims them, performs dependency setup/path refresh, and starts the orchestrator.
Existing setup operations use pod-local HTTP. Automatic server selection may
perform additional discovery requests. Multi-node launches first discover the
rendezvous address, then submit one POST per node concurrently.

The launcher prints each operation UUID before submitting. Inspect
`GET /server/launch/<operation UUID>` after a lost response. Reusing an operation
with the same payload returns its recorded result; a changed payload is refused.
The journal lives under `/tmp/dex-scale-launches-<uid>/<port>` and stores a request
hash rather than environment variables or credentials. It survives a server
process restart on the same filesystem, not deletion of the pod's temporary disk.
An interrupted operation is reported as unknown and is never replayed automatically.
An uncertain submission retains its claims until the operator inspects and stops
any accepted job. A failure before submission releases the operation's claims.
If only some nodes accept a multi-node launch, accepted nodes remain active and
the CLI fails; inspect their operations before stopping or replacing the cohort.

## Launch confirmation

`launch` reports **Submitted** when the orchestrator is registered, then waits
for every learner shard on every requested node to finish its first update.
Only then does it print **Training started** and return success. Neither a ready
buffer nor a W&B startup row proves that training works. A clean short run that
finishes between polls is confirmed from its final orchestrator snapshot.

Use `--submit_only` for submission without this check. `--wait` additionally waits
for the entire run and cannot combine with `--submit_only`. Startup confirmation
uses `startup_timeout`, or the fleet rendezvous/readiness/process-group budgets
for a multi-node run. This is an observation deadline, not a limit on the first
update's duration. A reported startup failure returns 1. An unconfirmed outcome
(including timeout) preserves accepted jobs: plain launch returns 2, while
`--wait` continues monitoring the accepted jobs until completion. This keeps a
slow first update from ending a CI hosting task. Pool shutdown on startup is
allowed only after a reported failure; `--shutdown_on_exit` still shuts pools
down after the full-run wait finishes. Inspect status and logs before retrying
an unconfirmed launch; its jobs may still be training.

Campaign scripts that submit independent arms should pass `--submit_only` on
each launch so one arm's first update does not delay submission of the next.
Keep `--wait` for CI or scripts that intentionally require run completion.

Confirmation uses the existing control channel plus one generation-scoped host
file update per learner shard. It adds no GPU synchronization, training collective
or per-step file I/O. Custom learner loops must call `mark_training_started()`
after their first successful update; the base post-step helper and dex-rl loops
already do this. Both server and launcher must be updated. `--server_launch`
still avoids the setup round trips, but confirmation polls add status requests;
`--submit_only` retains the submission-only request count.

## Warm imports with fresh learner owners

DexScaleServer preloads CPU Torch in one forkserver before rollouts start.
A local Unix socket service creates fresh learner processes from that parent.
CUDA, environments, policies, replay allocations, W&B and task modules are not
initialized in the persistent parent. Each learner still exits as a real process;
existing IPC client-drain checks remain required before replacement.

Each node has its own service. Distributed launches retain torchrun supervision
and pass its complete rank environment through small local rank proxies. Both
the torchrun controller and ranks inherit the node's CPU imports. Job ownership
uses PID creation times and a creator-lifetime pipe, allowing cleanup even though
warm children are not ordinary descendants of the orchestrator. Creator death
forces child termination; this is fault cleanup, never evidence of a clean drain.

Per-job `MKL_NUM_THREADS`/`OMP_NUM_THREADS` settings are applied before job code.
The replay, policy and GPU-to-GPU transfer paths have no new operations. Standalone
orchestrators create a local warm service automatically and retain it across
learner restarts. Use `serve --cold_learners` to disable the warm service and start
learners in fresh interpreters. Standalone orchestrators can set
`DEX_SCALE_COLD_LEARNERS=1`.
`--profile_learner` automatically uses the ordinary cold nsys subprocess path,
even on a warm pool. Broker failures never silently fall back to cold startup.
Worker profiling is unchanged.
Steady-state FPS and GPU/NCCL lifecycle behavior still need pool validation.

## W&B and validation

Rank zero commits a startup history row immediately after `wandb.init`.
`Startup/elapsed_s` measures that initialization call, **not total launch time**.
Generic learner logging uses `Training/iteration` as its training axis so a
committed startup row does not discard training iteration zero. Dex-rl continues
to use its own `update` axis.

CPU coverage includes repeated fresh children, inherited Torch import identity,
per-job environment/thread settings, process-group termination, creator death,
and two real local Gloo ranks performing an all-reduce. Launch tests cover
idempotency, lost-response recovery records, setup failures and status queries
during a slow start. Physical multi-node GPU/NCCL and simulator runs remain
unverified. No under-10-second pool result is claimed yet.

For an A/B on the same adopted stage and workload, record launcher acceptance,
initial W&B URL, startup row visibility, and first real training row separately.
Also compare steady-state `Perf/learner_fps`, `Perf/fresh_transitions_per_s`, and
rollout horizon fill times. W&B upload/network delay can separate local row
commit from dashboard visibility.


## Control-plane diagnostics and launch records

Classic launch uses a bounded 60-second worker-claim request. If its response is
lost, the launcher reads claims once and proceeds only when every requested GPU
is confirmed under this run's name. It never repeats a claim whose acceptance is
unknown. If ownership cannot be confirmed, launch fails before submitting training,
reports the run name, and explicitly cancels pending launches on that server and
previously claimed servers. `POST /workers/cancel` with `job_name` atomically
releases only that never-submitted run's claims and fences delayed claims and
submissions (including numeric `_rankN` names). Cancellation is idempotent for
the server lifetime; a retry must use a new run name. It refuses any already
submitted run, whose normal stop must verify child and worker cleanup. An
unconfirmed cancellation remains unknown and is reported; it is not permission
to reuse those GPUs. The Python client exposes `cancel_pending_launch(run_name)`.
No claim expires during slow setup. `--server_launch` retains its
operation-journal semantics.

Classic Git setup polls completion at one-second intervals (plus request latency),
matching `sync`. Failed sync reports each acknowledged checkout and path operation,
the failing operation, and that later steps were not attempted. It does not roll
back checkouts or claim that a timed-out operation failed remotely. Complete sync
before launching; `Dep.branch` remains the launch configuration's source of truth.
When setup replaces a different checked-out branch, it emits a warning in the
Git setup script's stderr before switching, naming the old and configured branches.
Inspect it with `dex_scale logs cluster_setup_NAME_RANK --stderr`. A prior
`sync --branch` override is not persistent: update `Dep.branch`, or deliberately
use `launch --skip_setup` to retain the manually prepared checkout. Matching
branches and explicit `sync --branch` selections do not emit this warning.

`dex_scale status` queries servers concurrently with a 30-second request timeout.
A failed query is **unknown**, with the transport or HTTP error shown; it is not
proof that a pod or its training processes died.

CLI launches carry the resolved settings of every selected node, after CLI overrides,
into `dex_scale_launch_config.yaml`. Rank zero also publishes this record under
W&B config `dex_scale`, including `dex_scale.per_node.<rank>.replay_buffer`,
`rollout_stage`, `reload_modules`, and placement. Both classic and server-side
launches record the same metadata. Direct orchestrator invocations record their
local arguments; they have no launcher-supplied cohort record. API credentials are
not included in the metadata.

Workers tee native and Python stdout/stderr into `logs/workers/server_PORT/`, retaining the
current file and two rotations per GPU/worker slot per stream (5 MiB each, with at
most one bounded line fragment beyond that size). Files are reused across jobs and
respawns, so storage does not grow with the number of experiments. Ordinary
`dex_scale logs` includes forwarded reload fingerprints and reuse decisions while
monitoring an active rollout. To inspect full worker output, including short or
failed jobs:

```bash
dex_scale logs RUN_NAME --servers localhost:8000 --workers --tail 100
dex_scale logs RUN_NAME --servers localhost:8000 --workers --stderr --tail 100
```

Worker tails use the saved `orchestrator.json` slot mapping under the server's
`logs/experiments` directory, including completed experiments. These are shared-slot
diagnostic tails, not a per-run archive: later jobs can appear and rotations evict
old output. Old experiment records without worker indices cannot resolve those
slots. Console output is preserved; no OSMO log fetch is needed.

### Transient OSMO tunnel failures

A listening forwarder can encounter an upstream OSMO/Envoy 503 or a slow
handshake while its DexScaleServer remains healthy. `osmo connect`/forward `start`
probes existing, identity-verified listeners concurrently with a 10-second
health timeout. An unsuccessful probe reports **health unknown**, preserves the
process and PID record, and returns nonzero. It does not restart a bound tunnel
based on one request. Retry the health check after the upstream service recovers;
do not automatically retry a launch or stop whose acceptance is unknown.
New forwards still undergo bounded listener-ownership verification; a listener
alone does not establish remote application health.

Long-lived OSMO forwarders have shown higher RSS and request latency than fresh
ones in same-pod probes. This is not yet a proven memory leak or causal link.
Rotate a suspect forwarder only during a control-plane maintenance gap, after
checking that no launch, stop, sync, or log request is in flight. Rotation closes
connections and does not cure an upstream gateway outage. Dex-scale does not
perform automatic age- or RSS-based rotation. Persistent HTTP connections would
require both a keep-alive-capable server and client pooling; client pooling alone
cannot reuse connections closed by Werkzeug. That transport change remains
separate from the health-check correction.

## Dependency revisions and lifecycle journal

Use `Dep(path="dex-rl", commit="<full 40-character Git SHA>")` to pin a
checkout independently of a branch name. `commit` takes precedence over `branch`
and setup checks out a detached HEAD. `sync --branch` refuses a commit-pinned
dependency; remove the pin explicitly to switch it back to branch tracking.
Branch-based setup fetches with pruning and refuses a deleted remote branch
instead of using a stale remote-tracking ref. Setup is not a fleet transaction:
a later failure does not undo dependencies already updated.

Each node's `dex_scale_launch_config.yaml` records `resolved_dependencies` with
the actual checked-out SHA and tracked-file dirty state, including when setup
is skipped. Rank zero's copy is uploaded to W&B. This records source on disk;
it does not claim that an existing Python worker has reloaded it. Continue to
restart workers or explicitly reload supported modules after changing sources.
Pins make future setup reproducible while the commit remains fetchable. Recording
a SHA alone provides provenance, not protection from a later branch deletion.

`dex_scale journal` reads append-only launch, process-exit, stop-request,
stop-confirmation and detected failure events, including causes. For example:

```bash
dex_scale journal --limit 50
dex_scale journal --servers localhost:8000 localhost:8001 --name RUN_NAME --json
```

Events live in `~/.local/state/dex_scale/journal.jsonl`, shared by checkouts for
that user. Set `DEX_SCALE_JOURNAL` in the server environment to place it on a
persistent volume. A pod-local journal disappears with ephemeral storage. The
journal supplements process logs; it does not infer a cause for an unobserved
hard process or node death. Exact script names may include a node-rank suffix.

Multi-node launches first bind a temporary listener on the chosen master port
and check its identity from every DexScaleServer's network namespace. The listener
closes before torchrun starts. An occupied port or unreachable address prevents
dispatch. This is a point-in-time TCP check, not an InfiniBand/NCCL validation or
a guarantee against a subsequent network failure.

Stopping scripts now requires workers to report idle with empty queues;
unconfirmed interrupts return failure. A clean orchestrator exit releases claims
only after its persistent workers are also confirmed idle. Pool restart forcibly recycles managed
workers even when their Python scripts cannot finish, retains failed termination
records, and waits for all configured worker endpoints to register healthy before
reporting success. It keeps the DexScaleServer HTTP service available during restart.

### OSMO registry and server revision

OSMO commands and the dashboard use `DEX_SCALE_OSMO_CONFIG` when set, otherwise
`scripts/osmo/osmo_dex_servers.json` relative to the current working directory.
They never fall back to a registry beside the imported code or helper script.
When using a pinned launcher worktree, set `DEX_SCALE_OSMO_CONFIG` to the absolute
path of the live fleet registry. An explicit `config_path` supplied to the Python
refresh/reconcile helpers still takes precedence.

A server without `/network/preflight` is rejected with an update/restart message.
Updating a checkout does not reload the running DexScaleServer process; restart that
process or use a matching launcher. Reachability validation is never silently skipped.

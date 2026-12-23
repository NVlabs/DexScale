# Elastic learners

An elastic job can add learner processes on its original node or admit another
running DexScaleServer during training. Surviving learners keep their processes,
parameters, optimizers and replay allocations. Each new learner owns a new replay
shard; removing it drains its clients and releases that shard.

## Configure once, resize while running

### Updating the server code

After updating the checkout on an **idle** server, reload DexScale itself with:

```bash
dex_scale server lifecycle localhost:9000
dex_scale server restart localhost:9000 --timeout 300
dex_scale server restart localhost:9000 --branch release/1.1.0
```

`pool restart` only replaces workers; `server restart` also reloads the server's
Python imports, including launch/preflight code. It refuses active scripts, worker
claims, queued work and unreachable workers, and blocks new server mutations once
accepted. Stop the complete job first, including learners and loaded rollouts;
this is not an active-job migration. Do not submit directly to worker endpoints or
filesystem queues during maintenance.

`--branch NAME` updates **DexScale only**: it requires a clean checkout (including
untracked files), fetches `origin/NAME`, and pins that commit before accepting the
restart. After worker exit it rechecks the checkout and switches to the pinned commit
in detached-HEAD mode, preserving local branches. Fetch or revision-validation
failures leave the running owner and checkout unchanged. Do not edit or run Git
updates in that checkout during restart. Other repositories use their existing CLI
update path; this command does not install dependencies or update submodules.

The existing `serve` owner drains the idle pool and re-executes with the same PID,
working directory, environment, import paths and original command-line arguments.
Workers and the warm learner broker are recreated; retained simulator state is lost.
Runtime-only pool configuration and worker path changes must be reapplied; put
persistent settings in the launch arguments. Servers embedded without the `serve`
owner do not support replacement.

The CLI submits once, then verifies a different boot instance, its operation ID,
the requested checkout fingerprint and worker readiness. `--expected_revision`
can pin the full fingerprint; by default it uses the fetched branch commit when
`--branch` is supplied, otherwise the server's on-disk revision.
`server lifecycle` exposes loaded and on-disk revisions and the operation ID for
lost-response recovery. A timeout does not cancel the operation: inspect lifecycle
and server logs before retrying. Git checkout fingerprints exclude untracked files.
Installed builds without a readable checkout cannot be revision-verified.

An older running server without this endpoint needs one external restart to install
the capability. Update/restart each idle participating server before launching a
multi-node job; this command does not perform a fleet-wide rolling restart.

### Initial placement

Use the ordinary experiment configuration and launch command:

```python
from dex_scale.cluster.config import ExperimentConfig, NodeConfig

config = ExperimentConfig(
    name="elastic_ant",
    tasks=["Isaac-Ant-Direct"],
    learner="dex_rl",
    rollout="dex_rl",
    per_node=NodeConfig(
        elastic=True,
        learner_gpus=["cuda:0"],
        rollout_gpus=["cuda:0"],
        envs_per_rollout=4096,
        replay_buffer={
            "capacity_slots": 16384,
            "learner_read": "copy_out",
            "claim_locality": "prefer",
        },
        learner_batch_slots=4096,
        learner_inference_policy="frozen",
    ),
    task_args={"algorithm": "ppo", "algo_cfg.num_updates": 10000},
)
```

`learner_gpus` specifies the initial placement, just as for a fixed-topology job:
one learner starts on each listed GPU. There is no separate initial count.
The example uses `claim_locality="prefer"` so its collector can fill another
local GPU's shard after a learner joins. With `"require"`, a colocated collector
waits for its own shard; a new learner without a colocated collector can starve
and stall the cohort. This choice does not send replay across nodes.

Before resizing, prepare idle workers and the matching runtime on every server.
A new node needs both learner and collector capacity; the example below places
both on `gpu-b:8000` GPU 5. Check the
[requirements and current limits](#requirements-and-current-limits), including the loaded NCCL version and supported algorithms.

For reward-code changes without restarting the learner, use
[managed collector replacement](collector_replacement.md).

Collector and learner counts are independent. Resize specifies the GPUs to add
or remove on one server; the learner count follows that placement. The joining learner
reserves the requested physical GPU before membership changes.
A managed learner reserves its physical GPU until teardown; collector
processes can share that GPU. Collectors retain one local policy source independently
of replay destinations, preferring a colocated learner at attachment. The ordinary
`auto` policy strategy keeps same-GPU shared weights aliased; frozen and cross-GPU
policies retain their existing copy behavior. Explicit `alias` requires the selected
source to remain colocated, including after its previous owner leaves.

```bash
dex_scale launch experiment.py --servers localhost:8000
# NAME is the exact running experiment/run name reported by status.
dex_scale status NAME --servers localhost:8000
dex_scale learner resize NAME --servers localhost:8000 --gpus cuda:5
dex_scale learner resize NAME --servers localhost:8000 --server gpu-b:8000 \
    --gpus cuda:5 --collectors cuda:5 --task Isaac-Ant-Direct
dex_scale learner resize NAME --servers localhost:8000 --gpus cuda:5 --shrink
```

`--servers` selects the coordinator endpoints reachable from the CLI. Optional
`--server` selects the placement address reachable from the coordinator; omission
targets the coordinator itself. The CLI does not connect to that placement address.

`--gpus` lists **only the learners being added**. With `--shrink`, it lists only
the learners being removed. Other placements remain unchanged. The example adds
one local learner, admits a learner and collector on another server, then removes
the added local learner while the original local collector keeps supplying replay.
`--collectors` is required when the job first expands onto a node;
for a node already running a learner, add collectors with `rollout add`. Multiple
GPUs can be listed in one operation.
Adding an already active GPU is a no-op; removing an absent learner is an error.
The GPU list must be nonempty and at least one learner must remain in the job.

Removing a node's final learner and collector during training has no coordinated
operation. Shrinking its last learner while collectors remain is refused; stopping
its last collector first can exhaust node-local replay before the learner reaches
the update boundary required for shrink, stalling the whole cohort. Do not use
separate collector-removal and learner-shrink commands as a node-cleanup recipe.
Keep collection on every learner node until the complete experiment is stopped
with `dex_scale stop NAME --servers localhost:8000`. The same limitation applies
to the embedded Python API.

The refusal message still says to “remove them first with `rollout remove`”;
that advice is superseded by the stop-the-experiment guidance above.

The CLI finds the job through existing server discovery and sends the transaction
to its coordinator. If discovery does not include that server, pass the existing
`--servers HOST:PORT` option to select where to look for the job. The target
`--server` address must be reachable from the coordinator.

Inspect the current job with `dex_scale status NAME --servers localhost:8000`.
An elastic coordinator reports all committed learner placements, including remote
servers, alongside its active/starting rollout GPUs. For example:

```text
elastic_ant_20260928_120000
SERVER          LEARNER GPUS    ROLLOUT GPUS
localhost:8000  cuda:0, cuda:5  cuda:0
gpu-b:8000      cuda:5          cuda:5
```

Add `--json` for a single document with `run_name`, `experiment_name` and a
`servers` array of `{server, learner_gpus, rollout_gpus}`. GPU columns list unique
placements, not the number of rollout processes sharing a GPU. Rollout placement
comes from the orchestrator's active requests; stopped, failed and reaped requests
are excluded. Membership changes appear after commit. This query uses the existing
control endpoint and adds no training-loop work.
For fixed multi-server jobs, pass every participating server with `--servers`;
incomplete membership is reported as an error. Plain `dex_scale status` retains
the cluster overview, and `dex_scale status experiment.py` retains dependency checks.

An embedded orchestrator exposes the same blocking operation after startup:

```python
run.resize(gpus=["cuda:5"])
run.resize(server="gpu-b:8000", gpus=["cuda:5"],
           collectors=["cuda:5"], task="Isaac-Ant-Direct")
run.resize(gpus=["cuda:5"], shrink=True)
```

Omitting `server` selects the coordinator's server. Successful calls return status
only after admission and departing-owner drain. A no-op does not advance the
membership generation.

Resize is coordinated, not instantaneous. Existing learners keep training while
the joiner starts and validates its allocation. At an agreed iteration boundary,
training pauses for state transfer and communication setup. The new learner count
and replay capacity become visible together after admission. A successful return
does not mean the enlarged cohort has completed its first update: the new replay
shard starts empty and must receive enough collection to train.

The HTTP operation is `POST /experiments/NAME/learner/resize` on the coordinator:

```json
{
  "operation_id": "a-unique-operation-id",
  "expected_generation": "1",
  "server": "gpu-b:8000",
  "gpus": ["cuda:5"],
  "collectors": ["cuda:5"],
  "task": "Isaac-Ant-Direct",
  "shrink": false
}
```

Read `expected_generation` from `learner status` immediately before submission.
Omit `server`, or use `null`, to resize the coordinator's server. `shrink` defaults
to `false`; set it to `true` to remove the listed learners. `collectors` and
optional `task` admit collection with a node's first learner; omit `collectors`
when the node already has learners and when shrinking. The CLI supplies
the generation and an operation ID. A timed-out request has an unknown outcome;
query status before issuing a new operation. Status exposes operation phase,
membership, actual per-server GPU placement, PIDs and replay totals. Operation ownership lives in the running
coordinator and is not recoverable after its process dies.

## Capacity and training semantics

Initial `capacity_slots` is divided by `len(learner_gpus)`. That per-shard
capacity stays fixed for the run. In the example, capacity changes from 16,384 to
32,768 to 49,152 slots as the learner count grows from one to three. One slot holds
one environment horizon. Shrinking discards departing shards' resident replay;
surviving replay is neither copied nor reallocated. Regrowth creates a fresh shard.

Per-learner batch size stays fixed, so global batch grows with learner count.
Learning rates and schedules do not automatically rescale. A joiner restores the
current completed-update count, weights, optimizer, target networks, normalizers,
schedulers and enabled AMP scalers. Only joiners load that state. Publication
cursors belong to each storage lifetime and are never transferred.

Job accounting sums actual shard counters. Admission adds capacity only after
readiness; retirement removes capacity only after successful drain. Final intake
and training counts from retired shards remain in cumulative totals. Earlier work
is never multiplied by the new world size. Intake includes outstanding claims and
can decrease when they are abandoned; it is not a count of unique observations.
See [data-plane metrics](data_plane_metrics.md).

A useful deployment starts with several collectors and one learner. If learning
becomes the bottleneck, add a spare local learner, then capacity on another server.
Collectors claim into the active shards of their node's allocation, colocated shard first. Later, shrink back
to release learner GPUs while surviving learners continue training. More
learners help only when collection and network throughput can feed them.

## Ownership and transition boundary

`ElasticLearnerManager` owns rendezvous and one ordinary `LearnerManager` per
learner. Every learner on a node owns one shard of that node's single replay
allocation (`buffer_name`), on the same `SlotManager` grid a fixed DDP cohort
uses: the grid is sized for `SharedMetadata._MAX_SHARDS` (16) equal shards of
`capacity_slots // initial_learners`, and a shard exists only while its owner
holds its bit in the metadata's present mask. The manager assigns each joiner
the lowest free shard index on its node; the node's first learner creates the
allocation (session, ready flag, policy version counter), later joiners attach.
Remote nodes run that same manager through DexScaleServer's managed-script
API. Node-local GPU locks prevent overlapping managed learners. Startup validates
the configuration, build, schema and loaded NCCL version before asking existing
learners to change membership.

Existing learners vote at an iteration boundary, finish their outstanding reads
and collectives and merge normalizer deltas. The donor (first survivor) publishes
the tensor-free skeleton of its training state on the store before the
transition; after the communicator has grown it broadcasts every tensor to the
joiners over NCCL in 256 MiB dtype buckets (weights, Adam moments, normalizer
statistics), other survivors receive into one scratch buffer, and each joiner
rebuilds the tree and restores it before the reducers are rebuilt.
`LearnerMembership` grows/shrinks the native NCCL communicator and rebuilds DDP
wrappers and reducers without rebuilding the surviving algorithms, Parameters,
optimizer objects or replay storage. The CPU Gloo group is recreated for the new
membership. The default Gloo
group follows the complete membership: DDP's bucket-order and used-parameter
collectives bypass gradient hooks. Gradients use native NCCL, and all dex-rl
collectives share one explicit `DistributedContext`.

Gradient buckets use NCCL's fused averaging without a separate division kernel.
Multiple buckets reuse a communication stream so later backward kernels overlap
GPU transfers; a lone bucket stays on its producer stream and avoids the extra
stream handoff. Producer events, allocator stream tracking and
[CUDA-aware futures](https://docs.pytorch.org/docs/2.11/futures.html#torch.futures.Future.set_result)
preserve ordering without a CPU wait in the gradient hook. A receiver blocks on
coordinator commands through a separate control-store connection; stable training
does no Store polling or snapshot publication. The existing CPU stop vote also
agrees on a notified membership change. Iteration accounting reuses the buffer's
existing report and replaces the end barrier with a counter reduction; it adds
neither an occupancy scan nor another collective. A single learner skips peer
communication. Capacity totals are installed from actual shard snapshots only at
membership commit. Status requests collect fresh CPU snapshots on demand and accept
an owner's final drain if it exits during the request; shutdown
stops the receiver before storage teardown. This uses PyTorch 2.11's Store queue API.

Collectors are ordinary writers of their node's allocation. At each claim they
read the membership epoch (one lock-free integer); when it changed they map the
newly registered shards' IPC handles and drop the deregistered ones under the
allocator lock. Claims take the colocated shard first exactly as in a fixed
cohort (`claim_locality`), so a collector sharing a GPU with a learner spawns no
cross-GPU P2P copy process; only a collector with no colocated shard, or whose
claim spans shards, writes across GPUs. Under the default `require` a colocated
collector never spills into another GPU's shard, so a learner GPU that has no
collector starves and stalls the lockstep cohort: run `claim_locality: prefer`
when learner GPUs are not all collector GPUs. Required IPC read completion fences and
physical cross-GPU transfer costs still apply. The native NCCL Python gradient
hook remains a different integration path from stock DDP; removing resize
bookkeeping does not by itself prove performance parity.

A joiner registers its shard once its IPC handles are published, before the
membership transition; collectors start claiming into it at their next
horizon. A leaving owner marks its shard draining (no new claims), waits for
FILLING claims in it to finish or be swept, frees the shard's resident data,
deregisters it, waits for writer mappings to drop and withdraws its policy
export. Collectors attached to that owner's policy re-attach to another rank
before they detach the shard. The allocation's metadata, counters and session
survive the departure. Pending trailing rows keep their original shard. Survivors
resume only after departing clients drain and their processes exit.

Data never crosses nodes, so a node serves the job only with both roles
present: `learner resize --server HOST:PORT --gpus cuda:N --collectors cuda:M [...]
[--task T]` is how the job expands to a node it does not occupy yet (a resize
to a new node without `--collectors` is refused). The collectors are submitted
first and attach when the node's allocation appears; if the learner admission
fails they are withdrawn. The joined learner has an empty shard until those
collectors deliver their first horizon, and the cohort trains in lockstep, so
expanding to a new node pauses training for the collectors' startup (a fresh
Isaac Sim worker and environment build take several minutes); expand when such
a pause is acceptable. Shrinking a node's last learner while the job still
has collectors there is refused. Removing those collectors first is not a safe
cleanup sequence: the node can stop reaching resize boundaries once replay runs out.
A remote learner owns shard 0 of its own node's allocation and is fed only by
collectors on that node:
`dex_scale rollout add NAME --servers COORDINATOR --server HOST:PORT --task T --gpu cuda:N`
discovers and claims an idle worker on that node's DexScaleServer and submits
the collector there; it writes into that node's allocation and publishes its
environment info on that node. The coordinator reaches a remote collector only
through its worker's HTTP endpoints (status, interrupt), so no node-local
heartbeat or marker files are consulted for it; `rollout remove --server`
resolves a GPU index within the named node. Restart discovery stays node-local.
Keep at least one learner and active collection on each participating node until
the experiment stops; the current resize API has no coordinated node teardown.

Each elastic script submission has a unique identity. Shutdown and manual removal
interrupt only that submission, with the identity checked under the worker's lock.
A delayed stop from an old job cannot interrupt a new script on the same worker.

The original learner can leave. At that boundary it saves a recovery checkpoint
and flushes its W&B run before the first survivor takes over reporting. Checkpoint
best scores and smoothing history, including custom bucket keys, carry over; the survivor resumes the same W&B
run and keeps its own training state. Checkpoint files already written remain on
their original host unless the log directory is shared. New checkpoints are saved
by the new owner; a handoff never writes the training-complete marker.

Failed preparation cleans up only joiners and preserves the running cohort.
Prepared acknowledgements do not override cancellation or a learner's exit.
If joiner cleanup cannot be confirmed, the cohort is fenced for recovery.
Once the membership request is published, failure fences and stops the cohort;
there is no partial rollback or automatic retry. Shutdown attempts every learner
even if the control store or another learner's stop fails.
Remote cleanup falls back to DexScaleServer when the control store is unavailable;
stopping its helper alone does not confirm that the learner child exited.
An incomplete stop remains `recovery_required`. Forced cleanup is not a successful
client drain. `learner restart` remains a separate destructive replacement control
for fixed-topology jobs and is rejected for an elastic cohort.

## Requirements and current limits

- A loaded NCCL runtime with `ncclCommGrow`, version 2.29 or later. Set
  `DEX_SCALE_NCCL_LIBRARY=/path/to/libnccl.so.2` when it is not on the library path.
  The runtime checks the actual library independently of PyTorch's build version.
- Matching paired dex-scale/dex-rl builds and configuration files on every server.
  The coordinator's advertised address must be
  reachable. Set `GLOO_SOCKET_IFNAME` to each host's exact reachable interface.
  NCCL exclusion/prefix filters are not valid Gloo interface names.
- Eager dex-rl PPO, SAC and TD3. Compiled/captured training, FSDP, DAgger and
  stream-local `return_std` accumulators are not supported for resize.
- Live `learner modify`, collector-owned running reward statistics and persistent
  recorder attachment currently require fixed learner membership. Combining them
  with elasticity is refused before submission/application; their control groups
  and allocation/session ownership do not yet migrate with membership.
- Launch begins on one node. Remote nodes join through `resize`; the fixed
  multi-node torchrun launch is not an elastic launch. At least one learner is required.
- Collectors write only to their node's replay allocation. `dex_scale rollout
  add|remove|status NAME --servers HOST:PORT` addresses the coordinator; a placement
  `--server HOST:PORT` selects another participating node. Adding a collector
  there requires a learner of the job on that node. Use `learner resize
  --collectors` to admit both roles on a new node. Membership records explicit
  placements; there is no separate count-based allocator or predeclared pool of
  future servers.
- Retiring all local collection leaves the current launch without active collectors.
  Training can exhaust remaining replay. Resizing requires learners to reach a
  training boundary; idle persistent workers need new scripts to resume collection.
- No coordinator restart recovery or automatic recovery from failed GPU/native
  collectives. Training state reaches joiners as NCCL broadcasts on the new
  communicator (256 MiB buckets, GPU to GPU); only the tensor-free skeleton of
  the state goes through the control store, before the transition.

## Collectors on the go

Collector and learner counts are independent, and collectors change through the
orchestrator's control channel, never by writing scripts behind its back:

```bash
dex_scale rollout status NAME --servers localhost:8028
dex_scale rollout add NAME --servers localhost:8028 --task Isaac-Ant-Direct --gpu cuda:3
dex_scale rollout add NAME --servers localhost:8028 --task Isaac-Ant-Direct-v0 --gpu cuda:3 \
    --per_task_args env.episode_length_s=12
dex_scale rollout remove NAME --servers localhost:8028 --gpu cuda:3
```

`--servers` must resolve the job on exactly one coordinator. `--server HOST:PORT`
selects a remote node already running a learner of this job; omission targets the
coordinator's node. Collectors always write into their selected node's replay.
`add` checks the task first (free slot, matching per-task args), picks an idle
collector worker on the GPU, claims that GPU for the run (409 if another job owns
it), submits the rollout script with the run's shared task args and the task's
per-task args, then holds the request for `--wait` seconds (default 90) until the
collector writes its post-setup heartbeat. Merely executing the script is not
successful admission. A collector that fails at startup (unknown task, bad
override, GPU fault) answers the add request with the worker's error text and is
removed after worker idle is confirmed; an unconfirmed cleanup keeps its claim and
supervision. A wait that expires returns it as `starting` and the monitor
takes over. Admitted collectors are monitored and restarted like authored ones, on
their own GPU. `remove` interrupts the script, keeps the worker loaded and releases
the GPU claim once no collector of the run remains on it. Rollout indices are never
reused, so re-admitted collectors keep distinct seeds and metric slots. A collector
may share a learner's GPU. Elastic and fixed-membership jobs use the same commands.
Only authored tasks are owed collectors: an admitted task whose collectors all fail
is dropped and training continues, while an authored task losing its last local
collector still ends the run.

A **new task** needs a reserved slot: `ExperimentConfig.max_num_tasks` sets the task
one-hot size (the learner's observation width) above the number of authored tasks and
runs the multi-task orchestrator even for one authored task. The slot's metric labels
stay `Info/task_N/...` for the storage lifetime; a task's `--per_task_args` are fixed
for the run once declared, including an initially empty override list. Omitted
`--per_task_args` inherits that list. Without a free slot `add` answers 400. Removed
or failed tasks do not surrender their slot for reuse by a different task.

For **multi-node jobs**, additions are limited to tasks declared at launch. Every
node uses that same ordered task map; unknown names are rejected before claiming a
GPU. Reserving spare width does not provide distributed task admission. Single-node
jobs may introduce new names in reserved slots. Remote learner admission does not
add a second collector coordinator.

Before attaching replay or policy IPC, collectors compare observation/action/state
shapes, observation grouping, observation metadata and info-tensor declarations with the existing env-info
publication. Incompatible schemas fail startup without replacing the publication or
writing replay. Collector extras must also fit the learner's sealed metadata:
a collector of a seeded or admitted task must report that task's sealed extras, and a
new task reporting teacher-observation statistics or other agreement keys that differ
from the seal is refused before attachment. A new task's own task slots are accepted
and leave the sealed extras unchanged. Remote collectors and learners carry this seal to
a publication scoped by the existing run identity, including when collectors publish
before any learner helper. The replay allocation name is unchanged. Metadata remains
valid across shrink/regrowth of that job; a subsequent job reusing the buffer name gets
an independent publication, so old seals cannot constrain it. Small remote metadata
and lock files may remain after job exit. Every elastic collector also compares its
task's extras atomically in the existing job TCPStore before publishing locally.
The first accepted record establishes the task baseline for all nodes, including
tasks first admitted after seeding. Local-first, remote-first and simultaneous
admissions use the same path. Schema and immutable-seal validation precede the
Store comparison; a disagreement or unavailable Store refuses publication, without
a local-only fallback. This startup-only check survives learner shrink/regrowth
and collector reconnects for the job lifetime, with no per-step traffic.
Matching dimensions cannot establish that two tasks have the same
physical meaning; compatible observation/action semantics remain the author's contract.

Collector mutations and monitor recovery share a control-plane lock. Admission waits
release it so health checks can progress; concurrent lifecycle commands receive 409.
Timed-out submissions retain supervision and the GPU claim until the exact invocation
is observed and cleanup is confirmed (an idle worker alone does not prove rejection),
and interrupts identify the exact dynamically submitted script. Failure causes for
removed collectors remain available through `dex_scale journal --name NAME`.
These checks add no per-step communication or GPU synchronization.

Each add/remove has an operation ID. After a lost reply, the CLI queries
`dex_scale rollout operation NAME --operation_id ID --servers HOST:PORT` rather
than resubmitting the mutation. The coordinator retains 256 operation records in
memory. A missing or expired record leaves acceptance unknown; inspect rollout
status before issuing a new mutation. IDs cannot be reused with different payloads.

Replay is node-local: remote learner-only nodes are unsupported. Growing onto a
new node must admit collectors there. Removing its final learner is refused while
collectors remain, but removing those collectors first can stall the cohort as
described above; there is no supported coordinated node-removal operation.
This also applies to the original coordinator node.
Shard-metadata layout changed; restart learners and collectors together when upgrading.
Idle P2P children flush pending copies before exit; no CUDA primary contexts are reset.
A shard retirement timeout or exception aborts teardown before closing storage or
unlinking node metadata. It does not publish a successful drain receipt; the
coordinator fails the resize and fences the cohort instead of continuing against
an unconfirmed retirement.

For a lost remote collector submission reply, removal and reconciliation query
that worker's `/status` with `script_name` and `since`. The worker reports evidence
for that invocation (`running`, `queued`, `completed`, `failed`, or `unknown`).
Completion evidence is checked on the worker's filesystem, not the coordinator's.
An idle worker without invocation evidence still leaves the claim held. These
queries run only during submission recovery, not in the collection hot path.



## Validation

`tests/test_elastic_job.py` exercises ordinary learner subprocesses with synthetic
collectors through grow/shrink cycles. Its remote loopback cases are skipped:
separate learner nodes require distinct node-local allocation namespaces and local
collectors. They are not evidence of multi-host validation. Logical windows remain
single-shard and cannot use a multi-shard elastic allocation.

CPU tests cover admission rollback, operation-journal deduplication, PID collisions
across nodes, explicit remote setup readiness, unconfirmed-stop claim retention,
and policy withdrawal before shard drain. Local two-GPU synthetic training passed
1 → 2 → 1 → 2 with shared and frozen policies, one and three collectors, and
retirement of the original policy/checkpoint owner. GPU shard tests cover live writer
attachment, direct colocated writes, joins, retirement and detachment. These tests
do not establish end-to-end multi-host NCCL resize performance.

`tests/test_elastic_nccl.py` covers PPO/SAC/TD3 state agreement, normalizer history,
model/parameter and optimizer object/storage identity, checkpoint restoration only
on joiners, late process admission, removal of original rank zero
in the embedded runtime, release of replaced DDP wrappers, single/multiple-bucket
stream ordering and fused averaging in FP32/FP16/BF16, DDP bucket-order/unused-parameter
regressions, and scalar/object control collectives across membership generations.
CPU tests cover blocked command delivery, staggered resize requests through the
existing Gloo boundary vote, stable policy ownership, topology, membership preflight, operation fencing, routing,
accounting, transport validation, slot reservations and CLI/API contracts.

The 20 GPU cases pass with PyTorch 2.11, NCCL 2.29.7 and two RTX A6000 GPUs on one
host. A separate two-layer Adam probe recorded unchanged allocated, reserved and
driver-reported process GPU memory over five shrink/regrow cycles.

A matched DDP probe loaded `DistributedContext` directly from dex-rl `develop`
at `e76e387e4ddbc29197bbf9d8ed169d7ba758c1e7`, with the same runtime, inputs and SGD
settings. Before the single-bucket stream optimization, median milliseconds per
update were 0.415/0.412/0.448 for a three-layer, 256-wide MLP (batch 1,024),
5.375/5.383/5.386 for an eight-layer, 1,024-wide MLP (batch 128, 100 MiB buckets),
and 5.157/5.161/5.181 with 4 MiB buckets (develop/fixed-feature/elastic).
Six alternating trials used 100 warmup and four batches of 200 measured updates;
no external GPU compute processes appeared at trial boundaries. Final allocated
GPU bytes matched across paths. The small-model penalty was about 33 microseconds
per update, motivating the single-bucket optimization. Follow-up measurements of
that optimization encountered unrelated GPU jobs and do not establish parity.

These probes exclude replay, policy publication, iteration coordination and
simulation. Neither removing resize bookkeeping nor passing the lifecycle tests
proves zero steady-state overhead or simulator FPS parity. A clean matched
comparison with elasticity both disabled and enabled is required before claiming
that parity.

Physical multi-host operation, growth beyond two learners, simulator collection
and transport throughput still need qualification. These tests establish lifecycle
and training-state behavior, not learning quality after a global-batch change.

```bash
DEX_SCALE_TEST_NCCL=/path/to/libnccl.so.2 \
LD_PRELOAD=/path/to/libnccl.so.2 \
GLOO_SOCKET_IFNAME=lo NCCL_DEBUG=WARN \
python -m pytest tests/test_elastic_job.py tests/test_elastic_nccl.py
```

Use a compatible dex-rl checkout on `PYTHONPATH`. `lo` is only for single-host
tests. DexRL must provide the distributed-context and training-state contracts
used by this runtime; an older checkout without them cannot run these tests.

### Control failures and collector health

Resize errors include their exception type and message. A missing remote helper
is reported as exited, but learner cleanup still requires its child exit record;
a missing script alone does not authorize releasing its resources. Cleanup waits
for both records within the existing timeout.

Worker health monitoring recognizes timestamped completed/failed scripts. A
previously running collector whose worker stays idle without a completion marker
for 30 seconds is failed and enters the existing recovery policy. A completed
script remains stopped; this does not enable automatic restart of externally
stopped collectors. Explicit collector removal retains supervision until its
worker reports idle with an empty queue; an interrupt or confirmation failure
leaves the request tracked.

An executing admitted script remains starting until its setup heartbeat arrives.
The configured startup budget bounds that wait. Lost submission replies are reconciled
by exact script identity; terminal markers permit confirmed cleanup and claim release.

Task admission can append scalar Info reports. A collector initially uses the
published fields and submits its additional declarations to the local learner
session. It keeps producing replay while that request is pending, so a new node's
empty replay cannot deadlock admission. Pending fields are not backfilled.

At the existing CPU boundary vote, all learners agree on the same reporting
union, prepare missing scalar storage, then acknowledge the commit. The collector
attaches the additions between horizons. Existing tensor addresses, replay rows,
policy inputs/outputs and algorithm TensorSpecs are unchanged. Existing collectors
need not reload; missing fields contribute zero counts. Changing an existing
field's dtype, shape or meaning, or adding per-environment Info payloads, is refused.
Allocation/commit failures stop the cohort rather than run mismatched reductions.

Learner resizing temporarily holds schema updates at a cohort boundary. A joining
learner receives the committed scalar declarations before exporting its shard;
queued proposals resume after resizing. Failure to release that hold stops the
cohort; the manager must not report ready while admission may remain blocked.
This also covers collectors on remote nodes: proposals and receipts are node-local,
while schema agreement includes every learner. No new CLI option is required for `rollout add` or `rollout replace`.

A script reporting CUDA illegal memory access or a device-side assertion records
its failure and exits the worker process. Clearing a stage cannot repair that CUDA
context. The worker pool's existing restart policy controls process replacement;
ordinary configuration errors remain recoverable on the same worker.

Remote elastic collector submissions carry the running learner's authoritative base
metric schema. They publish those declarations before learner attachment, regardless of
which collector finishes building first. A conflicting pre-existing publication
is refused; it cannot silently replace the authoritative declarations.

If every collector on a learner node fails and exhausts recovery, monitoring
signals experiment failure before dropping admitted-task records. Remaining
collectors on that node, pending retries, and replacements held for operator retry
prevent this check from firing. This does not shrink the learner cohort.

Ordinary scalar Info reports carry a per-field `contributed_rows` count. A collector
adds one count only for a step that supplied that field; a reported zero counts,
while a missing field does not. Learners sum numerators and counts across ranks
before dividing, so collectors that omit a field cannot dilute its mean. Intervals without contributions omit the field from new log entries. Episode returns and lengths
continue to use episode counts. These are reported-step means, not environment-
count-weighted means for heterogeneous collector sizes. This applies to every
dex-rl run, not just admitted tasks. Dense fields retain their previous values;
sparse fields change from horizon-step means to reported-step means, so their
W&B curves across this change are not directly comparable. Each ordinary scalar
field also gains a float64 contribution-count column.

Presence is tracked in a reusable CPU mask and uploaded at horizon flush, using
the existing aggregate completion fence. This adds count storage proportional
to scalar field count times horizon length, not replay capacity; it adds no
per-step CUDA synchronization or distributed collective. Schema allocation, IPC
attachment and agreement run only at admission; steady state reuses the existing
CPU vote. Admission synchronizes initialization of the new CUDA allocations once;
IPC attachment requests only the missing names and waits outside the replay allocator lock. An added float32 value
and float64 count use `12 * horizon_length` payload bytes per storage owner,
plus allocator overhead, collector accumulators and temporary reporting buffers.
More reported fields also increase aggregation work and the existing reduction's
payload; unchanged schemas add no such work. Scalar storage grows with unique
admitted fields and lasts until the allocation closes; removed tasks do not
reclaim or reassign field meanings.

Admission tests cover sparse contributions across two/three Gloo ranks and
cohort-wide propagation of allocation, export and receipt-write failures. The
CUDA IPC test checks unchanged replay addresses, repeated-attachment allocation
stability and return to the owner's initial live allocation after close. These
checks do not establish end-to-end FPS or physical multi-host NCCL performance.
The IPC handshake now includes an explicit tensor-name selection. Deploy this
protocol by restarting owners and collectors together once; mixed-version IPC
owners and clients are unsupported. Subsequent
scalar admissions do not restart learners or discard replay.

When a field has no contributions in a reporting interval, it is omitted from
that interval's logs; the last value is not emitted again and missing data is
not reported as zero. A contributed zero is still reported. Removing the last
collector producing a field retains its schema entry and scalar allocation until
allocation teardown, without accumulating stale values or counts. Reporting
resumes if a later collector produces that field. W&B may retain the last value
in its summary even though no new history points are emitted.

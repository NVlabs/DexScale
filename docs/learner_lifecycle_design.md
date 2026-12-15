# Simulator and learner lifecycles

Simulator reuse and learner restart have different resource lifetimes:

| Operation | What stays alive | What is released or recreated |
|---|---|---|
| Another rollout script with `rollout_stage="reuse"` | Worker, compatible context/stage, native physics and Newton physics graph | Environment/asset/sensor wrappers, image buffers, task/Fabric graphs and rollout |
| `dex_scale learner stop NAME` | Running rollout scripts and their environments | Learner processes, replay allocations and policy exports |
| `dex_scale learner start NAME --checkpoint PATH` | Running rollout scripts and their environments | Fresh learner processes and replay/policy allocations |
| `dex_scale learner restart NAME --checkpoint PATH` | Running rollout scripts and their environments | All learner ranks, replay allocations, policy exports and client attachments |
| Final experiment shutdown | Persistent worker process and its last successful simulation, if the pool remains running | Rollout scripts stop; learner allocations are released |

Learners run as ordinary subprocesses. Each learner owns its CUDA replay storage
and policy exports. CUDA IPC references depend on that exporting process, so
rollouts release those references before the owner exits and attach to the next
learner's new allocations. Environment discovery remains available across that
restart.

## Reusing a simulation between rollout scripts

`NodeConfig.rollout_stage` accepts `"fresh"` (default) or `"reuse"`. The launcher
passes it through `--rollout_stage` to `RolloutManager`:

- `fresh` submits `reuse_sim=false, create_new_stage=true`. The worker clears any
  retained context and creates a new stage before the script starts.
- `reuse` submits `reuse_sim=true, create_new_stage=false`. The rollout compares
  the requested build with the hot context's recorded build. For supported
  environment layouts, a compatible build adopts the context; a different task
  or configuration logs the differences and rebuilds from a fresh context.

Both modes leave the successful rollout's context, stage prims and timeline intact
while the persistent worker waits for another script. Environment Python objects
and tensors, replay and policy IPC clients are released. The next script's setting
decides what happens to the simulation; a fresh first run can therefore supply
the stage for a later reuse run. Simulator-owned physics and rendering allocations
remain resident while idle, so process GPU memory is not expected to return to zero.

Operators can override the stage setting on every node without editing a config.
In this example, replace `YOUR_ENTITY` with your W&B username or team, or use `--set wandb=null`
to disable logging. The shipped experiment's entity placeholder must be replaced.

```bash
dex_scale launch experiments/configs/shadow_hand_sac.py \
    --servers localhost:9000 --rollout_stage reuse --set wandb.entity=YOUR_ENTITY
```

`--rollout_stage fresh|reuse` takes precedence over `--set`. Omitting the flag
preserves the config's per-node values. Keep the worker pool running and use
`reuse` on subsequent experiments to adopt a compatible stage on the same worker.

The direct HTTP `/submit` API applies the same defaults: `reuse_sim=true` implies
`create_new_stage=false` when the latter is omitted. `create_new_stage` replaces
the stage before the incoming script starts, never after it finishes. Explicitly
enabling both is rejected. Filesystem queue files carry these settings as leading
marker comments; conflicting markers are moved to the failed directory with an
error description.

HTTP submissions publish complete queue files atomically and notify the worker
for its next application frame. The polling interval applies to filesystem-only
submissions; publish those by renaming a completed file into the queue with a
`.py` extension so the worker cannot discover a partial write.

The DexRL reuse guard compares the inputs used to construct the environment:
resolved `env` and `obs_groups`, `env.*` overrides, environment count and device.
It also compares the effective physics and camera-renderer presets after resolving
experiment overrides over worker defaults. Changing either requires a fresh stage.
`seed` may change. Includes, interpolation and config transforms run before this
comparison, so an algorithm setting that derives a different environment still
requires a fresh simulation. Changing the learner's update budget, optimizer or
policy settings alone allows reuse; each job builds new policy and rollout wrappers.
Scalar numeric (excluding booleans) parameters under the task's `reward_cfg` or `rewards`,
and `episode_length_s`, can change without rebuilding the retained stage. This
applies to YAML and `env.*` CLI overrides: the reuse comparison allows these computation
edits, while the factory still receives their new values. The normal environment
constructor and graph finalization run inside `reuse_stage()`, creating fresh
computation objects. These namespaces must describe computation only; tasks must
not derive physical scene construction from reward parameters.
The reward namespaces above cover Isaac Lab manager `rewards.*` and the fleet
branch's legacy graph `reward_cfg.*`. Current Dex program-environment
reward weights under `adr_custom_cfg_dict` or `static_params_dict` remain
structural and require a fresh stage. Boolean and numeric values remain distinct. Mapping-valued overrides
retain their paths in the fingerprint: replacing a mapping and editing a leaf can
affect typed configuration defaults differently, so switching those forms rebuilds. The fingerprint folds `env.*` tokens through
dex-rl's public `apply_overrides`, just as environment construction does.

Structural reward edits (functions, body-name lists), unknown environment fields,
sensors, observation layouts, physics and scene settings remain guarded. This is
a between-rollout edit, not mutation of a running environment. A changed observation
or policy schema is also outside the learner-only restart contract.

The base guard for other rollouts compares task, configuration path, overrides,
environment count and device; it does not detect edits to a file at the same path.
Subclasses with resolved environment inputs should expose them through
`_reuse_build()`.

Compatible reuse leaves scene prims, the running physics model and solver intact,
including Newton's captured physics CUDA graph when enabled. `sim_lifecycle.create_or_adopt_env()` calls the full environment
factory inside the native `SimulationContext.reuse_stage()` context manager.
The ordinary task, scene, manager, asset and sensor constructors run. Isaac Lab's
scoped flag suppresses USD spawning/cloning and native physics reset/start/capture;
new wrappers initialize against the running backend. Normal environment resets and
randomization still run. Default construction outside
that scope keeps its existing behavior.

Assets, sensors and terrain importers register weakly with the simulation when
constructed. `initialize_pending_views()` initializes assets before dependent
sensors and includes nested owners created during initialization. Scene membership
is not required, and temporary spawning wrappers need not remain alive. Existing
clone plans remain simulation-owned; new configs resolve their spawn paths without
replacing the native plan. Reuse checks required existing prims without taking a
full stage inventory. The caller must preserve the stage layout and physics settings.

At job completion, `release_environment()` calls `env.unwrapped.detach()`. Native
detach releases registered owners, callbacks, camera consumers and the environment's
control window while retaining the viewport, renderer and running physics. Owner
`close()` methods drop references without resizing or zeroing borrowed arrays.
Dex-scale then drops the old environment and task graph references. It deliberately
does not invoke the environment's full `close()`, which ends in Isaac Lab's
`DirectRLEnv.close()` and clears the simulation instance. Full simulation teardown
remains the path for fresh replacement, failed scripts and worker exit.

PhysX creates fresh asset views from its retained native simulation view. Newton's
physics manager owns the raw actuator, telemetry and articulation-ordering arrays
captured by its physics graph; fresh wrappers bind to those addresses after layout
validation. Old asset/data/sensor wrappers and image outputs are not retained by
that handoff. Renderer and sensor-read graphs may be rebuilt for new image buffers.
Environment-owned computation, including Dextrah's DexTensors graph and Fabric
controller graph, is also reconstructed and should be measured separately from
simulator physics initialization.

Direct Isaac Lab callers enable reuse before constructing the first environment.
Here `rollout_actions` is a nonempty iterable of normal, device-appropriate task actions:

```python
cfg.sim.enable_stage_reuse = True
env = gym.make(task_id, cfg=cfg.copy())
env.reset()
for actions in rollout_actions:
    env.step(actions)  # Completes Newton's initial deferred physics capture.
sim = env.unwrapped.sim
env.unwrapped.detach()
del env
with sim.reuse_stage():
    env = gym.make(task_id, cfg=cfg.copy())
```

The scope requires running, detached physics. It restores its flag on exit; a
failed constructor taints the context and requires a fresh simulation. Newton's
initial deferred graph capture must complete before detach or reuse.

A failed script can fully tear down its context. Worker exit always tears down
the retained simulation. A teardown failure that leaves the context live propagates
rather than allowing a new stage to coexist with it.

Simulation reuse releases environment objects after each script and rebuilds them
when the next script starts; episode state does not carry across that operation.
Learner restart below keeps the existing rollout
script and environment alive instead.

### Environment support and limitations

The native implementation targets Isaac Lab `v3.0.0`
`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` without prerequisite reverts.
Use the portable patch and current
[installation order and verifier requirements](../patches/README.md#workspace-patch-order).
An unpatched
installation lacks the required `reuse_stage()` and `detach()` APIs.
Dextrah's lifecycle changes build on its native host-array clone planner and add root preparation
for both environment drivers and safe close after detach; constructor optimizations
alone do not provide those hooks. On `v3.0.0`, Dextrah also needs its Isaac Lab v3
port, which
builds its clone plans with the v3 `ClonePlan` API. Obtain these changes from the Dextrah repository.

Persistent rollout builders enable `SimulationCfg.enable_stage_reuse` before the
first environment is built, including a fresh request. The backend snapshots
supported physical properties of registered owners initialized before initial
startup events and restores them before reconstruction. This prevents their
randomization from compounding across experiments. Physical assets initialized
after that capture are outside the restoration contract; owner cleanup still applies.
Direct Isaac Lab callers must enable the flag explicitly; standalone jobs leave
it disabled by default and avoid snapshot allocation.

- Direct, Manager-Based and Multi-Agent environment constructors use the native
  scope. Asset/sensor base classes and rigid-object collections register their
  owners independently of `InteractiveScene`; custom owners must use the native
  registration and local cleanup APIs too.
- Geometry, clone routing, physics configuration and Newton decimation must remain
  compatible. Arbitrary task code that directly edits USD or explicitly rebuilds
  physics is outside the guard. Generated terrain requires an explicit, unchanged
  `terrain_generator.seed`; reuse refuses an implicit seed before generation.
  Custom procedural geometry must also preserve matching origin and size metadata;
  allowing a task seed change does not establish that compatibility.
- Newton reuses its captured actuator/order buffers and existing contact, IMU and
  frame-transform registrations. Changed sensor sites or graph-buffer layouts fail
  instead of silently rebuilding the physics graph.
- PhysX reuse rejects the optional Newton actuator runtime's captured graphs.
  For explicit actuators using that path, configure `use_newton_actuators=False`
  before the initial build. Implicit-only PhysX actuation does not create that
  runtime and does not require changing the flag.
- PhysX keeps compliant-contact settings unchanged. Mutating their values or
  stiffness/damping combine modes requires a fresh simulation; observed changes
  reject reuse. Friction-combine-only mutation is unsupported because no native
  getter exposes that mode for detection or restoration. Material randomization
  is unsupported for views containing compliant contacts or non-average observable
  combine modes. Unchanged materials are left untouched because the ordinary setter
  clears damping and modes. That setter may also reset the unobservable friction
  combine mode; preservation of a nondefault value during restoration is not guaranteed.

PhysX raw asset acceleration reflects the last solver step, including after a
pose/velocity reset. IMU/PVA reset paths suppress that history until their next
update; tasks reading raw asset acceleration must account for it.

See [current simulator validation](#native-simulator-validation) for the exercised
environment types and measured limits. These results do not establish support
for every task, sensor or terrain configuration.

## Operator commands

Learner control names one experiment's complete learner cohort: all of its node
ranks and every local DDP rank. One node can own several learner GPUs. Supply
every participating DexScaleServer in `--servers`; commands refuse a missing node,
duplicate node rank, mixed runs, or ambiguous experiment name before changing a
learner. Names match exactly. Use the timestamped run name from `dex_scale status`
when several runs share an experiment name. Without `--servers`, local discovery
provides the servers to inspect.

```bash
# Inspect a running experiment; --json is suitable for automation.
dex_scale learner status ant_training --servers node-a:9000 node-b:9000 --json

# Stop all learner ranks. Rollout scripts and environments remain loaded.
dex_scale learner stop ant_training --servers node-a:9000 node-b:9000

# Resume later from a checkpoint, with fresh replay/policy allocations.
dex_scale learner start ant_training --checkpoint /checkpoints/latest.pth \
    --servers node-a:9000 node-b:9000

# Or explicitly reset training state instead of restoring a checkpoint.
dex_scale learner restart ant_training --fresh_start \
    --servers node-a:9000 node-b:9000

# End the experiment, including waiting rollout scripts.
dex_scale stop ant_training --servers node-a:9000 node-b:9000
```

`start` requires every learner process to have exited after a verified drain.
`restart` combines stop and start. These operations release and recreate buffers;
consumption-only pause/resume, which would preserve learner processes and buffers,
is not implemented. Checkpoint paths refer to files
on the learner servers, not the machine invoking the CLI; the same checkpoint
must exist at that path on every participating node. The CLI neither uploads
checkpoints nor changes the launch's task, model schema, environment count or
topology. Restoring an incompatible checkpoint can still fail during learner
construction; existence validation alone does not prove model compatibility.

`start` and `restart` accept `--config PATH` for a learner-only YAML overlay. Place
the same settings at that path on every learner server. Preparation compares
digests of the validated contents across all nodes before stopping or starting
any learner; formatting and mapping order do not affect that comparison.
Different settings abort preparation and leave the learner processes unchanged.
The overlay is also checked again before the replacement loads it. It overlays
the original experiment settings and `task_args`; it is not a replacement experiment config.
For DexRL, an example is:

```yaml
algo_cfg:
  num_updates: 2000
  optimizer:
    lr: 0.0002
```

```bash
dex_scale learner start ant_training --fresh_start --config /configs/learner.yaml \
    --servers node-a:9000 node-b:9000
```

Each learner explicitly permits training settings;
environment, model, observation normalization, rollout horizon, replay layout and
topology changes are rejected. Rollout scripts keep their existing configuration.
When restoring a checkpoint, its optimizer and scheduler state is authoritative
and may replace the new learning-rate setting; `--fresh_start` uses the newly
configured optimizer settings.

For trials changing other settings (such as target tau, policy delay, n-step
returns, entropy tuning, distributional support, networks or sigma), stop the
experiment gracefully and launch a **new experiment** on the live server:

```bash
dex_scale stop OLD_RUN --servers node-a:9000
dex_scale launch trial.py --servers node-a:9000 --rollout_stage reuse
```

Wait for the old rollout requests to finish before launching the trial. The new
experiment constructs fresh learner/policy state and environment wrappers with
its own schema. Compatible simulator state can be reused; incompatible physical
settings trigger a fresh build. This does not resume the old learner or migrate
checkpoint tensors across different network shapes. Use the full server list for
multi-node runs. Ant and Dextrah have stage-reuse validation; Shadow Hand has not
been validated for this workflow. The restart overlay deliberately remains narrow
because existing collectors keep their configuration and IPC schema.

Lifecycle commands return a nonzero exit code on failure. With `--json`, stdout
contains one JSON document: successful commands have `status: "success"` and a
`learners` list containing a `server` plus each node's state. Mutations also return
an `operation_id`. Status includes `node_rank`, `node_world_size`, `learner_gpus`,
`learner_pid`, `learner_alive`, `monitor_paused`, `state`, allocation `generation`,
`rollout_stage`, and any active lifecycle operation. `monitor_paused` protects the
orchestrator's monitor during the replacement; consult `learner_alive` and `state`
to distinguish a stopped learner from a replacement still starting.

`--timeout` bounds each control phase, defaulting to 120 seconds for stop and
1000 seconds for start/restart. Under the fleet startup barrier a start can legitimately
take `rdzv_timeout + learner_ready_timeout + pg_timeout` (the phases are sequential; the
orchestrator prints the sum as its learner-ready wait), which at the defaults is 6000
seconds. Pass `--timeout` at or above that sum plus a margin for a multi-node start or
restart, or the command reports an untried "unknown transport outcome" while the operation
is still legitimately `starting`. A client timeout does not cancel the server operation.
It also does not extend the learner's cooperative-stop grace: learner stop
allows 60 seconds before falling back to process signals. Commands do not retry
mutations automatically. Inspect status after a timeout:

```bash
dex_scale learner status ant_training --servers node-a:9000 node-b:9000 --json
```

An interrupted coordinator can leave an operation reservation. Once local
commands have finished, release it using the ID in status or the failed command:

```bash
dex_scale learner abort ant_training --operation_id UUID \
    --servers node-a:9000 node-b:9000
```

Aborting preparation restores the prior monitoring state. Once learners have
stopped, abort leaves rollouts waiting for a later restart; it does not roll back
to the old replay allocation. If a replacement had already started, cleanup must
stop and drain it before releasing its reservation. Busy local commands refuse
abort until they finish.

If only the final completion acknowledgements failed, some nodes may already have
resumed. The CLI does not abort that partially completed cohort. Check status,
then finish the remaining ready reservations with:

```bash
dex_scale learner complete ant_training --operation_id UUID \
    --servers node-a:9000 node-b:9000
```

Already released peers are left alone. A different operation ID is refused.
Final `dex_scale stop` remains available to tear down the whole experiment.
Ordinary budget completion still follows `auto_shutdown_on_complete`; it does not
implicitly park rollout scripts for a later learner.

## Coordinated learner replacement

The CLI uses the existing DexScaleServer HTTP API, which forwards to the running
orchestrator's local control socket. It does not run a new orchestrator or send
signals to a PID discovered through name prefixes. Status uses
`GET /experiments/<exact-name>/learner`. Mutations use
`POST /experiments/<exact-name>/learner/<phase>`:

| Phase | Request fields besides `timeout_seconds` | Effect |
|---|---|---|
| `prepare` | `operation_id`, `intent` (`stop`, `start` or `restart`), `expected_generation`; start/restart require `checkpoint` or `fresh_start: true` and accept `learner_config` | Validate locally, reserve the operation and suspend monitoring |
| `stop` | `operation_id` | Stop and drain this node's learner ranks |
| `start` | `operation_id` | Build fresh allocations, restore training state and wait for local readiness |
| `complete` | `operation_id` | Resume monitoring after a successful start, or leave learners stopped |
| `abort` | `operation_id` | Release the reservation after any required cleanup |

Use the CLI for cohort coordination. A direct HTTP integration must finish
`prepare` on **every node before any stop**, then stop all nodes concurrently.
For start/restart, it starts every node concurrently so distributed initialization can
rendezvous, waits for every node to become ready, and only then completes the
operation everywhere. One operation ID spans the cohort; each node validates its
own preflight allocation generation. There is no background job queue or automatic
retry.
Standalone `start` omits the stop phase and refuses a cohort with any living or
undrained learner before reserving an operation.

The resource sequence inside that coordinated operation is:

1. Validate checkpoint presence and fixed replacement configuration on every node
   before stopping any learner. Reserve each orchestrator so monitoring cannot
   mistake intentional learner exit for experiment completion.
2. Request a stop through each node's session record. Healthy DDP learners agree
   at a shared control boundary through a CPU Gloo scalar vote, then enter teardown.
   Each outgoing allocation becomes draining, fencing new attachments, and sets
   its shared shutdown flag.
3. Each loaded rollout finishes or abandons its current collection work, releases
   both replay and policy IPC references, and waits for a new allocation while
   retaining its environment.
4. Every local storage owner drains client connections, closes and unlinks its
   allocations, and records successful teardown. The manager verifies process
   exit and every local rank's drain before replacing the learner group.
5. The new learner discovers the preserved environment information, builds the
   algorithm and fresh replay/policy storage, restores the requested checkpoint,
   and publishes readiness.
6. Rollouts attach to that new generation, load its policy and resume collection.

The distributed stop vote uses CPU control data; it does not extract GPU tensor
values or add work to rollout steps. `LearnerStop` votes at iteration boundaries.
The DexRL loops also vote after acquiring the current batch, or after the local
replay pool becomes ready for a window update, before entering training. Every
rank reaches the same sequence of control boundaries, so a stop request makes
them leave together. The batch vote remains inside the acquisition context:
stopping there releases the acquired read without training it. Copy-out reads
vote on the acquired batch even though their source slots may already be reusable.

This second vote keeps a fast learner waiting on CPU while a slower peer finishes
collecting, so the fast learner does not enter a training collective while late
CUDA IPC attachments still need its CUDA stream. Both votes use the existing
Gloo control group; NCCL training transport is unchanged, and OSMO continues to
require InfiniBand. The additional wait is included in learner wait-time telemetry. After
the 60-second cooperative grace, cleanup can escalate through SIGINT, SIGTERM
and SIGKILL; a failed client drain still refuses restart.

For physical multi-node runs, configure `GLOO_SOCKET_IFNAME` on each server before
starting its DexScaleServer/orchestrator. Set it to an exact interface name whose address
is reachable by every learner peer, for example `GLOO_SOCKET_IFNAME=eth0`; learner
subprocesses inherit that environment. Do not copy NCCL interface filters such as
`^lo,docker` into this variable. Gloo uses the specified interface for the stop
and batch-readiness votes even when training gradients use NCCL.

Replay contents do not survive this restart. Training resumes from the explicit
checkpoint before the initial policy publication. DexRL uses its algorithm
checkpoint hooks. `fresh_start=True` starts
new training state. Off-policy replay must fill again. Normalizer
publication cursors belong to the new allocation and must not carry over from
the old pool. Policy versions are also scoped to the new attachment; rollout
clients must load the new policy even if its version counter is lower.

Rollout slot claims reuse the existing `startup_timeout` (900 seconds by default)
until the locally loaded policy version advances from the version loaded on
attachment. This grace applies across repeated warmup horizons, allowing a fast
rollout to wait on its full shard while a slower peer starts. Each reattachment
records a new initial policy version. Once the rollout observes policy progress,
claims return to the ordinary 60-second timeout. There is no separate claim-startup
knob; shutdown still interrupts the wait.

The earlier startup gate is the fleet startup barrier
(`dex_scale.lifecycle.startup_phase` + `dex_scale.lifecycle.startup_barrier`): every
learner rank publishes readiness on torchrun's agent store once its node's
rollouts have written env_info and waits for all ranks before policy creation and
process-group initialization. The orchestrator forwards its learner-ready wait
(`rdzv_timeout + learner_ready_timeout + pg_timeout` under the barrier) as the
rollout's `startup_timeout`, which the claim grace above already consumes. The
batch-readiness votes run after process-group initialization and complement that
gate.

The restart path does not require `rollout_stage="reuse"`: the rollout script
never exits during the learner replacement. That knob controls what happens
between separate rollout scripts.

For embedded single-node use, `BaseOrchestrator.stop_learner()` and
`restart_learner(checkpoint=...)` remain available. Multi-node callers must use
the coordinated CLI or implement the complete phased protocol above; restarting
one node through the direct Python method is refused. Final shutdown cancels
initial worker discovery and learner readiness waits, as well as replacement
readiness. Discovery retries retain their 15-second cadence while checking for
shutdown every 0.1 seconds between retries; cancellation prevents further rollout
submissions.

## Session identity and ownership

[`lifecycle/learner_session.py`](../src/dex_scale/lifecycle/learner_session.py)
coordinates a node's learner endpoint. Its discovery record contains an
allocation generation, owner PID and state:

```text
starting -> ready -> draining -> waiting
    ^                              |
    +------ new generation --------+

any state -> stopped   (final experiment shutdown)
```

The generation identifies a complete storage lifetime. It is distinct from the
slot table's claim/generation fields, which protect rows within one allocation.
An attachment holds the lifecycle lock until its IPC mappings are registered;
shutdown takes that same lock before invalidating the endpoint. This prevents
new clients from attaching after the owner has begun draining. A separate owner
reservation prevents competing learner processes from recreating storage under
the same name.

Discovery writes are atomic. Lifecycle operations and attachment use the file
lock; collection checks the attached buffer's shared shutdown flag without
filesystem traffic on every step. A waiting rollout accepts only a ready
generation different from the one it released.

Final experiment shutdown explicitly records `stopped`, including when rollouts
are disconnected and waiting. `BaseOrchestrator.shutdown()` owns that signal.

Environment metadata stays in each node's `/tmp/<buffer>_env_info.json`. The
first rollout publishes a complete shape schema atomically; later publishers
must match it. Identified collectors also publish extras to the sibling
`.writers.json` file under a file lock. Writer identities belong to rollout instances,
so a persistent worker can later run another task while its earlier record stays sealed.
One instance keeps its identity across learner reconnects. After submitting collectors, the orchestrator
calls `RolloutManager.declare_collector_tasks()` to publish their submitted tasks and
`teacher_obs_stats` beside the env info. Before constructing a dex-rl policy, each
node waits for a record from every submitted task, then learner ranks gather the records and
reconcile task-slot unions and explicitly declared goal-statistics choices.
The learner seals those extras with each seeded task's own extras; a late collector
of a seeded or admitted task must report that task's extras. One of a new task must agree
with every agreement key and the declaration; its own task slots (a union key) are
accepted and recorded with its task, and neither changes the sealed extras the learner
was built from. When the extras stay the same, the original
schema file stays byte-identical. Waiting learner ranks use independent Linux
inotify watches, so publication wakes every local rank. The watches close after
discovery, timeout or failure. A restarted learner reads the preserved schema,
writer records and seal, and reconciles only the seal's seeded tasks. A learner started without the orchestrator's declaration
waits until its startup timeout, which names the missing declaration. Elastic joiners
(membership generation above 1) skip collector discovery and require the existing
seal; remote collector and learner admission transfer that seal to a publication scoped
by the existing run identity, separate from the allocation name and the learner transport.
Collectors validate it on first publication, even without a learner helper. Records
survive learner retirement and regrowth; a later job using the same buffer name publishes
independently. Small remote metadata/lock files may remain after the job exits.
Every elastic collector checks a per-task baseline in the existing job TCPStore
after schema and seal validation, before its local publication is accepted. The
atomic comparison enforces same-task agreement across hosts even for tasks added
after seeding. A Store failure refuses startup naming the collector and endpoint;
it never substitutes a host-local check. Baselines survive reconnect and regrowth
until the job ends. Non-elastic single-node jobs keep their local writer lock;
fixed cohorts keep their gather/seal path and cannot admit new task names.
Explicit publication cleanup removes the data files but retains the
lock inode so waiting publishers cannot acquire different locks. Notification is node-local;
it does not require a cross-node shared filesystem or a new network service.

Starting a new experiment resets session discovery only after ensuring there is
no live owner. Restart preserves the environment metadata; final launch cleanup
can remove it.

## Limits and validation

- Coordinated restart keeps the experiment's existing local and cross-node DDP
  topology. It does not resize the learner group or migrate rollout workers.
- Restart requires a compatible existing rollout environment and policy schema.
  Changing task, model shape, environment count or learner topology requires a
  new experiment.
- A clean shutdown and verified client drain are required. A forced kill or
  failed drain does not count as a successful restart. Hard-crash recovery with
  valid existing CUDA IPC mappings is not guaranteed.
- Build fingerprints check known DexScale/DexRL checkout revisions and tracked
  edits. Unknown revisions, including some wheel installations, cannot be checked.

CPU tests cover the worker/executor sequence, HTTP/filesystem flags, environment
and build guards, session fencing, restart validation and orchestration. The
production rollout loop is tested with the real `SlotManager`: shutdown while
blocked on a full pool or partway through a horizon, trailing-claim cleanup,
reconnection to fresh storage with the same environment/model objects, failed
attachment cleanup and final stop while disconnected. CPU checks also cover
concurrent client acknowledgements, failed fences, framework checkpoint restoration
and initial policy-publication ordering.

The [batch-readiness regression](../tests/test_learner_batch_rendezvous.py) uses
two real CPU Gloo ranks to exercise delayed peers across successive slot and
window updates, including a stop at the readiness vote and acquired-read release.
The [claim-timeout regressions](../tests/test_rollout_claim_startup_timeout.py)
exercise startup grace with the real slot allocator, policy progress, explicit
short budgets and shutdown. These checks do not establish multi-host CUDA IPC
or the combined startup behavior of the readiness work.

The CLI tests cover exact-name resolution, complete cohort checks, concurrent
phase ordering, generation and overlay-content checks, failures before and after preparation,
reservation recovery, JSON output through the actual CLI import path, and stage
override precedence. Four real CPU Gloo subprocess ranks across two simulated
nodes passed active training collectives, staggered stop requests, agreement on
the same final iteration, every local owner's drain, and restart. Multi-host
GPU/NCCL restart has not been validated; the CPU test establishes control and
rendezvous behavior, not cross-device CUDA IPC correctness.

The four-rank, one-host probe measured the session read plus stop vote at
188–197 µs median and 221–228 µs p95 across two generations (30 warm-up and 200
measured iterations). This is local control overhead, not multi-host latency or
training FPS. The reproducible check lives in
[`test_learner_restart_gloo.py`](../tests/test_learner_restart_gloo.py).

GPU IPC tests cover shared/alias and frozen policies with one or two storage
shards on the same GPU, recurrent-policy safety, and full rollout-loop replacement.
The lower-level replacement cases reuse one loaded LSTM module across two
successive exporting processes, check writes to each fresh replay allocation,
verify client drain, and run inference after each owner exits.
These tests exercise IPC lifetimes; two shards on one device do not establish
coordinated multi-GPU learner restart support. The full-loop tests use real learner
shutdown, rollout reconnect, session fencing and GPU storage with a small synthetic
environment. Both shared and frozen policies survive two learner processes while
the rollout's environment/model objects remain loaded and final stop ends its wait.

The combined Ant CLI checks
also passed on real GPUs with Newton: one rollout and one learner on separate
devices, then two colocated rollouts and two DDP learner ranks. Each check stopped
the whole learner cohort, verified every owner's drain, started a fresh generation,
and completed ten updates per rank with the same loaded rollout environments.
A following experiment rebuilt environment wrappers against each retained native
simulation and completed another ten updates per rank, with no observed physics
rebuild/capture or world-prim resynchronization. Old owners collected and all
private processes exited. This establishes those single-host layouts; multi-host
GPU restart remains untested.

### Native simulator validation

Native reuse is exercised on DirectRL, ManagerBasedRL and DirectMARL environments
with PhysX and Newton, including assets and nested cameras outside InteractiveScene.
Full constructors create new wrappers while preserving native physics. Reuse avoids
USD respawning, backend physics reconstruction and Newton physics CUDA-graph
recapture; normal environment resets/randomization still run. Sensor-read and
task/Fabric graphs are reconstructed for their new owners.

Source-pinned 4,096-environment Dextrah measurements reported construction means
of 138.409 seconds fresh versus 3.810 reused on PhysX, and 21.707 versus 1.411 on
Newton. Submission to the first learner `train_on` return was 146.719 versus
9.767 seconds and 28.809 versus 7.776 respectively. PhysX includes 24 jobs per
mode; Newton includes two measured pairs and uses an explicitly homogeneous
object subset. These are within-backend comparisons on their recorded sources,
not identical cross-backend workloads or timing reruns after later fixes.

Newton stereo and headless PhysX passed their stated bounded GPU-counter gates.
The Fabric view tag-lifetime fix eliminated the observed PhysX stereo
consecutive-reuse pool growth; the original production 41-construction fixture
now passes its GPU and owner gates, with native peer isolation also verified.
The post-fix alternating fresh/reuse run collected its tracked owners but failed
the driver-memory gate after a late 4 MiB increase, so residual host/driver growth
remains a known limitation. A larger headless Newton memory soak has not been run;
the Newton checks cover only their stated fixtures.

### Explicit task-code reload before a job

After gracefully stopping the previous job, request exact Python modules on the
next launch, in dependency order:

```bash
dex_scale launch experiment.py --rollout_stage reuse \
  --reload_modules my_tasks.rewards my_tasks.observations my_tasks.environment
```

This is a dex-scale operation; environments need no reload hook or declaration.
The request reaches every selected rollout worker and runs on its execution thread
before the next script resolves configuration or constructs its environment. A cold
worker imports the modules normally. A warm worker executes their current source,
removing obsolete module globals and logging source SHA-256 fingerprints. Modules
must already be importable in the worker's installed workspace; this option does
not transfer files or run before-job setup scripts to install dependencies.

Select computation modules whose state was released with the previous environment.
Direct module-global function/class imports and re-exports are rebound to the new
definitions without executing the importing modules. If explicitly reloading their
consumers too, list them after dependencies. Removing a still-imported definition
fails the reload.
Direct Gymnasium entry points and top-level registration kwargs that reference
classes or functions defined in selected modules are rebound too, including
`env_cfg_entry_point`. Dotted-string entries continue to resolve normally. Copied
constants, instantiated cfg objects, other registries, closures and nested object
references are not rewritten; those patterns require an explicit consumer reload
or a worker restart. Changing cfg defaults still passes through the simulation
compatibility check; physical changes can trigger a fresh build.
Package recursion and reloading simulator, training-framework or tensor-runtime
modules are refused. A failed reload fails the script and blocks subsequent jobs
on that worker until it is restarted; partially executed module code is not rolled
back.

The existing simulation compatibility guard still runs. This flag does **not**
allow changed YAML `env` or `obs_groups` fields to bypass that guard. It supports
source edits to released task computation, not changes to spawning, sensors,
physics settings or objects retained by the simulator. Those require a fresh stage
or worker restart. No reload work is performed in the rollout step loop.

The launch override is stored in each resolved `NodeConfig.reload_modules` and therefore
in the launch configuration. It applies to replacement rollouts submitted by that
job as well; do not edit the task source while that job is running. This is not a
cluster-wide code deployment transaction or a source-version pin.

A local headless Kuka–Allegro PhysX smoke (four environments, six alternating
reload/no-reload pairs) changed the exponential reward implementation between
jobs. Reload applied the new reward while every pair retained the same context
and USD stage. Mean execution-start-to-script-entry time was 51 ms without an
explicit reload and 91 ms with one; environment construction was 526/531 ms.
All outgoing environments collected and post-cleanup Torch allocation remained
constant. CPU RSS rose approximately 11 MiB over the short test. This validates
that reward module's direct-import pattern, not arbitrary registry/closure
migration, long-run leak freedom, or checkpoint-resumed training.

### Inspecting a server's GPU allocation

`dex_scale status --servers HOST:PORT` includes a `GPUs` line with the visible
`nvidia-smi` indices and PCI bus IDs, NUMA groups, and counts of GPU-pair links
(`PIX`, `PHB`, `SYS`, `NV#`, etc.). For example, `PIX×2,SYS×4` identifies two
close GPU pairs with four cross-NUMA connections. These are topology labels,
not a throughput measurement or a claim about which transport NCCL selected.

At initial worker-pool startup, DexScaleServer logs each GPU's name, UUID and PCI bus
ID, the raw `nvidia-smi topo -m` table, and the CUDA/NVIDIA visibility variables.
The snapshot is cached in `/server/state` as `gpu_layout`; status polling runs
no GPU probes. Two boot queries have a three-second timeout each. An unavailable
command leaves diagnostic errors and does not prevent workers from starting.

The inventory describes what `nvidia-smi` sees inside the server/container;
indices are explicitly labelled SMI, not CUDA ordinals or physical slot numbers.
It works when `NVIDIA_VISIBLE_DEVICES` is unset. `CUDA_VISIBLE_DEVICES`, if set,
is shown separately because CUDA can mask or reorder this inventory. Compare
PCI bus IDs and UUIDs between allocations instead of assuming a four-GPU task
received the first or second half of its host. Restart the server to refresh the
cached snapshot after an allocation change.

### Checkpoint initialization options

For a new learner, `task_args["init_policy_ckpt"]` warm-starts policy weights and observation normalization. `task_args["init_components"] = ["policy", "critic", "value_normalizer"]` additionally requires and restores the value normalizer and privileged critic graph, while keeping optimizer and schedule state fresh. `task_args["init_policy_perturb"] = {"shrink": 0.5}` applies an explicit policy perturbation. These two options are typed dex-rl configuration values, not dispatch tokens. A perturbation without a warm-start checkpoint requires an explicit PPO `--checkpoint` resume; unsupported combinations fail during assembly.

## Live learner changes

For supported hyperparameter edits and explicit checkpoint loading without learner
restart, see [live learner modification](live_learner_modification.md). This operation
keeps replay and collectors alive and is separate from start/restart overlays.

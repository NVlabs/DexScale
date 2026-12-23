# AGENTS.md — dex-scale

Repo-specific guidance for dex-scale: architecture and contributor conventions.

## Replay window ownership and configuration

Action-chunk collection uses dex-rl's shared executor and its resolved decision
horizon/sequence/snapshot declarations. Physical environment steps still run at
control cadence. Action storage comes from the policy's declared event, with no
singleton chunk axis for ordinary policies. Write borrowed observations before
stepping; fold diagnostics by valid-control sum/count and episode metrics by
completed-episode count. Multi-action support is PPO and synchronous DAgger;
single-action SAC/TD3 remain supported. Native environment macro execution is
follow-up work, not a requirement for this path.
Environment wrappers bind the cadence capabilities required by their consumers
explicitly at construction. Python runtime protocols do not discover methods
delegated only through `__getattr__`; preserve both available and absent capabilities.
The executor-only profiling adapter forwards policy/selective cadence; evaluation
uses the original environment and its camera cadence capability.
The task-identity wrapper consumes its own constant key in selective requests;
only native observation keys and the unchanged camera request reach the environment.
Single-action diagnostics retain vector storage and scalar presence counts
uploaded once per horizon. Resolve the reporting schema after inference assembly;
multi-action diagnostics require per-control masked sums and counts.
Allocate diagnostic accumulators after adopting the published schema, not during
discovery. Validate decision horizons at storage attachment; recorder workers share
policy attachment/reset hooks but deliberately have no replay storage.

The dex-rl YAML's `buffer.window_mode` is `default`, `logical` or `trailing`;
omission keeps `default`. Dex-scale's existing `task_args["buffer.window_mode"]`
override updates that YAML before the algorithm and shared buffer are built.
`NodeConfig.replay_buffer.window_mode` is rejected with the replacement named;
capacity and read mechanism remain in `NodeConfig`. The dex-rl off-policy YAMLs select
`logical` at their measured horizons, so the Ant/Shadow Hand SAC and TD3 configs run
logical windows by inheritance; explicit `_trailing.py` variants keep matching operating knobs.
See [replay window modes](docs/replay_windows.md) for coverage, memory and host
limits. Historical reward results do not validate the windowed variants.

Dex-rl owns `TensorSpec.trailing_steps`, `ReplayRules`, the slot table and
`LogicalWindowIndex`; its local implementation is `buffers/slot_buffer.py`.
`SlotTable` owns claims, selection, accounting, priorities
and reset; its mutation methods update the logical index after physical columns.
Hosts call those methods under their lock without separate index notifications.
Dex-scale's `SharedGPUStorage` owns IPC allocation, writes and client lifetimes.
`SharedSlotBuffer` in `replay_buffers/slot_buffer.py` owns all learner reads and
CUDA completion. It implements the same `Buffer` interface as local `SlotBuffer`
without wrapping it. Modes compose TensorSpec declarations and the shared index;
there are no per-mode buffer subclasses.
`policy` names the control policy being trained, not replay retention/flow.

The [replay package map](src/dex_scale/replay_buffers/README.md) names the host
components: `config.py` holds `SharedStorageConfig` and `BufferConfig`;
`tensor_store.py` holds `TensorStore` and `StorageTensorSpec`;
`shared_metadata.py` holds `SharedMetadata`; `slot_manager.py` holds `SlotManager`.
`SharedGPUStorage.tensor_store` is its tensor allocation/IPC component.
Canonical algorithm declarations remain `dex_rl.core.types.TensorSpec`, including
`trailing_steps`; the host translates them into physical storage declarations.
Replay sampling plugins inherit `dex_rl.core.replay_sampler.ReplaySampler`.
`Requirements` lives beside that ABC;
the `SlotView` data schema remains in `buffers.slot_view`. Retention and flow
ABCs live in `core.retention` and `core.flow_control`; concrete rules remain in
`buffers`. Replay sampling chooses resident data;
`MinibatchPlanner` orders samples inside the acquired training batch.
The shared metadata and sampling-plugin APIs still use NumPy CPU views; these
module/class names do not change the metadata representation or IPC layout.

Algorithms depend on the core `Buffer` contract, not either concrete host.
The dex-scale learner keeps `self.buffer: SharedSlotBuffer` for reads
and `self.storage: SharedGPUStorage` for payload ownership. It uses the reader
for host telemetry and gives the algorithm the `Buffer` interface. Cross-component
optimizer, checkpoint and external-collection integration uses declared core
`Algorithm` hooks; do not discover these through concrete attribute checks.
Assembly owns concrete wiring. `SlotTable`, `SlotManager`, `TensorStore` and IPC
helpers are deliberate implementation composition, not additional plugin families
or reasons to introduce one ABC per helper.

Learner setup discovers environment info, builds the algorithm and asks it for
`tensor_specs(window_mode)` before allocating shared storage. `_on_buffer_ready`
constructs `SharedSlotBuffer` over that storage and calls `algo.bind_buffer` before
the readiness signal. The reader validates immediately; it does not capture
declarations or defer checks for a later `attach`. Its schema is fixed for the
storage lifetime. SFZ's PlayPPO follows the same declaration/binding sequence.

Collector env-info publication keeps the shared shape schema in
`/tmp/<buffer>_env_info.json` and identified extras in its `.writers.json` sibling.
Each rollout instance has a fresh writer identity, stable across learner reconnects;
reusing a persistent worker for another task does not reuse its previous identity.
After submission, `RolloutManager.declare_collector_tasks()` publishes the submitted
collector tasks and `teacher_obs_stats` beside that node's env info. Before dex-rl
policy construction, the learner waits for a record from every submitted node-local
task, gathers the records across learner ranks and reconciles surgery metadata
through dex-rl's `dex_rl.utils.env.reconcile_extras`, which owns the per-key rules:
`task_slots` is the sorted union, while `teacher_obs_slices` must agree per channel
unless `ExperimentConfig.teacher_obs_stats` explicitly chooses `"own"` or `"teacher"`.
Other extras must agree. The host adds that two collectors of the same task must agree
on all extras; a new task's late collector (`rollout add`) fits when the same reducer leaves
every agreement key of the seal unchanged: it may bring its own values of the keys dex-rl's
`UNION_EXTRAS_KEYS` merges as a union (`task_slots`), which do not change the seal.
The learner seals the result under the publication lock, rechecking every current
record. The seal's extras never change: they are what the learner was built from. It keeps
each seeded or admitted task's extras, and the first collector of an admitted task: a later
collector of that task must report exactly those (also on another node), and a host receiving
the seal adds the tasks it admitted to its stored copy. A collector's anonymous schema
publication cannot satisfy the task-discovery barrier. Single-collector schema
bytes stay unchanged when reconciliation leaves its extras unchanged. Restart
preserves records and the seal; a restarted learner reconciles only the seal's seeded
tasks, so it and every elastic joiner are built from the same extras as the first learner.
Final cleanup attempts to remove the environment schema/seal and writer-record data
files after the final local owner drain; when budget completion drains first, the
orchestrator attempts this at final stop under the session lock. Metadata cleanup
failure is reported separately and does not revoke a confirmed allocation teardown
or prevent a stopped session from being published. A learner replacement preserves
these records for reconnect. This is partial metadata cleanup, not removal of every
`/tmp` artifact: writer/session/owner lock inodes stay stable, stopped-session discovery
and nonempty control receipts remain for reconciliation. Never unlink those locks
while a publisher or owner could still hold or await them. Unused Info and modification
mailboxes create no generation directories; requests allocate them on first use. Without the
orchestrator's task declaration, startup times out naming the missing declaration. Elastic joiners (membership generation above 1) skip
collector discovery and require the existing seal; remote admission carries that seal.
Remote collectors and the remote runner publish under a job-specific name derived by
`EnvInfoSharing.job_env_info_name(buffer_name, run_id)` from the existing run identity;
replay, policy and session names still use `buffer_name`. Remote collector submissions
carry `--env_info_name` and the job's `--metadata_seal`, so their first publication is
checked even without a learner helper on that host. The runner installs the same seal
there and in its separate job-specific transport publication, validating either arrival order.
Job publications survive shrink/regrowth; later jobs reusing the allocation name cannot
inherit their seals. The small remote JSON/lock files can remain after a job exits.
Every elastic collector also checks its extras against one atomic per-task record in
the existing job TCPStore, after schema and seal validation and before local publication.
This includes tasks first admitted after seeding, whether their first collector is local
or remote. Concurrent first collectors must agree; reconnect and node regrowth retain
the baseline for the job lifetime. A Store failure refuses publication with the job,
endpoint and collector named; it never falls back to host-local checks. The immutable
seed seal remains authoritative. Fixed cohorts retain their gather/seal path and reject
new task names; non-elastic single-node jobs retain their local writer lock.
These are startup/control-plane operations, with no per-step collection work.

Storage ownership is independent of writer attachments. Closing a writer client
must preserve COMPLETE data and learner leases; only the owner unlinks storage.
A reattachment uses a fresh client/index and a new logical incarnation, even
when the worker ID is reused. Flush pending writes and abandon that client's
unfinished claims before closing. The GPU IPC lifecycle test covers sequential
reattachment in one process with 1/2/4-block claims; scheduler-driven migration
and fencing overlapping old/new clients remain separate work.

`TensorStore` publishes a per-shard attachment endpoint in its discovery file.
Each writer, reader and P2P process requests fresh CUDA IPC references from
`CUDATensorServer`; exported reference tickets are consumed once, never reused
from disk. Imported storages release their own tickets. Owners stop the service
before dropping tensors and do not decrement tickets handed to clients. This
control exchange runs only at attachment, with no collection or sampling RPC.
Owners and clients must restart together when the discovery format changes.
`SharedPolicy` uses the same service per network, preserving live/frozen
storage and per-rank routing. Killing a consumer without releasing its imported
storages can still strand PyTorch IPC references until the owner exits; that is
not equivalent to graceful client detach.

Each local learner rank owns a CUDA storage shard; every owner signals shutdown
and waits for the shared global client counts before closing its allocation.
Writers map all shards but count once. Do not gate this drain on local rank 0
or replace it with a DDP barrier that depends on healthy peers. The existing
timeout/error path performs forced cleanup; it is not a successful client drain.

`SharedSlotBuffer.acquire_horizons()` supplies raw whole-horizon data to SFZ; its context replaces separate wait/consume calls. `GPUReplayBuffer` is
removed; package imports use `SharedGPUStorage` and
`SharedSlotBuffer`. One `WindowRead` holds the active window draw and address cache.
The reader keeps leases until GPU reads finish because writers run independently;
local dex-rl default/trailing draws need no such cross-process leases. Fresh
normalizer reads lease their sources without training accounting and exclude
trailing context. Completion events/waits use the payload device's stream.

Off-policy normalizers use core `Buffer.read_since(cursor, keys)` over dex-rl's
`PublicationIndex`. `SlotTable.complete()` records publications; claims, replay
draws and trailing context do not count as fresh observations. Cursor selection
and source leases share the allocator lock, and copies finish before release.
Only surviving nominal rows on the reader's shard are returned. `rounds=True`
(dex-rl's exploration module asks for it) folds those rows into whole writer
rounds, `[num_rounds * T, envs_per_rollout, *field]` in time-major per-env order:
publications are grid-aligned claims, grouped by `slot // N` in publication
order (a claim of several blocks folds as several rounds), and a group that is
not whole -- a shard boundary inside a round, or a partly reclaimed round -- is
refused by `SlotTable.read_publications(whole_rounds=N)` (dex-rl's one definition
of a whole round) under the lock before any lease; a refusal on one rank stops
the node, since its peers wait in the update's collectives. The learner checks
`slots_per_shard % envs_per_rollout == 0` at boot for a run with an exploration
module, so no valid geometry reaches that refusal (`claim_locality` does not keep
claims inside a shard under `copy_out`: the ring cursor places them). Clear preserves
publication progress; cursors are scoped to one storage lifetime. Window
consumers allocate `16 * capacity_slots + 8` CPU bytes (128 MiB at 8,388,608
slots); whole-horizon consumers do not. The capacity-sized journal visits new
entries; lag beyond capacity recovers via a shard scan. Private gathers can
still allocate all unseen retained payloads. See
[publication tracking](docs/replay_windows.md#observation-normalizer-progress).

Trailing publication waits for all declared fields and keeps pending claims
alive during writer backpressure; reclaimed claims are dropped safely.
Logical windows remain single-shard per node. Dex-rl owns block-ring residency,
retention selection and incremental uniform candidates; this host supplies shared
`LogicalStorage` and serializes mutations under its allocator lock. Layout IDs
8/9/10 (default/logical/trailing) and publication tracking must match on attachment;
restart the owner and clients together after a layout change. The base `logical_block_slots` comes from
`envs_per_rollout`; heterogeneous writers can claim multiples (one, two, four
blocks). Stream identity includes incarnation and environment group; changing a
writer's batch size starts fresh streams. Initialization/reset/journal overflow
scan block descriptors, not every environment slot. Custom sampling and heavy
lease contention can still scan candidate starts; see the mode docs.
ReplayRatio's seed must cover
per-shard intake and context delays; the host rejects impossible startup at bind.
Whole-horizon intake also reaches dex-rl's `FlowControl.validate_refill`: when
retention can retire slots at consume, configured slack must cover
`target * required_slots`, including shard placement. Insufficient tolerance
raises before collection; the host does not add per-claim checks or override pacing.

Window consumers require retaining storage even when a custom sampler does not
declare `needs_retained_pool`. Shared dex-rl composition owns the invariant and
intake applicability; this host supplies per-shard capacity and startup geometry.
Draws use the already-bound replay rules, without reconstructing plugins.
`SharedSlotBuffer.metadata()` copies CPU columns under the allocator lock;
whole-horizon reports also snapshot CPU facts under that lock, with GPU work
outside it. Closing a reader rejects new reads and leaves owner storage intact.
An active whole-horizon acquisition must exit before close; outstanding window
copies retain their completion fences.

Dex-rl learner loops write `final_checkpoint.txt` only after a clean exit with a
positive configured iteration budget exhausted. Exception/interruption and early
shutdown paths still save a recovery checkpoint without marking completion.
Only rank zero owns checkpoint files and the completion marker.

The dex-scale learner runs dex-rl's `CheckpointCoordinator` (one checkpoint protocol
for every host): every rank builds the `CheckpointManager` (it holds the cadence
predicate; `prune_on_save=False` for a rank-shard writer) and the coordinator over it
once, in `load_checkpoint` on resume or in `run()`; rank 0 alone clears a reused
directory's marker, attaches the logger and records `dex_rl_exp.yaml`
(`_attach_checkpoint_reporting`, also what a surviving elastic owner takes over). Resume
goes through `coordinator.resume(path, extra_state_restorer=_check_extra_state)` (task slots; differing asset pins are reported); a fixed
cohort runs `agree_startup()` once before its first update; each iteration `settle()`s
the previous save, `advance()`s the global fresh-transition delta and runs `periodic()`
when `prepare_step` reports a save due; a clean exit runs `final()` with the budget's
completion flag, an exception path saves a rank-0 recovery checkpoint without collectives,
and a retiring elastic owner saves nothing (it handed its state over at the boundary).
The coordinator's object collectives run on the default group (`group=None`), once per
due save. `SharedSlotBuffer` exports its one sampling stream through the `Buffer`
contract's `sampling_rng_state` trio (`{"slot": <PCG64 state>}`). Rank shards are bound
to the saving world size, so `NodeConfig(elastic=True)` refuses an algorithm with
`writes_rank_shards`.

Sampling keeps ownership/lease decisions on CPU under the allocator lock and
payload addresses/gathers on the learner GPU. Default/trailing column addresses
use pinned asynchronous uploads; their row starts are generated on GPU. Logical
draws upload one packed address map. CUDA completion still guards shared-memory
reuse; removing an upload wait must not release a lease before its copy finishes.

The data-plane visualizer in `tools/dex_scale_data_viz/` models `buffer.window_mode`
and the shared override path. Logical rings display physical block references,
claim sequences and worker incarnations; trailing publication follows declared
context length. Lifecycle controls exercise joins, drops and 1/2/4-block restarts.
One writer claim remains contiguous; learner copy-out reads may be noncontiguous.
Keep model validation and named presets aligned with runtime composition and
config ownership. Replay sampling is animated; minibatch planners and publication-
based normalizer values are described but not simulated. Node behavior tests and
Python runtime parity tests cover selected contracts. It is a block-level schematic
with illustrative timings, not a GPU FPS predictor or runnable config exporter.
See [model scope and controls](tools/dex_scale_data_viz/README.md).

**Persistent-sim reuse (`reuse_sim`).** Stage selection belongs to the incoming script.
After a successful rollout, the persistent worker retains its `SimulationContext`, stage
prims and timeline while idle, regardless of that rollout's `reuse_sim` setting. Environment
Python objects and tensors, rollout IPC clients and training state are released. The next
submission decides whether to reuse or replace the retained simulation; finishing a fresh
rollout must not clear the stage. Simulator-owned physics/render allocations remain resident
while idle; this is not a promise of zero GPU allocation after each job.

Fixed learner jobs use a job-owned C10d rendezvous. `ExperimentConfig.master_port=0`
selects an automatic port: torchrun binds it directly for one node; multi-node launch
gets one port from the master server's reachability probe and passes it to every node.
The probe releases the port before torchrun binds. Rank 0 must host its store, so a
handoff collision fails instead of attaching to another job. Other node ranks are
clients. Direct multi-node orchestrators require a shared nonzero port. Run IDs scope
keys, not TCPStore ownership. Elastic jobs retain their separate job-owned store.

A MULTI-NODE learner (torchrun, world size above 1) passes a fleet startup barrier
(`dex_scale.lifecycle.startup_barrier` / `startup_phase`) before its first collective. Each
rank publishes `ready` on the elastic agent's own store at `MASTER_ADDR:MASTER_PORT` and waits
for every rank on one clock, `learner_ready_timeout` (default 3600 s, `0` = off), which also
bounds the env_info wait. A rank that fails first publishes its cause there, so the others
stop with that cause instead of at their deadline. Only then does `init_process_group` run,
bounded by `pg_timeout` (600 s), since every rank is already present. The barrier needs the
workers to share the agent's store (`TORCHELASTIC_USE_AGENT_STORE=True`, torchrun's default);
without it the learner logs "startup barrier OFF" and ranks join unsynchronised. Pods in
different OSMO workflows cannot resolve each other's hostnames, so `LearnerManager` passes
torchrun `--local_addr <routable ip>`; an unreachable or unresolvable `MASTER_ADDR` fails at
once, naming the address and that flag. The budgets live in `dex_scale.utils.startup_budgets`
(also `startup_timeout` 900 s node-local, `rdzv_timeout` 1800 s for the rendezvous join).

Under a MULTI-NODE fleet startup barrier the idle window can be long, by design. A rollout
waits for its learner to become `ready`, and that wait (like the pre-first-update claim grace)
is floored by the fleet budget rather than the node-local 900 s, so with the defaults it can be
up to 100 minutes while the learner is alive but still waiting for a slower node's env build.
The worker holds its retained `SimulationContext` idle for that time. A DEAD learner is still
torn down in under a second, and `/kill` interrupts the wait in about a second, so this is a
slow FLEET start, not a hang. Single-node runs are unaffected: the barrier is off and the wait
stays node-local.

A `/submit` with `reuse_sim: true` (a leading `# __REUSE_SIM__` marker in the queue file,
`ScriptRequest.reuse_sim`) requests adoption at startup. The rollout reads
`config['reuse_sim']` through `dex_scale_sim_worker.current_request` and adopts the hot context
in `_create_environment` (`sim_lifecycle.create_or_adopt_env`). The full environment
factory runs inside native Isaac Lab `SimulationContext.reuse_stage()`. Ordinary
constructors create fresh environment, asset, data and sensor views; the scoped
native flag skips USD spawning/cloning, physics initialization/capture and restart.
Do not restore dex-scale scene-inventory adapters or global constructor patches.
Isaac Lab weakly registers owners at construction, including collections, terrain,
non-scene assets and nested sensors. `initialize_pending_views()` initializes new
owners in dependency order. Scene membership is not an ownership requirement.

Training and evaluation seed Replicator from the final environment config, through
`create_isaac_env(on_env_cfg_finalized=...)` and
`sim_lifecycle.seed_replicator_from_env()`. YAML/CLI overrides and `finalize()` may
replace the launcher's seed; both the pre-build setting and successful post-build
graph reseed must use that final value. The helper never creates a graph and does
not post-reseed after construction fails. Launcher `seed=-1` resolves once per
build before the factory; final `env.seed=None` or `-1` retains the environment's
existing semantics. `create_or_adopt_env(seed=...)` is only for factories whose
effective seed is already known.

`sim_lifecycle.release_environment` calls native `env.unwrapped.detach()` and the
caller drops environment/task graph references. Detach uses owner-local `close()`
methods, releases callbacks and image consumers, and destroys the environment's
control window while preserving the viewport and renderer. Never call Dextrah's
full `close()` or recursive storage-resize sweeps on this path: borrowed arrays may
still be captured by live physics. PhysX binds fresh views to its native simulation
view. Newton's physics manager retains only captured raw graph buffers and rebinds
fresh wrappers to them; old asset/sensor/data objects and image outputs must collect.
Renderer/sensor-read graphs and Dextrah's own Fabric graph may be reconstructed.
Measure those separately from the retained simulator physics graph.

The caller must preserve stage layout and physics settings; do not enumerate or
snapshot all matching prims. Failed construction restores the reuse flag and taints
the context, requiring fresh teardown. Newton's initial deferred capture must finish
before detach. PhysX's optional Newton actuator graph path is explicitly unsupported
for reuse; explicit actuators can disable `use_newton_actuators` before the first build.
Implicit-only PhysX actuation does not use that runtime. See
[support limits and patch requirements](docs/learner_lifecycle_design.md#environment-support-and-limitations).
The native patch targets the Isaac Lab `base_commit` recorded in
`patches/isaaclab-stage-reuse.json`. The public Isaac Lab image carries the stock
Isaac stack; OSMO startup applies dex's patches before stage reuse.
The stage-reuse installer checks source applicability without requiring an
unmodified Lab HEAD. Follow the
[patch installation order and verifier requirements](patches/README.md#workspace-patch-order).
Its portable artifact is at `patches/isaaclab-stage-reuse.patch`.
An unpatched installation is insufficient.
Persistent rollout builders enable `SimulationCfg.enable_stage_reuse` before the
first build so native property snapshots precede startup randomization. Reuse restores
supported properties of owners initialized before that capture; later physical
asset initialization is outside the restoration contract. Ordinary standalone jobs
avoid the snapshots. PhysX keeps compliant-contact settings unchanged; their mutation
requires fresh simulation. Friction-combine-only mutation is unsupported without a
native getter. Material randomization on compliant views or non-average observable
combine modes is unsupported because the ordinary setter clears damping and modes;
nondefault friction-combine preservation cannot be guaranteed. Generated terrain needs an explicit,
unchanged generator seed.

`env_reuse.assert_env_reusable` checks its build fingerprint. The dex-rl rollout compares the
resolved `env` and `obs_groups` inputs, environment overrides, environment count and
device, plus the effective native `task_overrides`; explicit NodeConfig physics and
renderer selections override the resolved YAML/CLI selectors. Creation and reuse
use the same merged selector list; only `env.*` tokens reach the separate environment
override channel. `seed` is allowlisted. Scalar numeric (excluding booleans) `reward_cfg.*`,
`rewards.*` and `episode_length_s` edits also reuse the stage; their new values
still reach the environment constructor and graph finalization. These are
computation-only namespaces, not a place to derive physical scene construction.
The reward namespaces above cover Isaac Lab manager `rewards.*` and the fleet
branch's legacy graph `reward_cfg.*`. Current Dextrah develop program-environment
reward weights under `adr_custom_cfg_dict` or `static_params_dict` remain
structural and require a fresh stage. The fingerprint folds `env.*` tokens through
dex-rl's public `apply_overrides`, just as environment construction does. Switching
between mapping and leaf override forms, or between boolean and numeric values,
requires a fresh stage.

Structural reward values and observation/sensor edits remain guarded. Config transforms run before this comparison, so a
training setting that changes the resulting environment still refuses reuse.
Learner budgets, optimizer settings and new policy/wrapper state do not determine
the retained simulation. An incompatible environment build starts fresh.
`NodeConfig.rollout_stage` is the orchestrator knob: `"reuse"` makes `dex_scale launch` emit
`--rollout_stage reuse`, which `BaseOrchestrator` turns into `RolloutManager(reuse_sim=True)`,
so every rollout submission carries `reuse_sim: true` with `create_new_stage: false`.
The default `"fresh"` submits `create_new_stage: true` without `reuse_sim`: it clears the
retained context and creates a stage before its script starts. Standalone rollouts default
to a fresh context and fully tear down on exit because no persistent worker retains it.
Author each fresh stage Z-up before Kit attaches it; changing the axis afterward can
rotate the viewport camera.
The operator flag `dex_scale launch --rollout_stage fresh|reuse` overrides every
`NodeConfig` after `--set`; omission preserves authored per-node values.
`create_new_stage` selects whether a fresh USD stage is created before the incoming script.
For HTTP submissions, `reuse_sim: true` defaults it to false; explicitly enabling both
is rejected, including filesystem requests with both markers. Failed scripts may fully
tear down their context; worker exit always tears down the retained simulation. A teardown
failure that leaves the context live propagates. `utils.build_info.loaded_builds()` fingerprints the
loaded build once per process, the rollout publishes it in env info and the learner refuses a rollout on a
different runtime build (`build_info.check_builds_match`). Runtime digests cover
the core packages, dex-rl's `configs` and `src/neural_blocks`, and repository build
manifests; Git revisions remain provenance. Docs/experiment-only checkout changes
do not invalidate compatibility. Fingerprints are cached at worker boot and learner
first use, never per step. Restart workers and learners together when adopting a
new fingerprint format.

Source-pinned 4,096-environment Dextrah measurements cover PhysX and Newton.
Keep these within-backend comparisons separate from subsequent optimizations
and keep earlier adapter benchmarks labeled historical.
See [current validation](docs/learner_lifecycle_design.md#native-simulator-validation)
for measured results and validation limits.

**Warm learner startup.** `serve` preloads CPU Torch by default before
rollouts start; a node-local broker forks fresh learner owners from that parent.
The persistent parent must never initialize CUDA, task modules, training state or
W&B. Torchrun still supervises rank proxies; each rank's complete environment is
passed to its fresh owner through the same local broker. Creator-lifetime pipes
and PID creation-time registrations preserve job cleanup across forkserver ancestry.
Forced creator-death cleanup is not a successful IPC drain. Standalone orchestrators
own a local warm service across restarts. `serve --cold_learners` opts out; standalone
launchers can set `DEX_SCALE_COLD_LEARNERS=1`. Learner profiling automatically uses
the cold nsys path. Broker failures never silently fall back to cold startup.
`launch` confirms a first completed update on every local learner shard and every
requested node before returning success; `--submit_only` opts out and `--wait`
continues through full run completion. The one-time acknowledgement lives in the
allocation-generation session, and startup queries require the managed owner.
Custom learner loops call `mark_training_started()` after their first successful
update. No GPU synchronization or collective is added to the update path.
`launch --server_launch` journals each operation UUID on the server; unknown
acceptance is inspected rather than automatically retried. Validation, claims and setup are
server-owned except for multi-node launches with asset trees, which prepare the whole fleet
before dispatch (see Commit-pinned asset trees below). See
[startup behavior and validation limits](docs/relaunch_latency.md).

**Learner restart with loaded rollouts.** Learners run as separate processes and own
their replay and policy allocations. `LearnerManager.restart(checkpoint=...)` stops the
old owner, verifies its process exit and successful client drain, preserves environment
discovery, then starts a new learner with fresh allocations. An intentional reset uses
`fresh_start=True`; the checkpoint and compatible replacement configuration are validated
before stopping the old learner. `dex_scale learner status|stop|start|restart NAME`
addresses an exact experiment/run name and its entire learner cohort: every node
and every local DDP rank. The CLI validates a shared run and complete node-rank set
across `--servers`. It prepares all nodes before any stop, stops them concurrently,
starts replacements concurrently for DDP rendezvous, then resumes monitoring only
after every node is ready. Checkpoint paths must exist on every learner node; topology
and the loaded rollout schema remain fixed. Every local storage owner drains its IPC
clients before the node records successful teardown. `start` requires the entire
cohort to be stopped and drained and does not issue a second stop. `restart` combines
both phases. Consumption-only pause/resume is not implemented and must not alias
these operations, which destroy and recreate learner allocations. Status exposes
`monitor_paused` only as orchestration bookkeeping, not a paused consumption state.
Preparation suspends checkpoint pruning in the learner session before validating
the replacement input. Dex-rl's checkpoint pruning guard holds that session lock
through retention, including rank-sharded retention. Stop and unsuccessful starts
keep the original checkpoint files and attachments; a replacement inherits the pause
until the complete cohort is ready. Aborting preparation restores its prior setting.
Normal retention resumes on the next save after completion, without copies or aliases.
Start/restart `--config` supplies a learner-only YAML overlay after existing experiment
settings and task overrides. Learners declare permitted training fields through
`learner_config_fields`; environment, model, normalization, horizon, replay and topology
remain fixed. Every learner node must have the file. Checkpoint optimizer/scheduler
restoration remains authoritative; a fresh start uses the new optimizer settings.
Start/restart preparation requires identical validated overlay digests from
every prepared node, including the empty overlay. A mismatch releases reservations
without signaling learners; the manager and replacement recheck the pinned digest.
Healthy DDP learners coordinate a requested stop at an iteration boundary using a
CPU Gloo scalar vote. This adds no GPU-to-CPU extraction or rollout-step operation;
the lifecycle's 60-second cooperative grace precedes process-signal fallback and
is independent of the CLI transport timeout. Physical multi-node deployments must
set `GLOO_SOCKET_IFNAME` to a reachable exact interface name in each parent's
environment; NCCL exclusion/prefix filters are not valid Gloo interface names.
Process signals remain timeout/fault cleanup and do not establish a successful drain.
The DexScaleServer HTTP control routes forward to the running orchestrator's local socket.
One operation ID reserves the cohort and each prepare checks its allocation generation.
Unknown transport outcomes are not retried. `learner abort --operation_id` releases
orphaned reservations after cleanup; `learner complete --operation_id` recovers final
acknowledgement failures without stopping peers that already resumed. `--json` returns
one parseable stdout document and failures have nonzero exit status.
`BaseOrchestrator.restart_learner()` remains a single-node embedded API; multi-node
callers must coordinate the full phase sequence. These controls do not resize DDP
or promise crash recovery. CPU Gloo tests cover two simulated nodes/four real ranks,
active collectives, staggered requests stopping at the same iteration, and restart;
multi-host GPU/NCCL restart remains unverified.
`BaseOrchestrator.stop_learner()` stops learner processes for an arbitrary gap while
rollout scripts remain loaded; failed replacement setup preserves those scripts
for another attempt. Ordinary budget completion retains its auto-shutdown behavior,
and final `shutdown()` stops the complete experiment even while no learner is running.

**Own-run resume (dex-scale, host-only).** `WandbConfig.run_id` pins W&B identity.
With `resume_own_run`, `dex_scale launch` may derive `<OSMO_WORKFLOW_ID>-<experiment name>`;
direct learner/orchestrator CLIs require `--wandb_run_id`. Validate before claims.
Sweeps refuse an explicit shared run ID. Own-run recovery refuses rank-shard
algorithms because recovery bundles contain only rank zero.
Recovery looks up this run's verified manifest before considering an explicit parent
checkpoint. Only proven absence permits the parent checkpoint or a fresh start.
Torn uploads and lookup failures fail loudly. Legacy uploads without manifests need
an explicit checkpoint with own-run recovery disabled. Pinned runs use the run ID as
the checkpoint filename stem so relaunches replace the same uploaded latest file.
Pinned-run launch provenance uploads once, after the first save (including best-only).
Every checkpoint also carries its own launch-config attachment; replay uses that record
so an older best is not paired with the latest launch's dependencies. Every pinned
startup, including a fresh start, restores run-level checkpoint selection history
independently of the resumed weights. History lookup failures join a cohort vote.
Selection history is persisted after every save, including best-only saves. Its
restricted-load format encodes scalar, tuple, frozenset and already-loaded enum
group keys; other custom group objects are refused. Sidecar-only replay lookup requires dex-rl
`select_checkpoint_file`; land that API before this change. A legacy
run with best files but no selection history must use a new run ID; it cannot safely
reset the best-score high-water mark. W&B uploads are asynchronous, not atomic commits.
Existing runs with multiple legacy timestamped latest files require an explicit file
reference for playback until those old uploads are removed; no remote files are deleted.

Initial elastic membership is established before recovery. Fixed and initial elastic
ranks resolve local bundles, then vote on update/digest (or the SHA-256 of an explicit
remote checkpoint) through their active collective context before loading. Lookup
failures join that vote. `CheckpointCoordinator.resume` restores the files and
`agree_startup(restored=...)` checks identity and schedules before training. Later
elastic joiners skip launch recovery and receive donor state. Explicit learner
replacement disables own-run recovery and honors its checkpoint-or-fresh choice.
No per-step work or second upload format is added.

`lifecycle/learner_session.py` owns allocation discovery and attachment fencing. A new
learner reserves the owner name and publishes a fresh generation through `starting` and
`ready`; shutdown first enters `draining` to prevent new attachments. Loaded rollout
scripts release old replay and policy IPC references, pause while keeping their environment,
then attach only to a new ready generation and load its policy. The outgoing owner records
`waiting` only after successful teardown. An attachment holds the same lifecycle lock until
its client mappings are registered, so invalidation cannot race a late attachment. No file
lock or discovery polling is added to ordinary per-step collection.

Replay data is discarded with the old allocation; training state resumes through checkpoint
restoration before initial policy publication. Dex-rl uses its declared algorithm checkpoint hooks. Publication cursors and policy-version
comparisons are scoped to each allocation,
and reconnecting clients must not retain them from the old storage. Learner restart keeps the
same rollout scripts alive and does not depend on `rollout_stage="reuse"`, which controls
separate scripts. Final experiment shutdown explicitly records `stopped` so disconnected
rollouts stop waiting; it is separate from a learner replacement. Forced cleanup or an owner
crash does not establish a successful drain or guarantee recovery of CUDA IPC clients.
`utils/live_owners.py` continues to prevent duplicate owners of a live name within a process.
See [simulator and learner lifecycles](docs/learner_lifecycle_design.md).

**Elastic learners.** `elastic/topology.py` records explicit collector
and learner placements. Initial membership uses every configured slot; resize
adds or removes the specified GPUs on one server. Worker IDs and allocation names
are stable; dense learner ranks belong to a membership generation. A plan does
not reserve slots or supply replay/policy transport. `ElasticCollectives` owns
native NCCL grow/shrink and replaces CPU Gloo control groups at each boundary;
DDP uses that same full-cohort Gloo group for its constructor and bucket-order
agreement. A singleton DDP group silently corrupts reductions when ranks rebuild
buckets in different gradient readiness orders. Gradient hooks use fused NCCL
averaging, on the producer stream for a lone bucket or one reusable communication
stream for multiple buckets. Producer events and CUDA futures guard bucket
reads and consumption without host waits; record_stream protects allocator reuse.
Coordinator commands wake a blocked receiver on a separate Store connection;
membership agreement rides the existing CPU stop vote, with no training-thread
Store polling. Iteration accounting reuses buffer reports and supplies the post-read
fence without another scan or barrier; status snapshots are requested on demand.
Single-member votes/totals skip peer communication. Stop the receiver before owner
metadata teardown. Command queues require PyTorch 2.11. Replay ownership/lease
completion fences remain required.
`dex_scale status NAME [--json]` reuses live learner-control discovery to report
per-server learner and rollout GPUs. Elastic learner placement comes from committed
membership (the `local` key resolves to the queried coordinator); rollout GPUs come
from active/starting requests, excluding retired and failed scripts. Fixed jobs
require the full server cohort. This adds only on-demand control-plane work;
`status` without a name and `status config.py` retain their cluster views.
All algorithm collectives use dex-rl's explicit collective context.
`LearnerMembership.apply` validates complete plan/configuration/NCCL-version
agreement and `Algorithm.completed_updates` on existing learners before entering
old collectives, calls declared core
algorithm hooks, restores canonical training state only on joiners, and rebuilds
reducers without replacing surviving replay or policy allocations. Calls run on
every old and joining learner at a common training boundary. Export/restore
failures reach the cohort before NCCL mutation; a joiner must restore the agreed
iteration. Any collective or membership failure fences
that participant; `ElasticLearnerManager` fences and boundedly stops its peers.
`NodeConfig(elastic=True)` starts one independently supervised storage owner per
`learner_gpus` entry; the GPU list remains the initial placement and has no second
count setting. Resize selects actual GPUs explicitly; child startup acquires the
slot reservation before admission. Initial capacity is divided among starting learners; each added
learner contributes another equal shard. Per-learner batches stay fixed, so global
batch grows. `run.resize(gpus=["cuda:5"], server="HOST:PORT")` and
`learner resize NAME --server HOST:PORT --gpus cuda:5` add only the listed GPUs.
`shrink=True` / `--shrink` removes only those GPUs in one coordinator transaction.
Other placements remain; empty lists and absent removals are rejected. The
embedded API omits `server` for the coordinator's server. There is no separate
learner count or node-selection argument. At least one learner must remain. Removing
the first learner transfers checkpoint selection history and W&B ownership to the
first survivor after saving recovery state and flushing the original run. Survivors
never reload training state. Existing checkpoint files stay on their original host.
Elastic
learners are shards of ONE node allocation on the fixed cohort's claim path:
`buffer_name` is the allocation, its `SlotManager` grid is sized for
`SharedMetadata._MAX_SHARDS` (16) equal shards of `capacity_slots // initial_learners`,
and a shard exists only while its owner holds its bit in the metadata present mask.
`ElasticLearnerManager` assigns each joiner the lowest free shard index on its node
(`shard_layout = {index, shards, create}`); the node's first learner creates the
allocation, session, ready flag and policy version counter, later joiners attach.
Owners register after publishing IPC handles; writers map only PRESENT shards, refresh
on the membership epoch (one lock-free int read per claim, every path) and take a
colocated shard first exactly as a fixed cohort does, so a colocated collector spawns no
cross-GPU P2P copy process. A leaving owner withdraws its policy export, marks its shard draining (no new claims),
waits for FILLING claims to finish or be swept, frees the shard's resident data,
deregisters and waits for writer mappings to drop; the
allocation's metadata, counters and session survive. Collectors attached to that
owner's policy re-attach to another rank before detaching the shard. A node's LAST
leaving shard tears the allocation down like a learner stop; that node's collectors
then wait for a new local learner. Data never crosses nodes: a remote learner owns
shard 0 of its own node's allocation and is fed only by collectors on that node:
expanding to a node the job does not occupy needs both roles at once (`learner resize --server
HOST:PORT --gpus cuda:N --collectors cuda:M`; collectors are submitted first and withdrawn if
the learner admission fails; the lockstep cohort pauses until those collectors deliver their
first horizon; shrinking a node's last learner with collectors still there is refused); `rollout add --server HOST:PORT` discovers, claims and submits a collector on that node's
DexScaleServer; the coordinator tracks it through its worker's HTTP endpoints only (no
node-local heartbeat/marker files), restart discovery stays node-local. There is no network
replay transport and no routes manifest. Shards of one allocation share intake/training counters, which
status counts once per node; a node's last shard retires them into job totals.
Joiners receive the donor's training state as NCCL broadcasts on the NEW communicator
(256 MiB dtype buckets, GPU to GPU; the c10d libuv TCPStore resets on any value >= 16 MiB,
so only the tensor-free state skeleton goes through the store, before the transition).
Logical windows remain single-shard, so an elastic cohort cannot run `window_mode=logical`
(default and trailing windows do). `claim_locality` still governs spill-over: under the default `require` a colocated
collector never writes into another GPU's shard, so a learner GPU without a collector
starves and stalls the lockstep cohort; an elastic job whose learner GPUs are not all
collector GPUs must run `claim_locality: prefer` (collectors without a colocated shard
always use the full order).
Losing all authored collectors can
exhaust replay; a resize still needs an iteration boundary.
Preparation failure cleans only joiners; after boundary publication, failures
require cohort recovery. Cached acknowledgements never bypass cancellation or
liveness checks. Failed joiner cleanup fences the cohort. Store
failures cannot skip process cleanup; an unconfirmed stop reports `recovery_required`.
Status derives its PID, generation and replay capacity from one committed membership
snapshot; replay snapshot reads precede the lock that installs membership and totals.
Unknown resize outcomes are never retried. The
coordinator owns operations in memory; it has no durable recovery. The ordinary
elastic launch starts on one node and retains its authored collectors there;
expanding to a new node admits both learners and collectors on that node.
A general m/n/k plan alone is not an
executable deployment. Real runner tests cover continuous collection through
growth/shrink/regrowth, logical/trailing windows, and DexScaleServer HTTP admission on
loopback. Native two-GPU tests cover PPO/SAC/TD3 and original-rank-zero removal in
the embedded runtime. Physical multi-host execution, simulator collection and
more than two learners remain unqualified. Live learner modification, collector
reward statistics and persistent recorder attachment require fixed membership;
their control groups and session ownership do not yet migrate with elastic jobs.
See [elastic learners](docs/elastic_learners.md).

**Landing order for compose helpers.** `replay_buffers/slot_buffer.py`, `replay_buffers/config.py`
and `learners/dex_rl.py` import `check_composition`, `check_window_retention`,
`validate_replay_intake` and `probe_window_starts` from `dex_rl.buffers.compose`. A paired change
that adds or renames one of these lands in dex-rl first and the CI `dex_rl` pin advances before
the dex-scale MR merges; removals land in dex-scale first. Out of order, every learner process and
the whole CPU pre-gate fail at import.

**Draw-path guardrails are dex-rl's.** Slot ids are validated against the sampler's view (this
host's shard window) in `SlotTable.select_windows` / `select_blocks`, and a sampler's
`window_starts` is probed once at bind through `compose.probe_window_starts`; this host
calls the same helpers, adds none of its own, and keeps its per-draw path sync-free.

**Writer-side fault fences (dex-scale, host-only, perf-neutral).** `SlotManager.claim_range`
returns the `(sequence, generation)` that `claim_block` stamps; `SharedGPUStorage`
keeps it as `writer_claim` and probes it lock-free before every `write_timestep` /
`set_batch_tensor` of the current claim (two vectorized compares over the range, no CUDA work),
so a live-but-stalled writer whose range the stale sweep handed to another writer
stops copying into the new owner's rows; its `mark_complete` and `abandon_slots`
are fenced on the same identity plus `worker_id`, and `abandon_slots` flushes and
synchronizes its writes before the range becomes claimable. `SharedMetadata`
acquires its non-robust POSIX semaphore under `metadata_lock_timeout_s` (30 s
default, a `NodeConfig.replay_buffer` key) and raises
`MetadataLockTimeout` (holder died mid-mutation) instead of hanging every process;
the frozen-policy blocking publish gives up after `NodeConfig.frozen_publish_drain_s`
(default 5 s) on a wedged reader count. The learner agrees on checkpoint identity and lookup errors through its active
collective context before loading. These close the fault-path races the race review
confirmed; fault-free runs had no training-data hazard.

**Policy-library checkpoint metadata.** `policy add --best_group` records the selected
`Best/<group>` score in entry metrics and the latest run summary separately under
`run_summary`. Stable best filenames carry no update counter, so a mutable best
reference leaves `at_iter` unknown instead of borrowing the latest run update or
fetching weights just for metadata. `--snapshot` records the frozen file's own
counter from its already-downloaded bytes.

**Claim locality (dex-scale, host-only).** `NodeConfig.replay_buffer["claim_locality"]` travels in
`BufferConfig` to every writer. `SlotManager` orders EMPTY grid positions pure-local, straddling-local,
foreign; under the default `require` a colocated writer whose claim fits one shard takes only the
pure-local tier and waits while it is full, under `prefer` it falls through to the first free tier.
Writers with no colocated shard and claims that span shards keep the full order in both modes, and a
recycling retention's victim stays the table's, by age.

**Evaluation service (dex-scale, one evaluator per experiment).** dex-rl owns what an
evaluation is: `EvaluationRunner` over a deterministic `PolicyRuntime`, `Eval/*` metric
names and the `EvaluationConfig` schema. dex-rl's learner-loop evaluation block is never
wired here because the dex-scale learner has no environment. Dex-scale owns where and
when one runs: `ExperimentConfig.evaluation` (`EvaluationConfig`) travels as
`--evaluation <json>` (`EvaluationSettings`) to the orchestrator; only node rank 0 builds
an `EvaluationManager`, which polls `nn/last_*.pth`, evaluates every `every_checkpoints`-th
new checkpoint on one idle worker (preferring non-learner GPUs, requiring
`kit_cameras_enabled` for Kit/sensor video sources) by submitting
`runners/eval_policy.py` with `create_new_stage`, and never attaches to the live policy
IPC (a reader would join the owner's connection count and throttle frozen publishes;
checkpoints are the policy source). The evaluator reuses `create_isaac_env` with the
checkpoint's recorded `dex_rl_exp.yaml`, `PolicyPlayer`, and Isaac Lab's native
step-driven `VideoRecorder` appended to `env.video_recorders` after construction
(`VideoRecorderCfg.source`: `visualizer:kit`, `visualizer:newton`, `sensor:NAME[:rgb|depth]`).
Results append under a file lock to `<run_dir>/eval/eval.json` with clips in
`eval/clips/` (`utils/eval_records.py`); `metrics.json` keeps its single learner writer.
For dashboard display only, an absent episode-reward key retains the last observation
and its update/time. Explicit non-finite rewards publish `reward: null` and
`reward_nonfinite: true`; both dashboards show that warning until a finite observation
arrives. Unknown reward remains distinct. Training and best-checkpoint scores stay fresh-only.
`/server/state` and `/server/orchestrator_history` embed `eval_summary`,
`GET /experiments/<run>/eval/clips/<file>` serves clips and
`POST /experiments/<name>/eval` (also `dex_scale eval run`, the dashboard's "Evaluate now")
submits on demand with field overrides. When the run has `wandb_url.txt`, the evaluator
logs `Eval/*` and `Eval/Video/*` into the training run keyed by `update`. Only dex_rl
agents are supported. An in-flight evaluation
blocks the next scheduled one until its record lands or `inflight_timeout_s` passes.
`recorder` is a pool worker role: `dex_scale serve --recorder GPU:IDX[:viz]` spawns that
slot with its visualizer (default `rerun`, ports reported in discovery) and
`--worker_role recorder`; collector discovery skips it. Isaac Lab owns a loopback-only
Rerun CLI server and closes it with its visualizer. Stage reuse retains the visualizer;
full simulation teardown stops its server. Dex-scale does not intercept SDK server startup
or disconnect. `install_recorder_recording_id()` preserves one browser recording identity
across plays. The recorder disables scalar live plots through
`utils/rerun_lifecycle.disable_live_plots()`. A dormant clip recorder (`agents/dex_rl/recorder.py`, agent
`dex_rl_recorder`) runs on it when `EvaluationConfig.recorder=True`, with
`recorder_envs` envs: same env/policy wiring as a collector through
`RolloutManager._script_args`, policy attached through the learner session with a
private `copy`, no replay storage, no env-info publication. It records a deterministic
`recorder_video_length`-step clip every `recorder_every_versions` policy versions or on a
request file under `eval/record_requests/` (`dex_scale eval record`,
`POST /experiments/<name>/record`, dashboard "Record clip"), appends a `kind="clip"`
record and logs `Eval/Video/*` into the training W&B run. Clip records never replace the
evaluation headline in `eval_summary`.
The dashboard's Policy Player (`dex_server/recorder_control.py`; `GET /recorder`,
`POST /recorder/play|stop`) plays any checkpoint on that recorder worker with no
orchestrator or learner involved: `runners/eval_policy.py` is submitted through the worker
`/submit` path with `reuse_sim`/`create_new_stage`, plays real-time paced until `/kill`
or a bound, and the panel embeds the recorder's rerun web viewer.
`dex_scale dashboard --web --recorder HOST:PORT [--viewer URL]` drives one recorder worker's
own HTTP API directly with no DexScaleServer (`/info` is self-describing: role, visualizer,
device, rerun ports); `--servers` is then optional. The Policy Player drives only that
worker: no server selector, and without `--recorder` the panel is disabled.
`PlayRequest.replay_revision` pins dex (with the dex_tensors its tree ships) and
fabrics-sim to the commits in the run's `resolved_dependencies` through per-commit worktrees the
play script imports from (`utils/revision_pins.py`) and restores afterwards; shared checkouts are
never modified, the stage is fresh, and a differing dex-rl/dex_scale build, a dirty or unrecorded
run, or a run from before dex shipped dex_tensors is refused. Runs recording the former
`dextrah` or `dextrah-unified` repository name are also refused; replay those with their recorded workspace.
The web dashboard binds to `127.0.0.1` by default; `dashboard --web --host ADDRESS`
explicitly exposes another interface. Its control endpoints are unauthenticated,
so remote access should use an SSH tunnel or an authenticated access layer.
The dashboard's Tasks tab (`GET /api/tasks`) pivots on the task: registering workflow
script, experiment configs (imported in isolation by `load_experiment_summary`, failures
shown not raised), Policy Library entries, runs across servers (history entries carry
`tasks`) and the latest evaluation; `POST /api/launch` starts a detached `dex_scale launch`
for a config under `experiments/configs` and ▶ Play hands a policy to the Policy Player.
Server cards carry two controls: "↻ pool" posts the server's `/pool/restart`; "✖ kill"
cancels the server's OSMO workflow through the `osmo` CLI on the dashboard host (every
server of that workflow dies; the confirm names them) or, for a server with no workflow,
posts `/pool/stop` so the local `serve` owner tears down and exits. Port-forward registry
rows for a cancelled workflow are left for `dex_scale osmo reconcile`. The Servers header's
"⟳ consolidate" (`dex_scale osmo consolidate`, `POST /api/osmo/consolidate`) runs
`reconcile --fix --prune`, `refresh` and `start` in one pass: rows of dead workflows go,
mismatched rows are repaired, running workflows without a row are registered, missing
tunnels start. A dashboard started with `--servers` keeps its fixed list; one started
without follows the registry on the next poll.
See [evaluation service design](docs/evaluation_service_design.md).

**Collectors on the go (dex-scale, host-only).** `dex_scale rollout add|remove|status NAME
--servers HOST:PORT` reaches the running orchestrator over its learner control channel
(actions `rollout_add` / `rollout_remove` / `rollout_status`, validated in
`orchestration/control.py`); there is no host-local state-file tool. `BaseOrchestrator.add_rollout`
checks task admissibility, claims the worker GPU for the run before submitting and releases it
on refusal, holds the request under probation for `wait_seconds` until the collector's first
heartbeat (a startup failure answers the request with the worker's error and drops the
collector), and adds the GPU to the restart pool; `remove_rollout` releases the claim when the
GPU has no collector left. `rollout add --asset_trees JSON` (the `ExperimentConfig.asset_trees` form)
brings the added task's trees: the orchestrator checks names, pinned roots and the fabrics-sim table
without fetching (the collector fetches before construction) and refuses, before any claim, a tree
the run already reads at another root and a new tree on a multi-node job. The run's tree set is an
append-only union in `RolloutManager.asset_trees`: a request's trees reach its own submission while
it is tracked and join the union once admitted (at submission with `--wait 0`, else after its first
heartbeat), so a dropped request leaves none behind; later submissions and restarts carry the union,
running collectors are not touched. Admission rewrites the launch record's `asset_trees`
(`launch_provenance.record_asset_trees`, atomically) and the learner reads that field at each
checkpoint save, so checkpoints and evaluation see the added trees; embedded orchestrators have
no launch record and their checkpoints keep the learner's own pins. `RolloutManager` never reuses a rollout index, fixes a task's
per-task args for the run, and matches finished-script markers by stem (the worker appends a
timestamp on a name collision). The lost-task shutdown rule covers authored tasks only.
`ExperimentConfig.max_num_tasks` reserves task one-hot slots (and selects the multi-task
orchestrator) so a task can be admitted later; the slot keeps `Info/task_N/*` labels for the
storage lifetime. The host owns the one-hot width: every node that loads the dex-rl YAML binds
a root `num_tasks` the recipe spells to `max_num_tasks` (`utils.task_id.bind_num_tasks`, in the
rollout and in the learner), a recipe without the key is untouched, and a `task_args` token
that disagrees is refused. The learner relabels dex-rl's slot-indexed `Info/task/<k>/*` and
`Info/task_frac_<k>` to the slot's label under a `learner` segment (`Info/<task name>/learner/*`,
`task_<k>` for a reserved slot) before logging, so the algorithm's per-task statistics land
beside the collectors' `Info/<task name>/*` reports and cannot overwrite one; dex-rl stays
name-free. Elastic jobs use the same path; each collector writes to its node's
replay allocation, including collectors admitted on remote learner nodes.
Multi-node jobs admit only authored task names, using the launch-time task map; spare
one-hot width does not authorize node-local assignment of new task identities. New
single-node tasks may consume unused slots, which are never reassigned. Every collector
must match the published observation/action and replay payload schemas before attachment.
Scalar Info reports may expand through `lifecycle/info_schema.py`: generation-scoped
collector proposals enter the existing learner CPU vote, all ranks prepare and commit
an identical append-only reporting union, then collectors attach it between horizons.
Missing fields contribute zero per-field counts; episode ratios keep their own divisors.
Collectors publish established replay while waiting, with no backfill of pending reports.
Existing tensors/IPC views are never replaced. Learner resize holds reporting changes
at a boundary and bootstraps each new shard with committed scalar fields before export.
Only admission performs schema agreement/attachment; ordinary collection adds no schema
RPC or per-step synchronization. New per-environment Info payloads and changes to existing
declarations are refused. This reporting contract does not change algorithm TensorSpecs.
Collector mutations serialize with monitor recovery, but health waits release that
control-plane lock. Unconfirmed submission/cleanup retains tracking and claims;
dynamically submitted scripts carry unique invocation identities.
Learner construction captures the launch task-slot map and reserved width for every
fixed or elastic placement, including remote children. The rollout manager owns a
separate mutable copy for admission. Adding a collector task must not change the
checkpoint identity passed to a restarted learner. This does not add live-admitted
tasks to checkpoint metadata; declare playback slots at launch.

## dex recipes

An experiment can take a single-stage dex training recipe
(`configs/train/<task>/<name>.yaml` in that repo) as the base of its `task_args`:
`task_args=recipe_task_args(recipe, {...})` from `dex_scale.integrations.dex`. The
recipe supplies its run variant (`algorithm`, `distill_modality`, `teacher_ckpt`,
`init_policy_ckpt`) and its `hydra_args` (algorithm and env overrides); the experiment's overrides
win. The experiment still states `tasks`, `envs_per_rollout`, seed and W&B identity. dex-scale builds
the task's registered agent YAML. The helper does not forward or compare the recipe's `config_path`;
callers must ensure it matches that YAML. A test registers each shipped recipe-backed config's task
and checks the task, the YAML and the asset trees; this is not runtime validation of arbitrary recipes. Values
the recipe leaves `???` must be stated (`None` or `''` is unstated). Recipe flags without a
`task_args` equivalent, `mounts:`, `pbt.*` and stage chains are refused, and so are overrides naming
the experiment's own settings (`task`, `num_envs` and dextrah's authoritative `HOST_OWNED_FLAGS`,
including seed, W&B identity and process-layout flags) or `config_path`. The recipe
path is relative to the dex checkout importable where the experiment is loaded (the
launch record keeps that checkout's commit under `launch_host_dependencies`); dextrah's
`load_recipe` imports no torch, dex-rl or simulator code. The experiment's `asset_trees` are
`recipe_asset_roots(recipe)` plus `fabrics_tree_roots(...)` for the trees fabrics-sim pins that the
task reads (a Kuka-Allegro task: `kuka_allegro`, `fabrics_objects`); dextrah never restates those in
a recipe. dex-scale does not reproduce dextrah's training-script teacher-ADR pin, so distillation
configs keep `env.start_at_max_adr` as an explicit override.

## Commit-pinned asset trees

`ExperimentConfig.asset_trees` maps a tree name to its pinned root
(`hf://datasets/<org>/<repo>@<40-hex>/<folder>`), next to the experiment's deps and datasets. The run's
trees cover every task it hosts and its agent config, and a tree name keeps one root for the whole run;
`rollout add --asset_trees` extends them for an added task. Hugging Face owns the cache
and locking; fabrics-sim's `tree_dir` returns the pinned folder. Cached payloads are trusted,
not rehashed at launch; use `hf cache verify` to check suspected cache corruption.
The complete root string identifies the content. A fabrics tree must match its installed
library's table; a mismatch requires a checkout of the training commit. Checkpoint replay
compares recorded pins before fetching. The `asset-tree://` parser matches dextrah's `split_tree_reference`
(a test keeps them equal; any `asset-tree:` value counts as a reference, so a malformed one is
refused). Every launch, `--skip_setup` and server launch included, fetches the roots on every
server through `dex_scale.runners.fetch_asset_trees` scripts named after the run (a no-op once
cached). Fetches are submitted to every server before waiting concurrently; any failed server
ends monitoring without waiting for a slow peer and stops accepted siblings by job identity.
Setup also stops sibling OSMO dataset downloads on failure or interruption. Legacy servers
without job identities are monitored with a warning; automatic cleanup never falls back to
name-only stops. Cleanup runs across servers concurrently, preserving submission order within
each server and reconciling lost stop replies without resending a stop. Setup handles servers in
order, submitting each server's datasets sequentially before monitoring them concurrently.
Healthy OSMO dataset provisioning has no elapsed-time limit; consecutive unreachable status
polls fail after 180 seconds with an unknown outcome, and a healthy status resets that budget.
A script removed from the server fails its wait immediately. Interrupted submissions name the
script/server to inspect without cancellation. A failed git wait leaves the checkout to finish.
A cold asset-tree fetch may take up to `ASSET_FETCH_TIMEOUT_S`, which server launch adds to
its request timeout.
For multi-node server launches with asset trees, the client validates placement, claims all target
workers, runs dependency setup unless skipped, and waits for fleet-wide prefetch before any
`/server/launch` submission. Each server then checks the same claims, skips the completed setup,
and rechecks its cache before submission. Preparation failures release the client claims;
unknown submission outcomes retain them for inspection. Single-node and tree-free server
launches retain server-owned setup. Asset trees use Hugging Face only. The release trees in
`nvidia/dex-assets` are public and need no token. Tree-free runs need no token.
Hugging Face reuses cached files under `HF_HUB_CACHE`.
`dex_scale osmo serve --hf_token` mounts the `hf-token` credential (the bundled workflows do not
require it), `start_dex_server.sh` sets `HF_TOKEN_PATH` when it is mounted and installs
fabrics-sim with its Hugging Face dependencies. The launch host's dex and fabrics-sim
decide the recipe values and roots (`launch_host_dependencies` in the launch record); the
orchestrator warns when they differ from its own host's commits as it writes that record. `--asset_trees`
JSON travels like the other orchestrator args to every rollout, recorder and learner, and the launch
record keeps it. A rollout prepares the trees before building its env, and the learner before building
its algorithm. The evaluator and Policy Player use the checkpoint's launch record when present
and otherwise use `extra_state.asset_pins`. New records map tree names to roots. Historical
records containing a root and manifest digest are read by their exact HF root; old version
folders remain addressable at their recorded commits. Unsupported storage roots fail with
recovery guidance. Preparation fetches missing files, so elastic joiners, `rollout add --server`
collectors and a standalone recorder need no separate fetch. Each script replaces Dex's plain
run mapping; a tree-free run clears an existing mapping.
Root strings and local snapshot paths enter the simulation fingerprint, so changed inputs
rebuild the stage. Pinned replay retires consumers before restoring modules and terminates the
worker if retirement fails. A pinned fabrics revision predating the commit-pinned asset API
is refused before evaluation; replay it from the run's recorded dex-scale workspace.
The task resolves its own `asset-tree://<tree>/<path>` references
against its mapping. The same references in the dex-rl run config (vision background directories) resolve
only in the copy handed to assembly (`with_tree_paths`); the recorded `dex_rl_exp.yaml` keeps the
portable references. Nonempty asset mappings require Dex even for generic environments,
because checkpoint schema parsing stays in `integrations/dex/asset_inputs.py` and delegates
to Dex. Preparation checks this dependency and tree names before fetching. Tree-free runs
and checkpoints, including an explicit empty `asset_pins` mapping, require no Dex import.
Raw tree fetching and reference resolution also remain independent of Dex.

Checkpoints record the run's pins (`asset_pins`: the learner's prepared pins plus the trees
`rollout add` brought, from the launch record at save; the learner's root wins) and, as a ledger, the input checkpoints the
run consumed (`asset_lineage`, in dextrah's entry form): the teacher when the algorithm consumes
one, the init policy, and the latest `learner modify --checkpoint` swap (`live_checkpoint`).
The learner resolves each input once, hashes it and hands assembly that file. Runs swap assets:
resume and live swaps accept a checkpoint trained on other tree versions, report the differing
trees and continue on the run's trees; evaluation builds a checkpoint's recorded pins (its launch
record's trees when it recorded none). Lineage is never enforced: a resume keeps the restored
record with this launch's inputs written over it, and an input that cannot be read is skipped
with a warning. Collectors record nothing; elastic joiners record their own launch inputs.
Strict provenance checks belong to dextrah's deploy readers.

OSMO server workflows require an explicit operator-built runtime `--image`.
Build it with `docker/build_rdma_image.sh --base BASE_IMAGE --tag IMAGE`; custom
workflows may provide their own image default. Registry copying and published
DexScale runtime images are not prerequisites.

## Physics and camera renderer per Isaac Lab instance

Isaac Lab owns preset selection and validates each name against the task cfg's declared
variants. Dex-scale routes the selection through dex-rl's `create_isaac_env(task_overrides=)`
as native `physics=NAME` / `renderer=NAME` tokens; neither host maintains a preset allowlist.
Experiments own both selections: `NodeConfig.physics` and `NodeConfig.camera_renderer`
accept one name for every rollout worker or a map keyed by `"<gpu>:<worker_index>"`.
`dex_scale launch experiment.py --physics NAME --enable_cameras NAME` overrides those fields
on every node after `--set`; each flag requires a name or `GPU:IDX:NAME` tokens.
Omitted launch flags preserve the authored per-node values. `None` and unlisted slots keep
the task's own defaults. There are no pool preset selections or inheritance from
`DEX_PHYSICS` / `DEX_CAMERA_RENDERER`.

`NodeConfig.physics` → orchestrator `--physics` → `RolloutManager.physics_for` →
`dex_scale.runners.rollout --physics` → `config["physics"]` → `DexRLRollout._resolve_physics`
passes the selection to dex-rl as a `physics=NAME` token (`None` adds no token and leaves
the task cfg's default engine, Newton on most Isaac Lab 3 core tasks). Per-slot selection needs `worker_index`, which only
the DexScaleServer HTTP discovery reports — a registry-discovered worker raises rather than guessing.
`parse_per_worker_map` (worker_pool_manager) is the one parser of the `GPU:IDX:VALUE` vocabulary and
rejects a slot given twice; `dex_scale serve` rejects a `--viz` entry for a slot
`--gpus` does not spawn (`check_worker_slots`). Right after discovery and before any rollout is submitted,
`RolloutManager.check_worker_presets` resolves every worker the run uses and rejects a slot-map entry
none of them occupies; the orchestrator then shuts the run down, learner included, instead of
orphaning it. A rollout restart keeps the failed rollout's effective (physics, camera renderer): only
an idle same-GPU worker resolving to the same pair is a candidate, otherwise the restart is refused
with a log line. Backends are selected per worker slot, not per task: `MultiTaskOrchestrator` cycles
tasks over workers in requested GPU order (explicit preset slots are prioritized),
so a slot map cannot bind a backend to a task. Native task selector tokens in
`per_task_args` remain task-specific defaults; an explicit worker selection overrides them.
Provenance: the resolved experiment selections land in `dex_scale_launch_config.yaml`
(uploaded to W&B by the learner); rollouts print the selection at env creation.
The learner's `dex_rl_exp.yaml` adds a uniform collector physics/renderer selection to
`task_overrides`, so standalone dex-rl playback, the evaluator and the Policy Player
inherit the training engine and renderer from that saved configuration. The orchestrator
resolves the selection from its rollout assignments (`RolloutManager.playback_presets`)
before submitting collectors and writes it to the launch record's `playback` field; the
learner copies only that field. A multi-node cohort keeps a selection only when every
collecting node authored the same one without a per-slot map. A mixed selection has no
single playback default: the orchestrator warns and the learner omits that selector.
This records launch selections only; it does not claim to follow later collector changes.
Reuse compatibility and learner resume semantics remain unchanged. Embedded learners
without a launch record retain their authored task tokens.

Evaluation worker selection checks Kit camera capability for the requested video source,
not the saved renderer. An inherited RTX/custom Kit camera preset requires a capable
evaluation pool even without video, or a GPU pin whose eligible workers all have that
capability. The Policy Player's recorder needs the same startup capability.

`dex_scale serve --enable_cameras` is a boolean startup capability for Kit cameras.
It accepts no renderer value. `--viz` remains a serve option for interactive visualization.
Never pass a renderer name as AppLauncher's boolean `enable_cameras` value. On launch,
`--enable_cameras NAME` selects the camera renderer; names include `rtx`, `isaacsim_rtx`,
`newton_renderer`, and custom presets declared by the task. The Kit path continues to
reject `ovrtx`.

Internal APIs and experiment configuration keep `camera_renderer`:
`NodeConfig.camera_renderer` travels through orchestrator
`--enable_cameras`, `RolloutManager.camera_renderer_for`, rollout `--enable_cameras`,
`config["camera_renderer"]`, and `DexRLRollout._resolve_camera_renderer` to the
`renderer=NAME` token in `create_isaac_env(task_overrides=)`. `None` keeps the task cfg's
own renderer; Isaac Lab resolves the token. Running workers cannot gain startup
capabilities: `RolloutManager` refuses an RTX request for a worker whose discovery reports
`kit_cameras_enabled: false`, and native Isaac Lab owns camera initialization checks.
Adding Kit camera support requires a worker restart with `serve --enable_cameras`.
Changed physics or renderer selections refuse reuse and require a fresh simulation.
`NodeConfig.camera_renderer` is unchanged. Do not expose a `--renderer` flag: Isaac Lab's
`AppLauncher` forwards that namespace key to Kit as the RTX render mode.

## Future Refactoring: replace gc-walk teardown with owner-side `close()` / `release_state()`

The persistent-worker design keeps Python, Isaac Sim, Dextrah, fabrics-sim and policies
loaded across scripts. Historical teardown used recursive walks that resized tensor
storage. Such walks are unsafe for retained physics because observations and controller
state can alias graph-owned arrays. The persistent reuse path now uses native Isaac Lab
detach and reference release; it must not call `force_clear_isaaclab_env` or the
environment's full `close()`, which clears the simulation instance. Dextrah's
`DexProgramEnv.close()` already releases its own program buffers
(`Program.release_buffers()`) with no cleanup walk. Remaining full-teardown helpers
still need owner APIs.

The right architecture: each owner exposes a `close()` / `release_state()` method that frees its own state. `force_clear_isaaclab_env` becomes a thin orchestrator that drops the env reference and calls registered hooks — no `gc.get_objects()`, no brute-force `.data = empty(0)`, no class-name string matching.

### What needs to move to proper close() / release_state()

**`fabrics-sim` repo** (currently in `src/fabrics_sim/cleanup.py::teardown_all` name-matched walks):

- `fabrics_sim.prod.kinematics.Kinematics.close()` — null `batch_link_jacobians_torch`, `batch_link_transforms_torch`, `batch_link_spatial_velocities_torch`, `batch_joint_axes_torch`.
- `fabrics_sim.fabrics.taskmap_container.TaskmapContainer.close()` — null `M_leaf`, `M_energy_leaf`, `_jac`, `_x`, `potential_force_lhs_leaf`, `geometric_force_lhs_leaf`, `energy_force_lfs_leaf`, `energy_scalars`.
- `fabrics_sim.fabric_terms.body_sphere_3d_repulsion.BodySphereRepulsion.close()` — null `metric`, `force`, `expanded_dist`.
- `fabrics_sim.fabric_terms.body_sphere_3d_repulsion.BaseFabricRepulsion.close()` — null `_base_metric`, `_accel_dir`, `_signed_distance`, `_in_collision`.
- `fabrics_sim.fabric_terms.joint_limit_repulsion.JointLimitRepulsion.close()` — null `metric`, `force`, `ones_like_x`.
- `fabrics_sim.fabric_terms.attractor.Attractor.close()` — null `metric`, `force`, `position_error`, `ones_like_x`.
- `fabrics_sim.energy.euclidean_energy.EuclideanEnergy.close()` — null `metric`, `force`.
- `fabrics_sim.integrator.integrators.DisplacementIntegrator.close()` — null `_forces`.
- `fabrics_sim.fabrics.kuka_allegro_pose_fabric.KukaAllegroPoseFabric.close()` — null `root_metrics`, `root_energy_metrics`, `metric_inv`, `L`, `L_inv`, `root_geometric_forces`, `root_potential_forces`, `root_energy_forces`, `default_config`, `_native_palm_pose_target`, `_palm_pose_target`, `energies`, `_pca_matrix`.
- `fabrics_sim.taskmaps.upper_joint_limit.UpperJointLimitMap.close()` — null `upper_joint_limits_batch`.
- `fabrics_sim.taskmaps.lower_joint_limit.LowerJointLimitMap.close()` — null `lower_joint_limits_batch`.
- `fabrics_sim.taskmaps.linear_taskmap.LinearMap.close()` — null `linear_map`.
- `fabrics_sim.taskmaps.robot_frame_origins_taskmap.RobotFrameOriginsTaskMap.close()` — null `link_indices`.
- `fabrics_sim.worlds.world_mesh_model.WorldMeshesModel.close()` — null `mesh_ids`, `mesh_indicator`.
- All Warp arrays held by the above should also be released — `wp.types.array._tensor` should drop in `close()`.

**`dex_rl` repo** — `dex_rl.nn.blocks.encoders.lstm.LSTMEncoderBlock.release_state()`
sets its `(h, c)` `_state` to `None`. `neural_blocks.core.graph.BlockGraph.clear_state()`
clears the graph's recurrent states. The former backbone/head classes are no longer
part of dex-rl's model API.

Any future module that caches transient tensors as plain Python attrs (not `register_buffer`) should add `release_state()` matching this pattern.

**Isaac Lab** (native stage-reuse patch):

- `AssetBase.close()` and `SensorBase.close()` unregister callbacks and release their own
  views/data without mutating borrowed arrays; each unregisters from the weak owner registry.
- `Camera` additionally releases its renderer consumer and frame view. The shared renderer
  remains simulation-owned, and fresh camera outputs are allocated on reconstruction.
- `TerrainImporter.close()` releases origin, patch and marker references. Native physics
  geometry stays alive until full simulation teardown.

**`dex_scale` repo**:

- `src/dex_scale/rollouts/dex_rl.py::DexRLRollout.on_shutdown` now drops its explicit observation, done, episode, info, recurrent-state and aggregate references after IPC disconnect. It releases rollout-policy modules through their teardown helper. Do not restore a recursive tensor-storage walk: observations may alias live simulation buffers.
- `src/dex_scale/policy_sharing/shared_policy.py::SharedPolicy.close()` already exists and does the right thing for IPC state. No change needed.
- `src/dex_scale/utils/isaaclab_cleanup.py::force_clear_isaaclab_env` — once all of the above land, this collapses to: `env.close()` (cascades into Isaac Lab + dextrah + fabrics teardown) + the small remaining process-global purges (`_purge_replicator_annotator_cache`). No more `gc.get_objects()`.

### Why not do the refactor now

- Remaining owner methods belong in `fabrics-sim`.
  Its full teardown is separate from the native Isaac Lab detach contract.
- Do not infer safety from a lower idle allocation: a storage sweep can free arrays still
  referenced by a live graph. Verify old owners collect and retained arrays stay valid.

### How to validate during the refactor

After each `close()` is added and the corresponding walk is removed, the leak probe must still report flat counts across N cycles:

```bash
# In a worker between rollout scripts:
python scripts/utils/probe_worker_leak.py "cycle-N"
# Expect: gc_objs / cuda0_tensors / cuda0_mb don't grow across cycles.
```

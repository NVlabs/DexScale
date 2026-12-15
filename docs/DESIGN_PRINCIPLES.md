# dex-scale design principles

dex-scale supplies shared storage, process coordination, persistent workers and
cluster tooling. DexRL supplies algorithms and their reusable contracts.
These rules describe their integration boundary.

## 1. dex-scale never re-implements an algorithm

Return assembly, losses, targets and replay rules belong in DexRL. Dex-scale
hosts their declared data and runs their processes. A new GAE, n-step target,
bootstrap formula or replay plugin belongs in DexRL; the host must not select
algorithm behavior by its name.

## 2. Application components communicate through core contracts

An algorithm consumes the `dex_rl.core.buffer.Buffer` interface and declares
data through `dex_rl.core.types.TensorSpec`. It must not reach into a local
`SlotBuffer`, distributed `SharedSlotBuffer`, `SlotTable` or IPC implementation.
Assembly selects concrete implementations and binds them before training.

`SlotBuffer` and `SharedSlotBuffer` implement the same read contract. The local
collector also uses the buffer's write API; distributed workers write through
`SharedGPUStorage`, whose process protocol includes claims, heartbeats and
publication. `SharedSlotBuffer` is the learner view, not a writer client.

Concrete composition inside a host is intentional: `SharedGPUStorage` owns a
`TensorStore`, `SharedMetadata` and `SlotManager`; the latter runs the shared
`SlotTable` under its lock. These implementation helpers do not each need a new
ABC. Application and plugin contracts, rather than host internals, are the
extension surface. See the [package map](../src/dex_scale/replay_buffers/README.md).

## 3. Shared capabilities obey the same semantics

The buffer knob-interaction cases are shared by both hosts' test suites. Where
a capability is supported, field contents, return inputs, selection and
accounting must agree. Host scheduling constraints remain explicit: standalone
collection cannot wait on its own learner, while distributed clients can wait
for another process. Composition checks reject unsupported combinations before
collection. Passing parity cases does not establish reward or FPS parity.

<div id="slotmanager-hosts-the-slottable-the-plugins-stay-in-dex-rl"></div>

## 4. SlotManager hosts the SlotTable; the plugins stay in DexRL

dex-scale's `SlotManager` calls DexRL's `SlotTable` over shared columns. The
table owns claim selection, accounting, priorities, reset and logical-index
updates. Hosts serialize those mutations; they do not repeat the decisions or
send separate index notifications. Replay samplers, retention and flow control
use their declared plugin contracts. `MinibatchPlanner` is a separate algorithm
dependency: it orders samples after a batch has been acquired.

## 5. Configuration has one source per concern

- **Mechanism** (dex-scale `NodeConfig`): `capacity_slots`, `learner_batch_slots`,
  `learner_read`, `stale_timeout_s`, GPU/topology, `frozen_policy_publish`. The
  buffer's shape and the process layout.
- **Replay rules** (DexRL `algo_cfg.replay`): `sampling`, `retention`,
  `flow_control`, `min_complete_slots`. What the algorithm does with the buffer.
- **Window layout** (DexRL `buffer.window_mode`): `default`, `logical` or
  `trailing`, overridden through dex-scale's existing `task_args` YAML path.

The learner publishes resolved replay rules alongside the storage schema so
writers and readers use the same settings. Misplaced keys are rejected with
their correct location named. `policy` refers to the trained control policy,
not retention or flow control.

## 6. Fail loud at the earliest point; launch/rollout stay separable

- Validate configuration-only invariants during configuration resolution. Checks
  requiring discovered environment dimensions or TensorSpecs run during binding,
  before readiness is advertised and collection starts.
- Attached clients must agree with the published schema, mode and metadata layout.
  This is not a general proof that arbitrary installed code versions are compatible.
- GPU placement, cross-process waits, CUDA completion and IPC teardown belong to
  the host. Algorithms must not branch on the learner/rollout topology.

## 7. Extend the contract instead of adding an algorithm branch

An algorithm using the supported core contracts and TensorSpec layouts should
run through both hosts without algorithm-specific host changes. A genuinely new
storage capability may require extending the shared contract and implementing it
in each host. Make that capability explicit and validate it at binding; do not
hide it behind concrete-class checks, private attribute access or a second copy
of the algorithm.

The end-to-end checklist for a new algorithm is `docs/tutorial_add_algorithm.md`.

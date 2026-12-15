# Shared replay storage and reads

DexRL owns replay semantics. This package supplies the process coordination and
GPU storage needed to run them with independent writers and learners.

| Module | Public types | Responsibility |
| --- | --- | --- |
| [config.py](config.py) | `SharedStorageConfig`, `BufferConfig` | Allocation/IPC geometry and resolved replay/read configuration |
| [shared_gpu_storage.py](shared_gpu_storage.py) | `SharedGPUStorage` | Storage ownership, writer attachments, writes and publication |
| [slot_buffer.py](slot_buffer.py) | `SharedSlotBuffer` | Learner `Buffer` interface, gathers and read lifetimes |
| [tensor_store.py](tensor_store.py) | `TensorStore`, `StorageTensorSpec` | Physical GPU tensors and CUDA IPC handles |
| [shared_metadata.py](shared_metadata.py) | `SharedMetadata` | Shared coordination columns, generations and allocator lock |
| [slot_manager.py](slot_manager.py) | `SlotManager` | Locked slot operations, waiting, leases and stale-client reclamation |
| [p2p_copy_process.py](p2p_copy_process.py) | `P2PCopyProcess` | Optional process for cross-GPU writer copies |

All public types are exported from `dex_scale.replay_buffers`.
`SharedGPUStorage.tensor_store` exposes its tensor allocation/IPC component.
The local DexRL `SlotBuffer` and distributed `SharedSlotBuffer` implement the
same buffer contract over different storage.

Learners and rollouts use `self.storage` for GPU payloads and writer operations.
`DexRLLearner.buffer` is the typed `SharedSlotBuffer` used for host reports and
lifecycle management; `algo.buffer` exposes the core `Buffer` read interface
to the algorithm. `SlotTable` owns mutable
bookkeeping; `SlotView` exposes the columns used by samplers.

## Contracts and implementation ownership

```text
DexRL core contracts                         Implementations
---------------------                        ---------------
Algorithm ── uses Buffer ──────────────────── SlotBuffer (local tensors + SlotTable)
                     └────────────────────── SharedSlotBuffer (dex-scale, reads)
                                                │
                                            SharedGPUStorage
                                              ├─ TensorStore (GPU / IPC)
                                              ├─ SharedMetadata (CPU / lock)
                                              ├─ SlotManager
                                              │    └─ SlotTable (DexRL)
                                              │         └─ LogicalWindowIndex (logical mode)
                                              └─ P2PCopyProcess (optional)
```

The two buffer classes implement `dex_rl.core.buffer.Buffer`; the distributed
host does not wrap or inherit the local implementation. Algorithms use only
that contract. Dex-scale's learner keeps a typed `SharedSlotBuffer`
reference for host reports and raw-horizon consumers, while the algorithm
receives it as a `Buffer`.

Replay plugin contracts are `dex_rl.core.replay_sampler.ReplaySampler`,
`dex_rl.core.retention.Retention` and `dex_rl.core.flow_control.FlowControl`.
Their concrete implementations live in `dex_rl.buffers`. `SlotView` is the
shared slot-data schema, not another runtime component; it stays with the
buffer implementation. `MinibatchPlanner` in `dex_rl.core.planner` is the
separate training-batch ordering contract.

Assembly is where concrete hosts, algorithms and policies are chosen. The
runtime boundary uses core APIs and declared records: `Algorithm.tensor_specs`
and `bind_buffer`, `Buffer` reads, core policy operations and `TensorSpec` /
`RolloutRecord` fields. Learner integration uses declared algorithm optimizer,
checkpoint and external-collection hooks. It does not inspect concrete
algorithm attributes to discover capabilities.

`SlotManager`, `TensorStore` and IPC helpers compose concrete implementations
inside this host. Their public methods are internal host APIs; adding an ABC
for every helper would not make the algorithm interface more reusable.

`TensorStore` owns a `CUDATensorServer` for each shard. The discovery file stores
its endpoint and tensor schema; it contains no reusable CUDA reference tickets.
Every writer, reader and P2P helper obtains its own export during attachment.
PyTorch releases each imported storage's reference once. Owner close first
stops exports, then drops tensors without decrementing clients' references.
The exchange runs outside collection and sampling. Restart owners and clients
together when deploying this discovery format.

Cross-device helpers start on the first foreign write; same-device writers start
none. Generic storage/P2P callers default to `spawn`. The worker executable passes
an explicit `forkserver` context whose CPU server preloads Torch once with one BLAS
thread. This leaves the worker's thread settings unchanged and creates no server
until needed. Each helper still initializes CUDA, obtains fresh IPC references
and completes READY before accepting writes. A creator-sentinel watcher stops an
orphan helper even when its forkserver survives; forced process death is not a
successful client drain. Each helper and its imported tensor mappings are released
on normal writer close.

Landing order: this package imports `check_composition`, `check_window_retention`,
`validate_replay_intake` and `probe_window_starts` from `dex_rl.buffers.compose`; additions or
renames land in DexRL first (and the CI `dex_rl` pin moves) before the dex-scale change merges.

## Setup and runtime

1. Discover environment shapes, then build the algorithm with its rollout
   geometry. Its `tensor_specs(window_mode)` declares the required data before
   a buffer exists.
2. Translate those declarations into physical storage fields and allocate
   `SharedGPUStorage` with `SharedStorageConfig`.
3. Build `SharedSlotBuffer` over the allocated storage and call
   `algo.bind_buffer(reader)`. Validate composition before advertising readiness.
4. Writers attach to the published storage schema, claim slots, fill data and
   publish completed slots. Trailing declarations delay publication until their
   extra rows have arrived.
5. Whole-horizon algorithms use `with reader.acquire() as batch:`; SFZ uses `acquire_horizons()` for the raw horizon dictionary. Window
   algorithms call `draw_anchors`, `gather` and `end_draw` inside `update()`.
   The reader manages leases and CUDA completion; consumers do not separately
   consume or release slots through storage.

Window consumers require retaining storage. DexRL's shared composition helpers
validate that invariant and intake applicability; this host supplies each shard's
capacity and flow-control seed geometry. Draws reuse the bound plugins.
`metadata()` returns a copied CPU snapshot under the allocator lock. Internal
sampling uses a live view within the locked selection operation.

`close()` is terminal for reader operations and leaves owner storage and writer
attachments intact. It refuses an active whole-horizon acquisition and drains
outstanding window copies before releasing their sources. Repeated close is safe.

DexRL's `SlotTable` owns claims, retention selection, accounting and reset.
`SlotManager` calls it under the shared lock. Table mutations also update
DexRL's `LogicalWindowIndex`; hosts do not maintain a second set of replay
decisions. All three window modes use these components. Logical mode adds the
trajectory index; trailing mode uses declared extra rows in the rollout.

Off-policy observation statistics use core `Buffer.read_since(cursor, keys)`.
DexRL's `PublicationIndex` tracks newly COMPLETE slot incarnations independently
of claims and replay sampling. The host selects surviving local-shard rows and
leases them atomically, gathers only nominal payload rows, and releases after
GPU copies finish. With `rounds=True` the same rows come back folded into whole
writer rounds (`[num_rounds * T, envs_per_rollout, *]`, publication order); a
publication that is not a whole grid-aligned round (a shard boundary inside a
round) is refused by DexRL's `SlotTable.read_publications(whole_rounds=)` before
leasing, and the learner refuses such a shard geometry at boot when an
exploration module is configured.
Cursor progress survives clear within one storage lifetime.
The index is allocated only for window consumers; its CPU cost and the private
gather-memory limit are described in
[publication tracking](../../../docs/replay_windows.md#observation-normalizer-progress).

Sampling plugins inherit `dex_rl.core.replay_sampler.ReplaySampler`. They choose
resident slots or window anchors through `dex_rl.buffers.slot_view.SlotView`.
Their `window_starts` hook selects default/trailing rows on the payload device;
logical indexing selects complete eligible `(slot, start)` candidates instead.
`MinibatchPlanner` handles the separate step of ordering an acquired batch for
training. Neither belongs in the IPC tensor store.

Writer attachments have a shorter lifetime than the storage owner. Detach
flushes writes and abandons that client's unfinished claims; complete data and
learner leases survive. Reattachment creates a fresh client and logical stream
incarnation. The schema and capacity remain fixed. See [window modes and
attachment limits](../../../docs/replay_windows.md) for topology constraints.

## Algorithm specs and storage specs

`dex_rl.core.types.TensorSpec` is the algorithm's declaration, including
`trailing_steps`. The algorithm decides which bootstrap fields need extra rows.
Dex-scale's `StorageTensorSpec` describes the physical GPU fields after name and
layout translation, including host scalar aggregates. It does not replace the
canonical algorithm spec. SAC/TD3 return assembly stays in DexRL.

Payload allocation, copies and gathers run on GPU. Slot ownership, leases and
waiting run on CPU under the allocator lock so separate processes can coordinate
without querying GPU tensors. Shared metadata and slot selection still use
NumPy CPU views; logical index math uses Torch CPU views. Row draws use Torch on
the payload device. Renaming these modules
does not change that representation. CUDA events keep source slots leased until
their reads finish.

## Import migration

| Previous name or module | Current name or module |
| --- | --- |
| `GPUBufferConfig` in `shared_gpu_storage.py` | `SharedStorageConfig` in `config.py` |
| `gpu_buffer_metadata.py`, `BufferMetadata` | `shared_metadata.py`, `SharedMetadata` |
| `gpu_buffer_slots.py` | `slot_manager.py` (`SlotManager` keeps its name) |
| `gpu_buffer_tensors.py`, `TensorManager` | `tensor_store.py`, `TensorStore` |
| Host `TensorSpec` in `gpu_buffer_tensors.py` | `StorageTensorSpec` in `tensor_store.py` |
| `SharedGPUStorage.tensor_manager` | `SharedGPUStorage.tensor_store` |
| `GPUReplayBuffer` | `SharedGPUStorage` for allocation/writes; `SharedSlotBuffer` for reads |
| Former host storage handle `self.buffer` | `self.storage`; `DexRLLearner.buffer` now names its typed reader and `algo.buffer` remains the core read interface |

DexRL-side renames are recorded in DexRL's `docs/replay_windows.md`.

## Config migration

No aliases are kept for these pre-release renames; the old names raise at import.

| Previous knob | Current knob |
| --- | --- |
| `NodeConfig.replay_buffer_size` | `NodeConfig.replay_buffer["capacity_slots"]` |
| `NodeConfig.stale_timeout` | `NodeConfig.replay_buffer["stale_timeout_s"]` |
| `NodeConfig.learner_batch_slots_per_iteration` (node total) | `NodeConfig.learner_batch_slots` (per learner rank: old value `// len(learner_gpus)`) |
| W&B `config.data_plane.*` | `config.replay_buffer.*` (`learner_batch_slots` is per rank; `learner_gpus` and `world_size` are logged beside it) |

The `replay_buffer` configuration/IPC field keeps its existing spelling. Its
resolved value is a `BufferConfig`; `window_mode` remains defined in DexRL and
overridden through dex-scale's `task_args`.

Update imports and custom host implementations together. Existing storage JSON and CUDA
handle pickle files contain field data, not these class names; this rename does
not change their format. A separately pickled Python config/spec instance still
depends on its old module and class path and must be migrated before loading.
Persistent workers need a consistent installed code version; changing source
files does not replace classes already imported into a running process.

Scalar Info expansion uses a name-filtered IPC request so existing replay storages
are not exported/imported again. The client sends its selection (`None` for the
full export) before the server issues fresh handles. Restart owners and clients
together when adopting this handshake; it is not compatible with old processes.

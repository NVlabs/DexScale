# Data-Plane Redesign: Pluggable Sampling, Reclaim, and Tiered Storage

This document preserves the original proposal; some APIs and types below have
since changed. The current implementation is described in
[replay buffers](replay_buffer.md) and [replay windows](replay_windows.md).
The [visualizer scope](../tools/dex_scale_data_viz/README.md) identifies which
current behaviors the interactive model represents.

## 1. Proposed architecture — three planes

### Plane 1 (dex_scale, SlotManager): the Reverb triple + learner_read over our slot index

Four small knobs replace the two hardcoded sites. All operate on the
existing shm metadata array + three new columns:
`times_trained:int32`, `priority:float32` (learner-writable),
`transitions_drawn:int32` (usage counter — see granularity below).
The `tools/dex_scale_data_viz/` animation and tests model selected composition,
allocation and retention rules. Historical timing scenarios illustrate the
gap-39 observation; they do not validate every proposal in this document.

```
BatchSelector.select(meta, budget)   -> slot indices | anchors   # WHICH — composes the learner's batch,
                                                          #   and at what granularity (slots vs windows)
RetentionPolicy.after_train(indices) -> {FREE, KEEP}      # SPACE — how long data stays resident;
                                                          #   what yields under claim pressure.
                                                          #   Blocking-on-full is EMERGENT from this.
FlowControl.gate(meta, event)        -> {PROCEED, BLOCK}  # CONTRACTS — pacing/quality gates on both
                                                          #   sides, at ANY granularity (SPI blocks
                                                          #   writer claims AND learner draws — the
                                                          #   per-draw UTD pin; MinFreshRatio can gate
                                                          #   anchor draws by fresh fraction)
learner_read = "zero_copy" | "copy_out"                   # HOW the learner gets the batch — zero-copy
                                                          #   views vs one fused copy; decides LEASE
                                                          #   DURATION (whole update vs copy event)
```

Implementations (first two of each column = today's behavior, byte-identical):

| BatchSelector | RetentionPolicy | FlowControl |
|---|---|---|
| `OldestRun` (today: age-ascending, tile-preferred zero-copy) | `ConsumeOnce` (today) | `Unbounded` (today: no contract — claims proceed whenever retention yields space) |
| `VersionWindow` (RLinf: drop `< v_now−S`, prefer freshest by `(min,mean)` version) | `KeepUntilStale(S)` (RLinf: reuse until version leaves window) | `SamplesPerInsert(spi, err_buf)` (Reverb: replay-ratio/UTD as a TWO-SIDED blocking invariant — writer claims and learner draws) |
| `UniformReplay` (random miniblocks w/ replacement — FB/SAC) | `ReuseK(k)` (Reverb `max_times_sampled`) | `MinFreshRatio(p)` (RLinf: wait until ≥p fraction of selected cells are current-version) |
| `Prioritized(α)` (∝ priority^α; learner writes priorities back post-update) | `OverwriteOldest` (ring by AGE SEARCH: never free; claim overwrites oldest unleased COMPLETE — address-agnostic, tolerates shard locality; the fill→ring transition can permanently interleave the ADDRESS walk while age order stays exact. The ONLY ring legal under `view`: natural eviction + never-evict-unread) | |
| `MixedFreshReplay(ratio)` (stratified: guaranteed fresh fraction — RND demand) | `OverwriteOrdered` (ring ALLOCATOR / `claim_seq`: claims advance a global address cursor — age ≡ address by construction, k-unit claims physically contiguous, O(1) victims; FILLING/leased cursor ⇒ bounded wait; ignores shard locality — per-shard cursors for multi-learner) | |
| `UniformWindows(W)` / `PrioritizedWindows(W)` (anchor-granular iid window draws — SAC/n-step; force `copy`, reject `ConsumeOnce`) | | |

**`learner_read` — how the learner gets the batch, and lease duration**:

- `copy_out`: one fused gather at acquisition (must include the alias
  families — `_rnn_*` window initials, `terminal_*`, staged `info_*`);
  retention + lease release fire at the copy's CUDA event; slots are
  writer-visible for the whole update. Costs one transient batch duplicate
  (~0.1% for proprio). Mandatory for window selectors (a gather
  materializes) and for every retaining policy (training on views into a
  ring writers overwrite is illegal).
- `view`: zero-copy views into slot memory; leases held through the
  update, released after the WAR stream-sync. Today's PPO path — and the
  only viable mode at image scale, where the batch duplicate is
  7–27 GiB.

Validation matrix (rejected at construction): window selectors ×
`view`; window selectors × `ConsumeOnce` (iid draws never finish a
slot); `view` × strict retaining policies (`ReuseK`/`KeepUntilStale`/
`OverwriteOrdered` — their blocking/ordered eviction rules would stall
writers for update-length leases). The one ring that works under `view`
is `OverwriteOldest`: NATURAL eviction — skip leased positions, evict the
oldest unleased position that has been TRAINED — guarded by the
never-evict-unread rule (`times_trained == 0` data is never sacrificed
for space; when only unread data remains the writer waits, and the
learner's own progress is what unblocks it, so intake stays
unconditional and the composition rule holds).

Config contrast — the two canonical modes:

```
PPO:  OldestRun        · ConsumeOnce      · Unbounded             · copy (early release) | view (image scale)
SAC:  UniformWindows(2)· OverwriteOrdered · SamplesPerInsert(spi) · copy (forced)
```

**Key consequence**: capacity, staleness, and replay ratio become three
independent knobs. Today all three are conflated into `replay_buffer_size`
(bigger buffer ⇒ more staleness, because FIFO-oldest + free-after-once). With
`KeepUntilStale` the buffer size is pure capacity, `S` is pure staleness, and
SPI is pure replay ratio.

**Leases (WAR safety under reuse)**: today "COMPLETE" doubles as the read
lock (writers only claim EMPTY; the sole free happens after the learner's
stream sync). `OverwriteOldest` breaks that — writers may claim COMPLETE — so
selection must mark its slots: `select()` does `lease_count += 1` under the
SAME SlotManager metadata lock claims take (atomic check-and-set — the
selection scan is a µs index walk, never a data lock; in-flight fills
continue). The lease set is the blocks the batch TOUCHES: for a window
draw of M anchors over n slots that is ~all of them (a slot escapes with
prob e^(−M/n)), so a big iid draw briefly leases the whole resident pool.
Lease duration is the acquisition mode's: under `view`, release happens after
`algo.update()` + the `current_stream().synchronize()` WAR drain; under
`copy`, release + `RetentionPolicy.after_train` fire at the
acquisition copy's CUDA event — writers see the slots again in µs–ms, and
the worst-case writer stall is one copy, not one update. A COUNT, not a
bit: double-buffered prefetch leases iteration N+1's slots while N's are
still held; `times_trained` increments at RELEASE, so aborted iterations
don't count. Mohak's `CircularReplayBuffer` (dex-rl-local ring) becomes
`OverwriteOldest + UniformReplay` config on this plane — one implementation
instead of two ring semantics in two repos.

**Eviction order under leases**: pressure eviction under `copy` is
strictly age-ordered over ALL residents — a claim may only overwrite the
globally-oldest block, and if that block is leased (mid-copy) the claim
WAITS for the copy event rather than burning fresher, possibly untrained
data. Deadlock-free (copies complete independently of writers) and
bounded (one copy length). Under `view` the victim rule stays
oldest-UNLEASED — waiting on an update-length lease would stall writers
for seconds, which is exactly what `copy` mode exists to avoid (and why
retaining policies reject `view`: measured there, 93% of
`OldestRun`-batch evictions invert age order).

Note age order ≠ address order: `OverwriteOldest` is exact in age yet its
ADDRESS walk can split permanently into interleaved cursors — one
irregular event at the fill→ring transition (`nBlocks % workers ≠ 0`
staggers a worker) imprints a claim-tick permutation that
evict-oldest/refill-as-newest reproduces on every lap. Correct per step,
no self-correction. `OverwriteOrdered` closes this by construction: the
cursor is the only order anything is written in, so there is no landscape
to imprint.

**RetentionPolicy composition rule (starvation/deadlock)**: fragmentation is
impossible (all lifecycle ops move whole allocation units; a claim needs ONE
unit, any unit), but retention can starve EMPTY: under strict `ReuseK` a
never-selected slot never frees, and pairing that with a freshness-gated
selector (`MinFreshRatio`) is a circular wait — writers wait for EMPTY, the
learner waits for data only writers can produce. Rule: **either the
learner's intake is unconditional, or eviction has a victim rule — never
neither.** Retaining policies therefore compose as OR-escapes
(`ReuseK(k) ∨ KeepUntilStale(S)`), claim pressure falls back to evicting
the oldest UNLEASED COMPLETE unit (OverwriteOldest generalized into the
universal escape hatch), and config validation rejects the illegal triple
at launch. The one deliberate exception: strict `SamplesPerInsert`
semantics, where writer backpressure IS the contract.

**Granularity ladder: slots → miniblocks → windows.** The learner-facing
batch contract is `batch_size` in TRANSITIONS (env·steps); slots are
buffer-internal. Slot mode waits on `batch_size/T` slots; window mode
draws `batch_size/W` anchors — the gradient batch is invariant to the
granularity knob. Window selectors sample anchors `(slot, t ≤ T−W)` over
the resident pool (uniform slot × uniform t = uniform transition, since
all slots share T) and one 2-D gather materializes `[M, W, keys]`. The
buffer never interprets `W` or `keys`: the per-algorithm composer in
Plane 2 declares them and owns the math — SAC `W=2` (next-obs = row t+1),
n-step `W=n+1` (done-masked returns), Retrace/V-trace (+ stored behavior
logprobs), FB pair draws; the horizon edge is served by stored
`last_obs`/terminal fields or the anchor constraint, and windows crossing
slot boundaries by slot chaining (below). Per-key requests keep image
budgets honest — a critic-only draw never gathers camera keys, and u8→
float conversion fuses into the gather.

Metadata stays miniblock-granular; transitions get statistics by
expectation. One counter, `transitions_drawn` (+= W per anchor hit),
derives `usage = drawn/(T·envs)`: expectation-ReuseK ("evict at
usage ≥ k"), usage-aware victim ordering ("overwrite the most-consumed"),
`usage == 0` as the untrained flag (DISTINCT from version-fresh — the two
"fresh" notions must not share a name), and exact died-unread telemetry
(evicted at usage 0 = wasted sim compute). No per-transition metadata
ever exists.

**`miniblock_size` — decouple the allocation unit from `envs_per_rollout`**:
today grid unit = claim unit = stamp unit = batch-divisibility unit =
`envs_per_rollout`, which is what makes every sim step one contiguous
`write_range`. Making the unit an explicit `GPUBufferConfig` knob
(constraint: each worker's `envs % miniblock_size == 0`; default =
`envs_per_rollout` ⇒ byte-identical today) completes the granularity
ladder — `transition (offset) < miniblock (allocation/selection) <
horizon-block (today's degenerate case)` — and unlocks **heterogeneous
writer fleets**: a 4096-env sim worker, a 512-env vision worker, a replay
feeder writing odd-sized chunks, and a 1–8-env REAL-ROBOT worker feeding
the same buffer (impossible under the uniform grid). Costs: a k-block
claim per fill (one atomic multi-unit claim), a fixed env→(block, offset)
mapping as a stated invariant (cross-horizon chaining depends on it), and
— the real tax — per-step writes scatter across k blocks unless claims are
ring-ordered. Sequencing: land it AFTER the ring allocator
(`OverwriteOrdered`'s cursor discipline, applied to the claim path
generally), which makes a k-unit claim physically contiguous again and the
tax ~zero (same trade as Reverb's `max_chunk_length`: finer eviction vs
write overhead).

### Plane 2 (dex-rl): MinibatchPlanner

Extract `_iter_minibatches`'s decisions into a planner:

```
MinibatchPlanner.plan(view_size, num_epochs, batch_size, meta) -> iter[(epoch, idx)]
    covers_all_once: bool   # declares the "_batch_idx permutation" property
```

Planners: `ShuffledEpochs` (today), `SequenceWindows` (today's seq mode; SFZ's
(mb,T) requirement), `FilterRefill` (DAPO: drop ~zero-advantage samples,
refill to constant batch — robotics application in the matrix below),
`VersionStratifiedBatchSampler` (equal staleness mix per minibatch), `PrioritizedIS`
(per-sample priorities + IS weights into the loss ctx), `CostBalanced`
(veRL karmarkar_karp — for future variable-length chunks across DDP ranks).

The batch dict gains optional broadcast columns from Plane 1: `_version`,
`_times_trained`, `_usage` (untrained = `_usage == 0`; version-fresh is
derived from `_version` — two different "fresh" notions, never one flag).
Losses that want them (decoupled/IMPACT/V-trace, RND freshness gate)
consume them from ctx; others ignore. This is exactly the
metadata RLinf's losses key on, and it makes their **α-interpolated update_start
anchor** implementable here as `ratio_anchor="interpolated"`:
`lp_prox = lp_behavior + α·(lp_live − lp_behavior)`,
`α = clamp((v_prox−v_behav)/(v_now−v_behav), 0, 1)` — a zero-extra-forward
approximation sitting between `epoch0_cache` and `update_start`.

### Plane 3 (storage): the big buffer lives on CPU — producer mirror + replay feeder

One architecture (decided 2026-07-15). The GPU IPC buffer stays a small
transit ring; the learner is completely unchanged; retention lives in a
CPU host store written at production time and read back through the
ordinary slot interface.

1. **T1 hot — GPU staging ring**: today's slots, unchanged. On-policy
   `ConsumeOnce` algorithms keep the zero-copy read path exactly as-is.
2. **T2 big buffer — CPU host store, fed by a producer mirror**:
   - Each rollout worker's transitions fan out to TWO destinations at
     production time — the device slot (today's P2P copy process) and a
     **D2H copy process** (a sibling of the existing per-worker copy
     processes) into the host store. The mirror copies from the ROLLOUT
     GPU's staged data, never the shared buffer: no new WAR edge, no
     lifecycle change, zero new syncs on any hot path. The host becomes
     the system of record (~280 MB/s aggregate ≈ 1% of PCIe), and
     copy-once happens at PRODUCTION time — the transport never retains.
   - **Replay feeder = pseudo-rollout-worker**: samples from the host
     store and fills ordinary device slots through the SAME
     claim/fill/mark_complete interface — heartbeats, ownership checks,
     stale-reclaim all apply unchanged. Fresh/replay mixing =
     worker-population arithmetic. The feeder is CPU-only for every
     decision (sampling, collation into slot layout via pinned staging;
     two-phase bucketize→hit/miss→vectorized gather, RLinf
     `TrajectoryCache` shape); its sole GPU touch is H2D DMA issuance —
     a thin own context (~300-400 MB VRAM, zero SM use) or delegation to
     an existing copy process (zero new contexts).
   - **Four contracts**: (1) the feeder stamps the ORIGINAL behavior
     version from host metadata (`mark_complete` already takes it);
     (2) per-slot ORIGIN/layout marker (live-horizon vs feeder-collation
     — a third notion, distinct from both untrained `usage == 0` and
     version-fresh): replayed slots are segment collations, not
     contiguous horizons, so horizon-shaped interpretations (GAE,
     cross-window BPTT) are invalid on them; (3) claim-gate quotas per
     worker class (FlowControl) so feeders can't starve live
     collection; (4) PER needs a learner→host priority write-back
     channel (Ape-X `mutate_priorities` shape).
   - **Sync discipline**: all GPU-facing host buffers PINNED (pageable
     async copies silently serialize — assert at alloc); pin only the
     staging rings (few GiB), the bulk store stays pageable (Isaac needs
     host RAM too); allocate/register staging at boot, never lazily;
     copies ride DMA engines in dedicated processes — sim loop, buffer
     lifecycle, and learner loop gain zero new sync points.
   - **Capacity**: one dextrah miniblock ≈ 190 MB; 400 GiB OSMO nodes ⇒
     ~2000 miniblocks ≈ 200M transitions uncompressed — FB's
     FlashSAC-scale demand with two orders of magnitude to spare.
     Compression levers if ever needed: bf16 proprio/fabric floats (2×),
     stereo-pair/temporal delta encoding, priv-critic obs written straight
     to host (train-time-only, never needs the hot tier).
3. **T3 cold — NVMe memmap** (TorchRL `LazyMemmapStorage` shape, zstd)
   under the host store: demo banks, cross-run replay, offline mixing.
   Not phase 1; the seam (a Storage interface under the feeder's sampler)
   costs nothing now.

**Cross-horizon trajectories (slot chaining)**: consecutive horizons of one
env land in different slots; a per-slot `claim_seq` (free under
`OverwriteOrdered` — cursor order IS claim order) makes claim order = time
order, so env `e` chains across its worker's slots. The feeder (or a `SequenceWindows` planner) can then draw
windows crossing horizon boundaries with burn-in prefixes (R2D2) — the
long-context/transformer unlock referenced in the matrix below, with no
storage change.

## 2. Algorithm unlock matrix

| Feature bundle | Unlocks |
|---|---|
| `KeepUntilStale` + `VersionWindow` (+ per-sample `_version`) | APPO / IMPACT / decoupled-PPO at replay-ratio > 1 — supports asynchronous PPO losses with declarative ring-buffer configuration |
| host store + replay feeder + `SamplesPerInsert` | FB at real capacity (kills the `capacity=1` hack), SAC/TD3/FlashSAC, low-UTD large-batch regime SFZ locked in |
| `UniformWindows(W)` + `OverwriteOrdered` + two-sided SPI + `copy` | per-draw SAC/TD3/n-step straight from the GPU buffer (no host store needed at proprio scale); `batch_size` declared in transitions | 
| `Prioritized` + learner priority writeback | Ape-X PER; R2D2 sequence priorities |
| `usage == 0` untrained flag + `MixedFreshReplay` | RND on fresh-only segments (SFZ TODO), curiosity variants, LASER-style replay-augmented PPO |
| slot chaining + `SequenceWindows` burn-in | long-context/transformer BPTT, R2D2 |
| `FilterRefill` planner | DAPO-style zero-advantage dropping. Robotics application: early dextrah training is dominated by zero-success envs whose advantages ≈ 0 under sparse staged rewards — filtering concentrates every minibatch on informative transitions at constant batch size |
| `terminated` channel + boundary `final_obs` (unify with Mohak's `terminal_obs__*`) | correct timeout bootstrapping for every off-policy algo + V-trace B1 recompute |
| T3 cold tier | demo-mixing DAgger, offline pretraining, cross-run experience transfer |
| `miniblock_size` < envs_per_rollout (+ ring allocator) | heterogeneous writer fleets — mixed-size sim workers, feeder chunking, 1–8-env real-robot ingestion into the same buffer |

// dex_scale_data_viz engine — the data-plane visualizer for dex_scale: a discrete-tick model of the shipped slot
// table (dex_rl/buffers/slot_table.py) and its plugins, with the exact knob
// names of the configs. Dual-use: loaded by index.html for the animation and
// by test.cjs (node).
//
// Unit of the model = one BLOCK of `block` slots (the host's miniblock: the
// smaller of one worker's fill and the learner's read). Every table column is
// kept per block, as SlotTable.block_view() reduces it: status, claim_seq (the
// age key), version, times_trained, transitions_drawn, priority, lease. Counts
// derive from status; nothing is counted separately.
//
// Host knobs (NodeConfig.replay_buffer + learner_batch_slots):
//   envs_per_rollout, rollout_gpus (writers), learner_gpus (shards, lockstep)
//   capacity_slots       multiple of envs_per_rollout; one round =
//                        envs_per_rollout × rollout_gpus slots
//   learner_batch_slots  slot-granular algorithms only (per rank per iteration)
//   learner_read         zero_copy (lease spans the update) | copy_out (lease
//                        spans the copy; retention fires at the copy event)
//   stale_timeout_s      writer-death reclaim (ticks here)
//   claim_locality       require (a colocated writer waits for its shard) | prefer (falls through)
// Replay rules (algo_cfg.replay): sampling, retention, flow_control,
//   min_complete_slots (window-granular algorithms only), plus the consumer
//   granularity the algorithm declares (slot | window) — it decides which of
//   learner_batch_slots / min_complete_slots applies, as check_composition does.
// Shared knobs: buffer.window_mode, rollout_horizon, algo_cfg.n_step,
//   algo_cfg.batch_size (loss anchors), and optional algo_cfg.recurrent.
// Timing is illustrative: fill_ticks, update_ticks, copy_ticks.
(function (root) {
const EMPTY = 0, FILLING = 1, COMPLETE = 2;
const ZERO_COPY = "zero_copy", COPY_OUT = "copy_out";
const READ_MODES = [ZERO_COPY, COPY_OUT];
const CLAIM_LOCALITIES = ["prefer", "require"];
const WINDOW_MODES = ["default", "logical", "trailing"];

function windowSpec(cfg) {
  const recurrent = cfg.recurrent && cfg.recurrent.seq_length > 0;
  const n = cfg.n_step ?? 1;
  return recurrent
    ? { span: cfg.recurrent.burn_in + cfg.recurrent.seq_length + n,
        stride: cfg.recurrent.stride ?? cfg.recurrent.seq_length,
        burn: cfg.recurrent.burn_in, loss: cfg.recurrent.seq_length }
    : { span: n + 1, stride: 1, burn: 0, loss: 1 };
}

// References only. A published block is addressed by incarnation, environment
// group and step; its current claim sequence must still match the reference.
class LogicalRings {
  constructor(horizon) { this.horizon = horizon; this.rings = new Map(); }
  remove(block) {
    const ring = this.rings.get(block.stream);
    if (ring && ring.get(block.streamStep)?.block === block) ring.delete(block.streamStep);
    if (ring && !ring.size) this.rings.delete(block.stream);
  }
  publish(block) {
    if (!this.rings.has(block.stream)) this.rings.set(block.stream, new Map());
    this.rings.get(block.stream).set(block.streamStep, { block, claim: block.claim_seq });
  }
  range(block, start, span) {
    const ring = this.rings.get(block.stream), segments = [];
    for (let offset = 0; offset < span;) {
      const absolute = start + offset, step = block.streamStep + Math.floor(absolute / this.horizon);
      const ref = ring?.get(step), row = absolute % this.horizon;
      if (!ref || ref.block.claim_seq !== ref.claim || ref.block.status !== COMPLETE || ref.block.lease) return null;
      const length = Math.min(span - offset, this.horizon - row);
      segments.push({ block: ref.block, row, length, claim: ref.claim });
      offset += length;
    }
    return segments;
  }
}

// Deterministic PRNG (mulberry32) — keeps backward-tick replay exact.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function weightedSample(items, weights, n, rand, replace) {
  const pool = items.slice(), w = weights.slice(), out = [];
  while (out.length < n && pool.length) {
    const total = w.reduce((x, y) => x + y, 0);
    let r = rand() * total, i = 0;
    while (i < pool.length - 1 && (r -= w[i]) > 0) i++;
    out.push(pool[i]);
    if (!replace) { pool.splice(i, 1); w.splice(i, 1); }
  }
  return out.length === n ? out : null;
}
const byClaimSeq = (a, b) => a.claim_seq - b.claim_seq;

// ── Strategies (algo_cfg.replay.sampling) — Requirements declared like dex_rl ──
// select(view, count, rand, params) over the complete blocks of a shard; returns
// blocks (whole-slot strategies) or anchors with replacement (window strategies),
// or null when the pool cannot serve the draw.
const STRATEGIES = {
  OldestFirst: {
    requirements: { granularity: "slot", needs_retained_pool: false, gates_learner: false, rotates_pool: false, expires_units: false }, params: {},
    select: (view, count) => view.length >= count ? view.slice().sort(byClaimSeq).slice(0, count) : null,
  },
  LeastTrainedFirst: {
    requirements: { granularity: "slot", needs_retained_pool: true, gates_learner: false, rotates_pool: true, expires_units: false }, params: {},
    select: (view, count) => view.length >= count
      ? view.slice().sort((a, b) => a.times_trained - b.times_trained || byClaimSeq(a, b)).slice(0, count) : null,
  },
  UniformReplay: {
    requirements: { granularity: "slot", needs_retained_pool: true, gates_learner: false, rotates_pool: true, expires_units: false }, params: {},
    select: (view, count, rand) => weightedSample(view, view.map(() => 1), count, rand, false),
  },
  Prioritized: {
    requirements: { granularity: "slot", needs_retained_pool: true, gates_learner: false, rotates_pool: true, expires_units: false }, params: { alpha: 1.0 },
    select: (view, count, rand, p) =>
      weightedSample(view, view.map(b => Math.pow(b.priority, p.alpha) + 1e-9), count, rand, false),
  },
  VersionWindow: {
    requirements: { granularity: "slot", needs_retained_pool: false, gates_learner: true, rotates_pool: true, expires_units: true }, params: { max_version_gap: 8 },
    select: (view, count, rand, p) => {
      if (!view.length) return null;
      const floor = Math.max(...view.map(b => b.version)) - p.max_version_gap;
      const ok = view.filter(b => b.version >= floor).sort((a, b) => b.version - a.version || byClaimSeq(a, b));
      return ok.length >= count ? ok.slice(0, count) : null;
    },
    // Units this strategy could still draw: complete and inside the version window.
    selectable: (view, p) => {
      if (!view.length) return new Set();
      const floor = Math.max(...view.map(b => b.version)) - p.max_version_gap;
      return new Set(view.filter(b => b.version >= floor));
    },
  },
  MixedFreshReplay: {
    requirements: { granularity: "slot", needs_retained_pool: true, gates_learner: true, rotates_pool: true, expires_units: false }, params: { fresh_fraction: 0.5 },
    select: (view, count, rand, p) => {
      const fresh = view.filter(b => b.times_trained === 0).sort(byClaimSeq);
      const replay = view.filter(b => b.times_trained > 0);
      const quota = count * p.fresh_fraction, lower = Math.floor(quota);
      // Python round() breaks exact half ties toward the even integer.
      const freshQuota = quota - lower === 0.5 ? lower + lower % 2 : Math.round(quota);
      const nReplay = Math.min(count - freshQuota, replay.length);
      const nFresh = count - nReplay;
      if (fresh.length < nFresh) return null;
      const rest = nReplay ? weightedSample(replay, replay.map(() => 1), nReplay, rand, false) : [];
      return rest ? fresh.slice(0, nFresh).concat(rest) : null;
    },
  },
  UniformWindows: {
    requirements: { granularity: "window", needs_retained_pool: true, gates_learner: false, rotates_pool: true, expires_units: false }, params: {},
    select: (view, count, rand) => view.length ? weightedSample(view, view.map(() => 1), count, rand, true) : null,
  },
  PrioritizedWindows: {
    requirements: { granularity: "window", needs_retained_pool: true, gates_learner: false, rotates_pool: true, expires_units: false }, params: { alpha: 1.0 },
    select: (view, count, rand, p) => view.length
      ? weightedSample(view, view.map(b => Math.pow(b.priority, p.alpha) + 1e-9), count, rand, true) : null,
  },
};

// ── Retention (algo_cfg.replay.retention) — declarations as dex_rl.buffers.retention ──
const RETENTIONS = {
  FreeAfterUse: {
    retains: false, has_victim_rule: false, legal_reads: READ_MODES, params: {},
    frees_at_consume: true, frees_on_draw: false,
    frees: blocks => blocks,
  },
  KeepKUses: {
    retains: true, has_victim_rule: true, legal_reads: READ_MODES, params: { k: 2 },
    frees_at_consume: true, frees_on_draw: false,
    frees: (blocks, table) => blocks.filter(b => b.times_trained >= table.rules.retention_params.k),
    // Escape hatch under claim pressure: the natural rule (unleased AND read) —
    // except when writer backpressure is the contract, where the claim waits.
    victim: (table, learner_read, count) => table.rules.flow.writer_backpressure_is_contract ? null : table.oldestRecyclableRun(count),
  },
  KeepUntilStale: {
    retains: true, has_victim_rule: true, legal_reads: [COPY_OUT], params: { max_version_gap: 8 },
    frees_at_consume: true, frees_on_draw: false,
    frees: (blocks, table) => {
      const complete = table.blocks.filter(b => b.status === COMPLETE);
      if (!complete.length) return [];
      const floor = Math.max(...complete.map(b => b.version)) - table.rules.retention_params.max_version_gap;
      return complete.filter(b => b.lease === 0 && b.version < floor);
    },
    victim: (table, learner_read, count) => table.oldestRecyclableRun(count),
  },
  RecycleOldest: {
    retains: true, has_victim_rule: true, legal_reads: READ_MODES, params: {},
    frees_at_consume: false, frees_on_draw: false,
    frees_without_read: learner_read => learner_read === COPY_OUT,     // the cursor may recycle unread blocks
    frees: () => [],
    // copy_out: ring by cursor (age ≡ address); zero_copy: natural eviction.
    victim: (table, learner_read, count) =>
      learner_read === COPY_OUT ? table.cursorRunIfRecyclable(count) : table.oldestRecyclableRun(count),
  },
};

// ── Flow control (algo_cfg.replay.flow_control) — dex_rl.buffers.flow ──
const FLOWS = {
  NoFlowControl: {
    gates_learner: false, writer_backpressure_is_contract: false, bounds_replay_ratio: false, params: {},
    writerMayClaim: () => true, learnerMayDraw: () => true,
  },
  ReplayRatio: {
    gates_learner: true, writer_backpressure_is_contract: true, bounds_replay_ratio: true, params: { target: 1.0, tolerance_rounds: 1 },
    slack: table => table.rules.flow_params.tolerance_rounds * table.round_slots * table.horizon,
    // Seed phase: nothing has been trained yet, so a ratio gate would refuse
    // the very first claim for target > tolerance_rounds; the writer may fill
    // ceil(target) rounds unconditionally. Then the gate is on CURRENT debt
    // (inserted·target − trained ≤ slack), not post-claim debt: the post-claim
    // form and the learner's gate stop overlapping for tolerance < target/2 and
    // wedge both sides. Exact because the host reserves inserted at claim under
    // its lock, so racing writers cannot overshoot.
    writerMayClaim(table) {
      const c = table.counters, p = table.rules.flow_params;
      if (c.inserted < Math.ceil(p.target) * table.round_slots * table.horizon) return true;
      return c.inserted * p.target - c.trained <= this.slack(table);
    },
    // The two gates overlap only while one draw fits inside two slacks; a
    // larger draw would not wait, it would wedge — so it fails at the first draw.
    learnerMayDraw(table, drawTransitions) {
      const c = table.counters, p = table.rules.flow_params, bound = 2 * this.slack(table);
      if (drawTransitions > bound)
        throw new Error(`ReplayRatio(target=${p.target}, tolerance_rounds=${p.tolerance_rounds}) cannot admit a draw of ` +
                        `${drawTransitions} transitions: the gates overlap only for draws of at most 2·tolerance_rounds·round = ${bound}; ` +
                        `raise tolerance_rounds or lower the draw`);
      return c.trained + drawTransitions <= c.inserted * p.target + this.slack(table);
    },
  },
  MinFreshFraction: {
    gates_learner: true, writer_backpressure_is_contract: false, bounds_replay_ratio: false, params: { fraction: 0.25 },
    writerMayClaim: () => true,
    learnerMayDraw(table, _n, within) {
      const complete = within.filter(b => b.status === COMPLETE);
      if (!complete.length) return false;
      const newest = Math.max(...complete.map(b => b.version));
      return complete.filter(b => b.version >= newest - 1).length / complete.length >= table.rules.flow_params.fraction;
    },
  },
};

// ── Composition (dex_rl/buffers/compose.py + the granularity rule) ──
// Computed from the declarations above; null when legal, else the reason.
// Staleness tolerance derives from PPO's actual policy_surrogate setting.
function checkComposition(cfg) {
  const s = STRATEGIES[cfg.sampling], r = RETENTIONS[cfg.retention], f = FLOWS[cfg.flow_control];
  if (!s || !r || !f) return `unknown plugin (${cfg.sampling} / ${cfg.retention} / ${cfg.flow_control})`;
  const validators = {
    alpha: value => value > 0, target: value => value > 0,
    k: value => Number.isInteger(value) && value >= 1,
    tolerance_rounds: value => Number.isInteger(value) && value >= 1,
    max_version_gap: value => Number.isInteger(value) && value >= 0,
    fresh_fraction: value => value >= 0 && value <= 1,
    fraction: value => value > 0 && value <= 1,
  };
  for (const [key, plugin] of [["sampling", s], ["retention", r], ["flow_control", f]]) {
    const supplied = cfg[`${key}_params`] || {};
    for (const name of Object.keys(supplied))
      if (!(name in plugin.params)) return `${cfg[key]} has no parameter ${name}`;
    for (const [name, value] of Object.entries({ ...plugin.params, ...supplied }))
      if (typeof value !== "number" || !validators[name](value)) return `${cfg[key]}.${name}=${value} is invalid`;
  }
  const mode = cfg.window_mode ?? "default", spec = windowSpec(cfg);
  if (!WINDOW_MODES.includes(mode)) return `buffer.window_mode=${mode}; expected default | logical | trailing`;
  if (mode !== "default" && cfg.granularity !== "window") return `buffer.window_mode=${mode} requires an off-policy window consumer`;
  if (mode === "logical" && (cfg.learner_gpus ?? 1) !== 1) return "logical mode currently requires one learner shard per node";
  if (mode === "trailing" && cfg.recurrent?.seq_length) return "trailing mode currently supports feed-forward SAC/TD3 only";
  if (cfg.recurrent && !["stored", "zero"].includes(cfg.recurrent.state_init))
    return "algo_cfg.recurrent.state_init is required: stored | zero";
  const surrogate = cfg.policy_surrogate ?? "ppo";
  if (cfg.granularity === "slot" && !["ppo", "ppo_with_target", "decoupled"].includes(surrogate))
    return `algo_cfg.policy_surrogate=${surrogate}; expected ppo | ppo_with_target | decoupled`;
  if (cfg.granularity === "window" && mode === "default" && spec.span > (cfg.rollout_horizon ?? 24))
    return `required window ${spec.span} > rollout_horizon ${cfg.rollout_horizon ?? 24}`;
  if (!READ_MODES.includes(cfg.learner_read)) return `learner_read=${cfg.learner_read}; must be zero_copy | copy_out`;
  if (!CLAIM_LOCALITIES.includes(cfg.claim_locality ?? "require"))
    return `claim_locality=${cfg.claim_locality}; must be prefer | require`;
  if (!r.legal_reads.includes(cfg.learner_read))
    return `${cfg.retention} declares legal_reads=[${r.legal_reads}], but the buffer reads ${cfg.learner_read}`;
  if (s.requirements.granularity !== cfg.granularity)
    return `${cfg.sampling} draws at ${s.requirements.granularity} granularity but the algorithm consumes ${cfg.granularity}`;
  if (cfg.granularity === "window" && !r.retains)
    return "window consumer requires retaining replay";
  if (s.requirements.needs_retained_pool && !r.retains)
    return `${cfg.sampling} re-draws units but ${cfg.retention} frees at first use`;
  const freesWithoutRead = r.frees_without_read ? r.frees_without_read(cfg.learner_read) : false;
  if ((s.requirements.gates_learner || f.gates_learner)
      && !(f.writer_backpressure_is_contract || freesWithoutRead || (r.has_victim_rule && s.requirements.expires_units)))
    return `${s.requirements.gates_learner ? cfg.sampling : cfg.flow_control} can hold the learner back while nothing frees ` +
           `space without a learner read: the pool wedges at 100% blocked. Make it legal with flow_control: ReplayRatio, ` +
           `retention: RecycleOldest under learner_read: copy_out, or a strategy that expires units (VersionWindow) with a ` +
           `retention that has a victim rule`;
  if (r.retains && !s.requirements.rotates_pool)
    return `${cfg.sampling} re-selects the same oldest unit while it stays complete (rotates_pool=false), and ` +
           `${cfg.retention} never frees it (retains=true): the learner re-reads one round forever. Use LeastTrainedFirst ` +
           `(the whole-horizon strategy under retention) or another rotating strategy, or FreeAfterUse`;
  if (cfg.granularity === "slot" && r.retains && !f.bounds_replay_ratio && surrogate === "ppo")
    return "retained whole-horizon replay requires ReplayRatio or PPO policy_surrogate=ppo_with_target | decoupled";
  if (cfg.granularity === "window" && r.retains && r.frees_at_consume && !r.frees_on_draw)            // (h)
    return `${cfg.retention} decides residency at consume (frees_at_consume) and not on the draw path ` +
           `(frees_on_draw=false); a per-draw learner never consumes, so it would never free a slot and silently ` +
           `behave as RecycleOldest. Use RecycleOldest for the ring (or FreeAfterUse for lockstep)`;
  const target = (cfg.flow_control_params && cfg.flow_control_params.target) ?? f.params.target;
  if (cfg.granularity === "slot" && cfg.flow_control === "ReplayRatio" && !r.retains && target > 1)          // (g)
    return `ReplayRatio target=${target} over ${cfg.retention} for a whole-horizon consumer can never be met: each round is ` +
           `read once and freed, so trained never exceeds inserted and the writer waits forever. Use target 1.0 or a ` +
           `retaining retention (KeepKUses, KeepUntilStale, RecycleOldest)`;
  if (cfg.granularity === "slot") {
    if (cfg.learner_batch_slots == null) return "learner_batch_slots is required for a whole-horizon algorithm";
    if (!Number.isInteger(cfg.learner_batch_slots) || cfg.learner_batch_slots < 1)
      return "learner_batch_slots must be a positive integer";
    if (cfg.min_complete_slots != null) return "min_complete_slots does not apply to a whole-horizon algorithm";
  } else {
    if (cfg.learner_batch_slots != null)
      return `learner_batch_slots does not apply: ${cfg.sampling} draws algo_cfg.batch_size transitions per gradient step`;
    if (cfg.min_complete_slots == null) return "min_complete_slots is required for a per-draw algorithm";
    if (!Number.isInteger(cfg.min_complete_slots) || cfg.min_complete_slots < 1)
      return "min_complete_slots must be a positive integer";
    if (cfg.batch_size != null && (!Number.isInteger(cfg.batch_size) || cfg.batch_size < 1))
      return "batch_size must be a positive integer";
    const horizon = cfg.rollout_horizon ?? 24, shards = cfg.learner_gpus ?? 1;
    const round = cfg.envs_per_rollout * (cfg.worker_blocks ?? Array(cfg.rollout_gpus).fill(1)).reduce((a, b) => a + b, 0);
    const shardSlots = cfg.capacity_slots / shards;
    if (cfg.min_complete_slots > shardSlots)
      return "min_complete_slots cannot exceed one learner shard's capacity";
    if (mode !== "trailing" && cfg.min_complete_slots * horizon < spec.span)
      return "min_complete_slots × rollout_horizon cannot hold the required window span";
    if (mode === "trailing") {
      const localRound = Math.min(round, shardSlots);
      const required = Math.ceil(cfg.n_step / horizon) + 1 + Math.ceil(cfg.min_complete_slots / localRound);
      if (Math.floor(shardSlots / localRound) < required)
        return "each shard's capacity must hold intake, pending tails and one collecting round";
    }
    if (mode === "logical" && cfg.capacity_slots < (Math.floor((spec.span + horizon - 2) / horizon) + 1) * round)
      return "logical capacity cannot hold one complete training window per environment";
    if (cfg.flow_control === "ReplayRatio") {
      let required = (shards - 1) * cfg.capacity_slots / shards + cfg.min_complete_slots;
      if (mode === "trailing") required += Math.ceil((cfg.n_step ?? 1) / horizon) * round;
      if (mode === "logical") required = Math.max(required, Math.ceil(spec.span / horizon) * round);
      const seed = Math.ceil(target) * round;
      if (required > seed) return `ReplayRatio seed cannot reach intake: needs ${required} slots, guarantees ${seed}; reduce intake/context or use NoFlowControl`;
    }
  }
  return null;
}

// ── Slot-table decisions at the schematic's allocation-block granularity ──
class SlotTable {
  constructor(nBlocks, block, horizon, round_slots, learner_read, rules, shards) {
    this.block = block; this.horizon = horizon; this.round_slots = round_slots;
    this.learner_read = learner_read; this.rules = rules;
    this.counters = { next_claim_seq: 0, inserted: 0, trained: 0, discarded_unread: 0, cursor: 0 };
    const perShard = nBlocks / shards;
    this.blocks = Array.from({ length: nBlocks }, (_, i) => ({
      id: i, shard: Math.floor(i / perShard),
      status: EMPTY, claim_seq: -1, version: 0, times_trained: 0, transitions_drawn: 0, priority: 1.0, lease: 0,
      worker: -1, fill: 0, last_updated: 0, heat: null,          // host-only columns
    }));
  }
  count(status, within) { return (within || this.blocks).filter(b => b.status === status).length; }
  view(within) { return (within || this.blocks).filter(b => b.status === COMPLETE); }
  transition(blocks, to) {
    const allowed = { [EMPTY]: [FILLING], [FILLING]: [COMPLETE, EMPTY], [COMPLETE]: [EMPTY, FILLING] };
    for (const b of blocks)
      if (!allowed[b.status].includes(to)) throw new Error(`illegal transition ${b.status} -> ${to} on block ${b.id}`);
    for (const b of blocks) b.status = to;
  }
  // -- write side
  // A block may be recycled when complete, unleased, and either read or DEAD —
  // no longer selectable by the bound strategy (a gate must never wait on a
  // read it is itself preventing). Without a bound strategy: read only.
  bindStrategy(strategy, params) { this.strategy = strategy; this.strategy_params = params; }
  deadBlocks() {
    if (!this.strategy || !this.strategy.selectable) return new Set();
    const view = this.view();
    const alive = this.strategy.selectable(view, this.strategy_params);
    return new Set(view.filter(b => !alive.has(b)));
  }
  runs(count) {
    return Array.from({ length: this.blocks.length / count }, (_, i) => this.blocks.slice(i * count, (i + 1) * count));
  }
  oldestRecyclableRun(count) {
    const dead = this.deadBlocks();
    const c = this.runs(count).filter(run => run.every(b => b.status === COMPLETE && !b.lease)
      && (run.some(b => b.times_trained > 0) || run.every(b => dead.has(b))));
    c.sort((a, b) => a[0].claim_seq - b[0].claim_seq);
    return c.length ? c[0] : null;
  }
  // The copy_out ring: the cursor block whenever it is COMPLETE and unleased,
  // read or not. A leased source becomes reusable when its copy finishes;
  // unread data it reaches is counted in discarded_unread.
  cursorRunIfRecyclable(count) {
    const runs = this.runs(count), index = this.counters.cursor % runs.length, run = runs[index];
    if (!run.every(b => b.status === COMPLETE && !b.lease)) return null;
    this.counters.cursor = (index + 1) % runs.length;
    return run;
  }
  // One claimable block: the first EMPTY in `order` (the host's locality
  // preference), else the retention's victim; null = the host waits. The ring
  // allocator (RecycleOldest × copy_out) claims at the cursor even over EMPTY.
  claimableRun(count, order) {
    const r = this.rules.retention;
    if (r === RETENTIONS.RecycleOldest && this.learner_read === COPY_OUT) {
      const runs = this.runs(count), index = this.counters.cursor % runs.length, run = runs[index];
      if (run.every(b => b.status === EMPTY)) { this.counters.cursor = (index + 1) % runs.length; return run; }
    } else {
      for (const run of order) if (run.every(b => b.status === EMPTY)) return run;
    }
    if (!r.has_victim_rule) return null;
    return r.victim(this, this.learner_read, count);
  }
  claim(blocks, version, worker, tick) {
    for (const b of blocks) if (b.lease) throw new Error(`claim over leased block ${b.id}`);
    this.counters.discarded_unread += blocks.filter(b => b.status === COMPLETE && b.times_trained === 0).length;
    this.transition(blocks, FILLING);
    const seq = this.counters.next_claim_seq++;
    for (const b of blocks) {
      b.claim_seq = seq; b.version = version; b.times_trained = 0; b.transitions_drawn = 0;
      b.priority = 1.0; b.heat = null; b.worker = worker; b.fill = 0; b.last_updated = tick;
    }
    this.counters.inserted += blocks.length * this.block * this.horizon;
    return seq;
  }
  complete(blocks, version) { this.transition(blocks, COMPLETE); for (const b of blocks) b.version = version; }
  abandon(blocks) { this.transition(blocks, EMPTY); for (const b of blocks) b.worker = -1; }
  // -- read side
  acquire(blocks) { for (const b of blocks) b.lease++; }
  release(blocks) { for (const b of blocks) { b.lease--; if (b.lease < 0) throw new Error(`lease below zero on ${b.id}`); } }
  accountDraw(blocks, transitionsEach) {
    for (const b of blocks) { b.times_trained++; b.transitions_drawn += transitionsEach; }
    this.counters.trained += blocks.length * transitionsEach;
  }
  consume(blocks) {
    this.accountDraw(blocks, this.block * this.horizon);
    this.release(blocks);
    const freed = this.rules.retention.frees(blocks, this);
    for (const b of freed) if (b.lease) throw new Error(`frees named leased block ${b.id}`);
    this.counters.discarded_unread += freed.filter(b => b.times_trained === 0).length;
    this.transition(freed, EMPTY);
    for (const b of freed) b.worker = -1;
    return freed;
  }
  writerMayClaim(n) { return this.rules.flow.writerMayClaim(this, n); }
  learnerMayDraw(n, within) { return this.rules.flow.learnerMayDraw(this, n, within); }
}

const PARAM_DEFAULTS = {
  learner_read: ZERO_COPY, claim_locality: "require", stale_timeout_s: 60, seed: 0, copy_ticks: 0,
  rollout_horizon: 24, n_step: 1, window_mode: "default", recurrent: null, learner_gpus: 1, policy_surrogate: "ppo",
};

function makeSim(cfg) {
  cfg = { ...PARAM_DEFAULTS, ...cfg };
  const spec = windowSpec(cfg);
  cfg.window = spec.span;
  const horizon = cfg.rollout_horizon;
  for (const name of ["rollout_horizon", "n_step", "learner_gpus", "rollout_gpus", "envs_per_rollout", "capacity_slots", "fill_ticks", "update_ticks"])
    if (!Number.isInteger(cfg[name]) || cfg[name] < 1) throw new Error(`${name} must be a positive integer`);
  if (cfg.recurrent && (!Number.isInteger(spec.burn) || spec.burn < 0 || !Number.isInteger(spec.loss) || spec.loss < 1
                       || !Number.isInteger(spec.stride) || spec.stride < 1 || spec.loss % spec.stride || horizon % spec.stride))
    throw new Error("recurrent stride must divide seq_length and rollout_horizon; burn_in must be nonnegative");
  const div = (a, b, what) => { if (a % b) throw new Error(`${what}: ${a} is not a multiple of ${b}`); return a / b; };
  const reason = checkComposition(cfg);
  if (reason) throw new Error(`composition: ${reason}`);
  const strategy = STRATEGIES[cfg.sampling], retention = RETENTIONS[cfg.retention], flow = FLOWS[cfg.flow_control];
  const widths = cfg.worker_blocks ?? Array(cfg.rollout_gpus).fill(1);
  if (widths.length !== cfg.rollout_gpus || widths.some(n => ![1, 2, 4].includes(n)))
    throw new Error("worker block counts must list 1, 2 or 4 for each worker");
  const validateWidth = width => {
    if (![1, 2, 4].includes(width)) throw new Error("worker block count must be 1, 2 or 4");
    div(cfg.capacity_slots, cfg.envs_per_rollout * width, "capacity_slots/writer claim width must tile");
  };
  div(cfg.capacity_slots, cfg.envs_per_rollout, "capacity_slots/envs_per_rollout");
  widths.forEach(validateWidth);
  const round_slots = cfg.envs_per_rollout * widths.reduce((a, b) => a + b, 0);
  const perDraw = cfg.granularity === "window";
  // The host's miniblock: the smaller of a worker's fill and the learner's read.
  const block = perDraw ? cfg.envs_per_rollout : Math.min(cfg.envs_per_rollout, cfg.learner_batch_slots);
  const nBlocks = div(cfg.capacity_slots, block, "capacity_slots/block");
  const claimBlocks = div(cfg.envs_per_rollout, block, "envs_per_rollout/block");
  // learner_batch_slots is PER RANK; the lockstep read across ranks is that many blocks each.
  const readBlocks = perDraw ? 0 : div(cfg.learner_batch_slots, block, "learner_batch_slots/block") * cfg.learner_gpus;
  div(nBlocks, cfg.learner_gpus, "blocks/learner_gpus");
  const anchorsPerDraw = perDraw ? (cfg.batch_size ?? cfg.envs_per_rollout * horizon / cfg.window) * cfg.learner_gpus : null;
  const rules = {
    strategy, retention, flow,
    strategy_params: { ...strategy.params, ...(cfg.sampling_params || {}) },
    retention_params: { ...retention.params, ...(cfg.retention_params || {}) },
    flow_params: { ...flow.params, ...(cfg.flow_control_params || {}) },
  };
  const table = new SlotTable(nBlocks, block, horizon, round_slots, cfg.learner_read, rules, cfg.learner_gpus);
  table.bindStrategy(strategy, rules.strategy_params);
  const copyTicks = perDraw || cfg.learner_read === COPY_OUT ? cfg.copy_ticks : 0;
  const logical = cfg.window_mode === "logical" ? new LogicalRings(horizon) : null;
  const trailing = cfg.window_mode === "trailing" ? cfg.n_step : 0;
  const worker = (id, width, incarnation = 1) => ({ id, width, incarnation, alive: true,
    step: 0, claim: null, tails: [], blockedTicks: 0, fills: 0, version: 1 });

  const sim = {
    cfg, table, blocks: table.blocks, nBlocks, block, claimBlocks, readBlocks, copyTicks, anchorsPerDraw, perDraw,
    tick: 0, version: 1, rand: rng(cfg.seed), lastAnchors: [], selectEvent: null, lossRows: 0,
    acquisitions: [],                    // one record per whole-horizon read: what was acquired, as the table saw it
    workers: widths.map((width, id) => worker(id, width)), logical, spec, events: [],
    learner: { batch: null, copyLeft: 0, training: false, progress: 0, idleTicks: 0, updates: 0, lastGap: 0 },
    metrics: { gap: [], backlog: [], workerBlocked: [], learnerIdle: [] },
  };
  sim.joinWorker = (width = 1, id = sim.workers.length) => {
    validateWidth(width);
    const previous = sim.workers[id];
    if (previous?.alive) throw new Error(`worker ${id} is already running`);
    sim.workers[id] = worker(id, width, (previous?.incarnation ?? 0) + 1);
    sim.events.push({ tick: sim.tick, action: "join", id, width });
    return id;
  };
  sim.dropWorker = id => {
    if (!sim.workers[id]?.alive) throw new Error(`worker ${id} is not running`);
    sim.workers[id].alive = false;
    sim.events.push({ tick: sim.tick, action: "drop", id });
  };
  const shardOf = sh => table.blocks.filter(b => b.shard === sh);
  // Aligned writer ranges: local, then crossing the local shard, then foreign.
  // claim_locality=require holds a claim that fits its shard to the local tier.
  const localityOrder = (w, count) => {
    const pref = w.id % cfg.learner_gpus;
    const tier = run => run.every(b => b.shard === pref) ? 0 : run.some(b => b.shard === pref) ? 1 : 2;
    const runs = table.runs(count).sort((a, b) => tier(a) - tier(b) || a[0].id - b[0].id);
    const fits = count <= nBlocks / cfg.learner_gpus;
    return cfg.claim_locality === "require" && fits ? runs.filter(run => tier(run) === 0) : runs;
  };
  const tryClaim = w => {
    const count = claimBlocks * w.width;
    if (!table.writerMayClaim(count * block * horizon)) return null;
    if (logical) {
      const runs = table.runs(count), empty = runs.find(run => run.every(b => b.status === EMPTY));
      if (empty) return empty;
      const age = run => Math.min(...run.filter(b => b.status !== EMPTY).map(b => b.claim_seq));
      const eligible = run => run.every(b => (b.status === EMPTY || b.status === COMPLETE) && !b.lease);
      runs.sort((a, b) => age(a) - age(b));
      if (cfg.learner_read === COPY_OUT) return eligible(runs[0]) ? runs[0] : null;
      const dead = table.deadBlocks();
      return runs.find(run => eligible(run) && run.some(b => b.times_trained || dead.has(b))) ?? null;
    }
    return table.claimableRun(count, localityOrder(w, count));
  };
  // Whole-horizon selection follows the sampler, including scattered blocks.
  const selectBatch = () => {
    const per = readBlocks / cfg.learner_gpus, out = [];
    for (let sh = 0; sh < cfg.learner_gpus; sh++) {
      const within = shardOf(sh);
      if (!table.learnerMayDraw(per * block * horizon, within)) return null;
      const picked = strategy.select(table.view(within).filter(b => !b.lease), per, sim.rand, rules.strategy_params);
      if (!picked) return null;
      out.push(...picked);
    }
    sim.acquisitions.push({ claim_seqs: out.map(b => b.claim_seq), versions: out.map(b => b.version),
                            reads: out.map(b => b.times_trained),
                            pool_min_reads: Math.min(...table.view().map(b => b.times_trained)) });
    table.acquire(out);
    return { blocks: out, leases: out, windows: [] };
  };
  const availableWindows = b => {
    const windows = [];
    const last = cfg.window_mode === "default" ? horizon - spec.span : horizon - 1;
    if (b.status !== COMPLETE || b.lease) return windows;
    for (let t = 0; t <= last; t += spec.stride) {
      const segments = logical ? logical.range(b, t, spec.span)
        : [{ block: b, row: t, length: spec.span, claim: b.claim_seq }];
      if (segments) windows.push({ block: b, t, segments });
    }
    return windows;
  };
  sim.eligibleWindows = () => table.blocks.flatMap(availableWindows);
  // Per-draw read: anchors over the shard's view once min_complete_slots are COMPLETE.
  const drawWindows = () => {
    const per = anchorsPerDraw / cfg.learner_gpus, out = [], selected = new Map();
    for (let sh = 0; sh < cfg.learner_gpus; sh++) {
      const within = shardOf(sh);
      if (table.count(COMPLETE, within) * block < cfg.min_complete_slots) return null;   // ready_to_draw()
      if (!table.learnerMayDraw(per * cfg.window, within)) return null;
      const candidates = new Map(within.map(b => [b, availableWindows(b)]).filter(([, windows]) => windows.length));
      const view = [...candidates.keys()];
      const weights = view.map(b => candidates.get(b).length *
        (cfg.sampling === "PrioritizedWindows" ? Math.pow(b.priority, rules.strategy_params.alpha) + 1e-9 : 1));
      const anchors = view.length ? weightedSample(view, weights, per, sim.rand, true) : null;
      if (!anchors) return null;
      out.push(...anchors);
      for (const b of anchors) {
        const options = candidates.get(b), chosen = options[Math.floor(sim.rand() * options.length)];
        selected.set(`${b.id}:${chosen.t}`, chosen);
      }
    }
    const windows = [...selected.values()];
    const leases = [...new Set(windows.flatMap(w => w.segments.map(s => s.block)))];
    table.acquire(leases);
    return { blocks: out, leases, windows };
  };
  const finishRead = batch => {
    if (perDraw) { table.accountDraw(batch.blocks, cfg.window); table.release(batch.leases); sim.lossRows += batch.blocks.length * spec.loss; }
    else table.consume(batch.blocks);
  };
  const publish = (blocks, version) => {
    table.complete(blocks, version);
    if (logical) for (const b of blocks) logical.publish(b);
  };

  sim.step = () => {
    sim.tick++;
    for (const w of sim.workers) {
      if (!w.alive) continue;
      for (const pending of w.tails) for (const b of pending.blocks) b.last_updated = sim.tick;
      if (w.claim === null) {
        const blocks = tryClaim(w);
        if (blocks) {
          if (logical) for (const b of blocks) logical.remove(b);
          w.version = sim.version; table.claim(blocks, w.version, w.id, sim.tick); w.claim = blocks;
          blocks.forEach((b, lane) => { b.stream = `${w.id}:${w.incarnation}:${lane}`; b.streamStep = w.step; b.tail = 0; });
        }
        else w.blockedTicks++;
      }
      if (w.claim !== null) {
        let done = false;
        const before = Math.floor(w.claim[0].fill * horizon / cfg.fill_ticks);
        for (const b of w.claim) { b.fill++; b.last_updated = sim.tick; if (b.fill >= cfg.fill_ticks) done = true; }
        const rows = Math.floor(w.claim[0].fill * horizon / cfg.fill_ticks) - before;
        for (const pending of w.tails) {
          pending.remaining = Math.max(0, pending.remaining - rows);
          for (const b of pending.blocks) b.tail = pending.remaining;
          if (!pending.remaining) publish(pending.blocks, pending.version);
        }
        w.tails = w.tails.filter(p => p.remaining);
        if (done) {
          if (trailing) {
            for (const b of w.claim) b.tail = trailing;
            w.tails.push({ blocks: w.claim, remaining: trailing, version: w.version });
          } else publish(w.claim, w.version);
          w.claim = null; w.fills++; w.step++;
        }
      }
    }
    const stale = table.blocks.filter(b => b.status === FILLING && sim.tick - b.last_updated > cfg.stale_timeout_s);
    if (stale.length) { if (logical) for (const b of stale) logical.remove(b); table.abandon(stale); }

    const L = sim.learner;
    if (L.batch === null && !L.training) {
      const batch = perDraw ? drawWindows() : selectBatch();
      if (batch) {
        L.progress = 0;
        const versions = [...new Set(batch.blocks.map(b => b.version))];
        L.lastGap = sim.version - Math.min(...versions);
        sim.selectEvent = { tick: sim.tick, pool: batch.leases.map(b => b.id) };
        if (perDraw) {
          sim.acquisitions.push({ versions });
          sim.lastAnchors = [];
          for (const win of batch.windows.slice(0, 96)) {
            let position = 0;
            for (const segment of win.segments) {
              const b = segment.block;
              b.heat ||= new Array(horizon).fill(0);
              for (let row = 0; row < segment.length; row++, position++)
                if (position >= spec.burn && position < spec.burn + spec.loss && segment.row + row < horizon)
                  b.heat[segment.row + row]++;
              sim.lastAnchors.push({ id: b.id, t: segment.row, length: segment.length, tick: sim.tick });
            }
          }
        }
        if ((perDraw || cfg.learner_read === COPY_OUT) && copyTicks === 0) { finishRead(batch); L.training = true; }
        else { L.batch = batch; L.copyLeft = copyTicks; }
      } else L.idleTicks++;
    }
    if (L.batch !== null && L.copyLeft > 0) {
      L.copyLeft--;
      if (L.copyLeft === 0) { finishRead(L.batch); L.batch = null; L.training = true; }
    } else if (L.batch !== null || L.training) {
      L.progress++;
      if (L.progress >= cfg.update_ticks) {
        sim.version++;
        if (L.batch !== null) { finishRead(L.batch); L.batch = null; }
        L.training = false; L.updates++;
        sim.metrics.gap.push(L.lastGap);
      }
    }
    sim.metrics.backlog.push(table.count(COMPLETE) / Math.max(readBlocks, 1));
    const alive = sim.workers.filter(w => w.alive);
    sim.metrics.workerBlocked.push(alive.length ? alive.filter(w => w.claim === null).length / alive.length : 0);
    sim.metrics.learnerIdle.push(L.batch === null && !L.training ? 1 : 0);
  };
  sim.run = n => { for (let i = 0; i < n; i++) sim.step(); return sim; };
  sim.stats = (tail = 0.5) => {
    const cut = a => a.slice(Math.floor(a.length * tail));
    const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN;
    const c = table.counters;
    return {
      gap: mean(cut(sim.metrics.gap)), backlog: mean(cut(sim.metrics.backlog)),
      workerBlocked: mean(cut(sim.metrics.workerBlocked)), learnerIdle: mean(cut(sim.metrics.learnerIdle)),
      updates: sim.learner.updates, blocksTouched: table.blocks.filter(b => b.claim_seq >= 0).length,
      discarded: c.discarded_unread, utd: c.inserted ? c.trained / c.inserted : NaN,
      lossRatio: c.inserted ? sim.lossRows / c.inserted : NaN,
      copyTicks, copyFrac: copyTicks / (copyTicks + cfg.update_ticks),
    };
  };
  return sim;
}

// Named Ant/Shadow presets mirror current data geometry and replay choices.
// Historical topologies remain illustrative; no timing here predicts GPU FPS.
const PPO = { granularity: "slot", sampling: "OldestFirst", retention: "FreeAfterUse", flow_control: "NoFlowControl" };
const PRESETS = {
  "ant.py (1 rollout GPU, 10 rounds; illustrative timing)": { ...PPO, policy_surrogate: "ppo_with_target",
    rollout_gpus: 1, envs_per_rollout: 8192, capacity_slots: 81920,
    learner_batch_slots: 8192, rollout_horizon: 16, fill_ticks: 42, update_ticks: 27 },
  "PPO FIFO baseline (illustrative timing)": { ...PPO, rollout_gpus: 1, envs_per_rollout: 8192, capacity_slots: 81920,
    learner_batch_slots: 8192, rollout_horizon: 16, fill_ticks: 42, update_ticks: 27 },
  "dextrah_async_vanilla_ppo.py (4 rollouts; illustrative timing)": { ...PPO, rollout_gpus: 4, envs_per_rollout: 4096,
    capacity_slots: 81920, learner_batch_slots: 12288, fill_ticks: 21, update_ticks: 16 },
  "Historical 4+4 sync topology (illustrative timing)": { ...PPO, rollout_gpus: 4, learner_gpus: 4, envs_per_rollout: 4096,
    capacity_slots: 16384, learner_batch_slots: 4096, fill_ticks: 35, update_ticks: 22 },
  "Historical 3-rollout topology (illustrative timing)": { ...PPO, rollout_gpus: 3, envs_per_rollout: 4096,
    capacity_slots: 204800, learner_batch_slots: 12288, fill_ticks: 21, update_ticks: 16 },
  "SAC (UniformWindows · RecycleOldest · min_complete_slots)": {
    granularity: "window", sampling: "UniformWindows", retention: "RecycleOldest", flow_control: "NoFlowControl",
    learner_read: COPY_OUT, rollout_gpus: 1, envs_per_rollout: 4096, capacity_slots: 4096 * 64,
    min_complete_slots: 4096 * 4, batch_size: 8192, rollout_horizon: 24, n_step: 1, fill_ticks: 42, update_ticks: 27 },
};
for (const mode of WINDOW_MODES) PRESETS[`Shadow Hand SAC · ${mode} (illustrative timing)`] = {
  granularity: "window", sampling: "UniformWindows", retention: "RecycleOldest", flow_control: "NoFlowControl",
  learner_read: COPY_OUT, rollout_gpus: 1, envs_per_rollout: 8192, capacity_slots: 524288,
  min_complete_slots: 196608, batch_size: 4096, n_step: 5, window_mode: mode,
  rollout_horizon: mode === "default" ? 6 : 1,     // default mode needs n_step + 1 rows inside a slot; the shipped config is logical at T=1
  fill_ticks: 8, update_ticks: 6, copy_ticks: 1,
};
PRESETS["Recurrent SAC · logical (illustrative timing)"] = {
  ...PRESETS["Shadow Hand SAC · logical (illustrative timing)"],
  recurrent: { seq_length: 4, burn_in: 2, stride: 1, state_init: "stored" },
};

// ── UI state rules, shared by index.html and the headless smoke in test.cjs ──
// The algorithm declares its consumer granularity and a default strategy for
// it; changing the consumer resets sampling to that default and swaps the
// intake field, exactly as the algorithms do. optionReasons() gives, per knob,
// the check_composition reason each choice WOULD violate from the current
// state (null = selectable), so illegal choices are greyed, never reachable.
const DEFAULT_SAMPLING = { slot: "OldestFirst", window: "UniformWindows" };
function uiSelect(cfg, knob, value) {
  const next = { ...cfg, [knob]: value };
  if (knob === "granularity") {
    next.sampling = DEFAULT_SAMPLING[value];
    if (value === "window") { next.learner_batch_slots = undefined; next.min_complete_slots ??= cfg.envs_per_rollout; }
    else { next.min_complete_slots = undefined; next.learner_batch_slots ??= cfg.envs_per_rollout; next.window_mode = "default"; }
  }
  for (const [k, family] of [["sampling", STRATEGIES], ["retention", RETENTIONS], ["flow_control", FLOWS]])
    if (knob === k && cfg[k] !== value) next[`${k}_params`] = { ...family[value].params };
  return next;
}
function optionReasons(cfg) {
  const out = {};
  for (const [knob, family] of [["sampling", STRATEGIES], ["retention", RETENTIONS], ["flow_control", FLOWS]]) {
    out[knob] = {};
    for (const name of Object.keys(family)) out[knob][name] = checkComposition(uiSelect(cfg, knob, name));
  }
  return out;
}
// The page's greying predicate. Greying every option check_composition refuses
// from the CURRENT state makes legal compositions unreachable: from FIFO PPO
// (OldestFirst × FreeAfterUse) no retaining retention is legal (rule e) and no
// re-drawing strategy is legal (rule c), so LeastTrainedFirst × KeepKUses could
// never be clicked. An option is therefore disabled only when no choice of the
// other two families can make it legal at this granularity and read mode;
// a refused-but-completable option stays selectable, marked with its reason,
// and the reason line then names the family to change next.
const FAMILIES = { sampling: STRATEGIES, retention: RETENTIONS, flow_control: FLOWS };
// How the chosen plugin is spelled in a config: the bare name, or the call
// form dex_rl.core.plugin.normalize_block accepts (keyword literals only).
function callForm(name, params) {
  const keys = Object.keys(params || {});
  return keys.length ? `${name}(${keys.map(k => `${k}=${JSON.stringify(params[k])}`).join(", ")})` : name;
}
function completable(cfg, knob, name) {
  const others = Object.keys(FAMILIES).filter(k => k !== knob);
  for (const a of Object.keys(FAMILIES[others[0]]))
    for (const b of Object.keys(FAMILIES[others[1]]))
      if (checkComposition(uiSelect(uiSelect(uiSelect(cfg, knob, name), others[0], a), others[1], b)) === null) return true;
  return false;
}
function disabledOptions(cfg) {
  const out = {};
  for (const knob of Object.keys(FAMILIES))
    out[knob] = Object.keys(FAMILIES[knob]).filter(name => name !== cfg[knob] && !completable(cfg, knob, name));
  return out;
}

// Machine-readable name lists: the parity test compares these with dex_rl's registry.
const NAMES = {
  sampling: Object.keys(STRATEGIES), retention: Object.keys(RETENTIONS), flow_control: Object.keys(FLOWS),
  replay_buffer: ["capacity_slots", "learner_read", "claim_locality", "stale_timeout_s"],
  claim_locality: CLAIM_LOCALITIES,
  window_mode: WINDOW_MODES, window_mode_config: "buffer.window_mode",
  window_mode_override: 'task_args["buffer.window_mode"]',
  planner: ["EpochPermutation", "VersionStratifiedBatchSampler", "SapgMinibatchPlanner"],
  strategy_declarations: Object.fromEntries(Object.entries(STRATEGIES).map(([n, s]) => [n, s.requirements])),
  algo_cfg_replay: ["sampling", "retention", "flow_control", "min_complete_slots"],
  learner_read: READ_MODES,
  params: Object.fromEntries([...Object.entries(STRATEGIES), ...Object.entries(RETENTIONS), ...Object.entries(FLOWS)]
    .map(([n, p]) => [n, Object.keys(p.params)])),
};

const DexScaleDataViz = { EMPTY, FILLING, COMPLETE, READ_MODES, CLAIM_LOCALITIES, WINDOW_MODES, windowSpec, STRATEGIES, RETENTIONS, FLOWS,
                    checkComposition, SlotTable, PARAM_DEFAULTS, makeSim, PRESETS, NAMES,
                    DEFAULT_SAMPLING, uiSelect, optionReasons, disabledOptions, callForm };
if (typeof module !== "undefined" && module.exports) module.exports = DexScaleDataViz;
else root.DexScaleDataViz = DexScaleDataViz;
})(typeof window !== "undefined" ? window : globalThis);

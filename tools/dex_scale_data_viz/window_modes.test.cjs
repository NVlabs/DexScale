// Window geometry and lifecycle laws for the schematic; no timing predictions.
const assert = require("node:assert/strict");
const { makeSim, PRESETS, STRATEGIES, optionReasons, disabledOptions, COMPLETE, FILLING, EMPTY } = require("./sim.js");
const base = { ...PRESETS["Shadow Hand SAC · default (illustrative timing)"], envs_per_rollout: 2,
  capacity_slots: 64, min_complete_slots: 2, batch_size: 32, fill_ticks: 4, update_ticks: 5,
  copy_ticks: 2, stale_timeout_s: 5, rollout_horizon: 4, n_step: 3 };   // the laws below are about rules, not slot geometry

// A window consumer never consumes whole slots, even when its sampler does not
// request retained data. FreeAfterUse therefore cannot make collection progress.
{
  const original = STRATEGIES.UniformWindows.requirements;
  STRATEGIES.UniformWindows.requirements = { ...original, needs_retained_pool: false };
  try {
    assert.throws(() => makeSim({ ...base, retention: "FreeAfterUse" }), /retaining/);
  } finally {
    STRATEGIES.UniformWindows.requirements = original;
  }
}

// Predict alternate plugins using their own arguments, while preserving the
// current plugin's explicitly entered values.
{
  const cfg = { ...base, granularity: "slot", policy_surrogate: "ppo_with_target",
    sampling: "LeastTrainedFirst", retention: "KeepKUses", retention_params: { k: 3 },
    flow_control: "ReplayRatio", flow_control_params: { target: 1, tolerance_rounds: 1 },
    learner_batch_slots: 2, min_complete_slots: undefined };
  assert.equal(optionReasons(cfg).retention.RecycleOldest, null);
  assert.equal(optionReasons(cfg).flow_control.NoFlowControl, null);
  assert(!disabledOptions(cfg).retention.includes("RecycleOldest"));
  assert(optionReasons({ ...cfg, retention_params: { k: 0 } }).retention.KeepKUses.includes("invalid"));
}

// Allocation groups are aligned contiguous writer claims; learner selections
// may still gather scattered blocks after FIFO or replay sampling.
{
  const cfg = { ...base, envs_per_rollout: 1, capacity_slots: 4, min_complete_slots: 2,
    batch_size: 1, rollout_horizon: 2, n_step: 1, fill_ticks: 10, update_ticks: 10 };
  for (const oldestState of [COMPLETE, FILLING]) {
    const logical = makeSim({ ...cfg, window_mode: "logical" });
    logical.blocks.forEach((b, i) => {
      b.status = i === 0 ? oldestState : COMPLETE; b.claim_seq = i;
      b.lease = i === 0 && oldestState === COMPLETE ? 1 : 0;
    });
    logical.step();
    assert.equal(logical.workers[0].claim, null, "logical copy_out must wait on the oldest leased/FILLING group");
  }

  const mixed = makeSim({ ...cfg, window_mode: "logical", worker_blocks: [2] });
  mixed.blocks.forEach((b, i) => { b.status = i === 0 ? EMPTY : i === 1 ? COMPLETE : FILLING; b.claim_seq = i; });
  mixed.step();
  assert.deepEqual(mixed.workers[0].claim.map(b => b.id), [0, 1], "mixed EMPTY/COMPLETE group is reusable");

  const scattered = makeSim({ ...cfg, learner_read: "zero_copy", worker_blocks: [2] });
  scattered.blocks.forEach((b, i) => { b.status = i % 2 ? FILLING : EMPTY; });
  scattered.step();
  assert.equal(scattered.workers[0].claim, null, "writer claims cannot combine scattered empty blocks");
  const ring = makeSim({ ...cfg, worker_blocks: [2] });
  ring.table.counters.cursor = 1;
  ring.step();
  assert.deepEqual(ring.workers[0].claim.map(b => b.id), [2, 3], "copy_out cursor names an aligned writer range");

  assert.throws(() => makeSim({ ...cfg, capacity_slots: 6, worker_blocks: [4] }), /tile|multiple/);
  const joining = makeSim({ ...cfg, capacity_slots: 6 });
  assert.throws(() => joining.joinWorker(4), /tile|multiple/);
  joining.dropWorker(0);
  assert.throws(() => joining.joinWorker(4, 0), /tile|multiple/);
}

{
  const sim = makeSim({ granularity: "slot", sampling: "OldestFirst", retention: "FreeAfterUse",
    flow_control: "NoFlowControl", learner_read: "copy_out", rollout_gpus: 1, learner_gpus: 1,
    envs_per_rollout: 1, capacity_slots: 4, learner_batch_slots: 2, rollout_horizon: 2,
    fill_ticks: 10, update_ticks: 10, copy_ticks: 2 });
  sim.blocks.forEach((b, i) => { b.status = COMPLETE; b.claim_seq = [0, 3, 1, 2][i]; });
  sim.step();
  assert.deepEqual(sim.learner.batch.blocks.map(b => b.id), [0, 2], "copy_out permits scattered FIFO reads");
  sim.run(2);
  assert(sim.blocks.every(b => b.priority === 1), "training accounting must not invent priority updates");
}

assert.throws(() => makeSim({ ...base, window_mode: "trailing", capacity_slots: 4 }), /capacity|intake/);

{
  const view = Array.from({ length: 10 }, (_, i) => ({ times_trained: i < 5 ? 0 : 1, claim_seq: i }));
  for (const [count, fresh] of [[1, 0], [3, 2], [5, 2]]) {
    const selected = STRATEGIES.MixedFreshReplay.select(view, count, () => 0.5, { fresh_fraction: 0.5 });
    assert.equal(selected.filter(b => b.times_trained === 0).length, fresh, "fresh quota uses Python ties-to-even rounding");
  }
}

for (const mode of ["default", "trailing", "logical"]) {
  const sim = makeSim({ ...base, window_mode: mode });
  sim.run(40);
  assert(sim.learner.updates > 0, mode);
  for (const window of sim.eligibleWindows()) {
    assert.equal(window.segments.reduce((n, segment) => n + segment.length, 0), 4);
    if (mode === "default") assert.equal(window.t, 0);
    if (mode === "logical") {
      assert(window.segments.every(segment => segment.block.stream === window.block.stream));
      assert(window.segments.every(segment => segment.claim === segment.block.claim_seq));
    }
  }
}

{
  const sim = makeSim({ ...base, window_mode: "trailing", copy_ticks: 0 });
  sim.run(4);
  assert.equal(sim.table.count(COMPLETE), 0);
  assert.equal(sim.workers[0].tails.length, 1);
  const pending = sim.workers[0].tails[0].blocks;
  sim.run(2);
  assert(pending.every(block => block.status === FILLING && block.tail === 1));
  sim.step();
  assert(pending.every(block => block.status === COMPLETE));
  assert.deepEqual([...new Set(sim.eligibleWindows().map(window => window.t))], [0, 1, 2, 3]);
}

{
  const sim = makeSim({ ...base, window_mode: "logical", rollout_horizon: 1, n_step: 3, min_complete_slots: 4 });
  sim.run(8);
  assert.equal(sim.learner.updates, 0, "context must arrive from the same stream");
  sim.run(40);
  assert(sim.learner.updates > 0);
  const joined = sim.joinWorker(4);
  sim.run(24);
  assert([...sim.logical.rings.keys()].filter(key => key.startsWith(`${joined}:`)).length === 4);
  const updates = sim.learner.updates;
  sim.step();
  const dying = sim.workers[0].claim;
  sim.dropWorker(0);
  sim.run(12);
  if (dying) assert(dying.every(block => block.status !== FILLING || block.worker !== 0));
  assert(sim.learner.updates > updates, "surviving streams keep learning");
  sim.joinWorker(2, 0);
  assert.equal(sim.workers[0].incarnation, 2);
  sim.run(160);
  for (const window of sim.eligibleWindows()) {
    assert(window.segments.every(segment => segment.block.stream === window.block.stream));
    assert(window.segments.every(segment => segment.block.claim_seq === segment.claim));
  }
  assert(sim.learner.updates > updates + 10);
}

{
  const sim = makeSim({ ...base, window_mode: "logical", rollout_horizon: 2,
    min_complete_slots: 6, recurrent: { seq_length: 4, burn_in: 2, stride: 1, state_init: "stored" } }).run(100);
  assert.equal(sim.spec.span, 9);
  assert(sim.learner.updates > 0);
  assert(sim.lastAnchors.some(window => window.t === 0));
  assert.throws(() => makeSim({ ...base, window_mode: "trailing", recurrent: { seq_length: 4, burn_in: 2 } }), /feed-forward/);
  assert.throws(() => makeSim({ ...base, window_mode: "logical", learner_gpus: 2 }), /one learner shard/);
  assert.throws(() => makeSim({ ...base, window_mode: "default", rollout_horizon: 1 }), /required window/);
  assert.throws(() => makeSim({ ...base, window_mode: "typo" }), /window_mode/);
  assert.throws(() => makeSim({ ...base, n_step: 0 }), /positive integer/);
  assert.throws(() => makeSim({ ...base, window_mode: "trailing", flow_control: "ReplayRatio",
    flow_control_params: { target: 1, tolerance_rounds: 1 } }), /seed cannot reach intake/);
}

{
  const sim = makeSim({ ...base, window_mode: "trailing", capacity_slots: 6, copy_ticks: 50 }).run(24);
  assert(sim.workers[0].tails.length > 0);
  const pending = sim.workers[0].tails.flatMap(tail => tail.blocks);
  assert(pending.every(block => block.status === FILLING && block.last_updated === sim.tick));
  sim.dropWorker(0);
  sim.run(6);
  assert(pending.every(block => block.status === EMPTY));
}

{
  const sim = makeSim({ ...base, window_mode: "logical", rollout_horizon: 1, min_complete_slots: 4, copy_ticks: 3 }).run(40);
  for (let tick = 0; tick < 20 && !sim.learner.batch; tick++) sim.step();
  const read = sim.learner.batch;
  assert(read && read.windows.length);
  const participants = new Set(read.windows.flatMap(window => window.segments.map(segment => segment.block)));
  assert.deepEqual(new Set(read.leases), participants);
  assert([...participants].every(block => block.lease > 0 && block.status === COMPLETE));
}

console.log("Window modes: geometry, delayed publication, leases, joins, restarts and recycling passed.");

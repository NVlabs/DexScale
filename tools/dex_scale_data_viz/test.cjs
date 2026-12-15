// Headless laws for the sim engine, in the shipped knob vocabulary.
// Run: node tools/dex_scale_data_viz/test.cjs
const { makeSim, PRESETS, checkComposition, COMPLETE, PARAM_DEFAULTS, STRATEGIES, RETENTIONS, FLOWS,
        uiSelect, optionReasons, disabledOptions, DEFAULT_SAMPLING, callForm } = require("./sim.js");

// The measured topologies (2026-07-14/15 runs) the original laws were fitted on.
// Target PPO permits the retained-pool variants exercised below. These timing
// laws describe explicit schematic scenarios, not the current Ant config.
const PPO = { granularity: "slot", sampling: "OldestFirst", retention: "FreeAfterUse", flow_control: "NoFlowControl",
              policy_surrogate: "ppo_with_target" };
const LOCAL11 = { ...PPO, rollout_gpus: 1, envs_per_rollout: 4096, capacity_slots: 4096 * 20, learner_batch_slots: 4096,
                  fill_ticks: 42, update_ticks: 27 };
const OSMO31 = { ...PPO, rollout_gpus: 3, envs_per_rollout: 4096, capacity_slots: 4096 * 40, learner_batch_slots: 4096,
                 fill_ticks: 21, update_ticks: 16 };
const RATE_MATCHED = { ...OSMO31, capacity_slots: 4096 * 6, learner_batch_slots: 4096 * 3, update_ticks: 47 };
const CI44 = { ...PPO, rollout_gpus: 4, learner_gpus: 4, envs_per_rollout: 4096, capacity_slots: 4096 * 8,
               learner_batch_slots: 4096, fill_ticks: 35, update_ticks: 22 };
const WINDOWS = { granularity: "window", sampling: "UniformWindows", retention: "RecycleOldest",
                  flow_control: "NoFlowControl", learner_read: "copy_out", min_complete_slots: 4096,
                  learner_batch_slots: undefined };
const throws = cfg => { try { makeSim(cfg); return false; } catch (e) { return e.message; } };

let failures = 0, laws = 0;
const check = (name, cond, detail) => {
  laws++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}  (${detail})`);
  if (!cond) failures++;
};

// Law 1 — consumer faster than producer: gap pins at ~1, capacity unused.
{
  const st = makeSim(LOCAL11).run(5000).stats();
  check("1:1 gap ≈ 1", st.gap <= 1.01, `gap=${st.gap.toFixed(2)}`);
  check("1:1 only 2 blocks ever used", st.blocksTouched === 2, `touched=${st.blocksTouched}/20`);
  check("1:1 learner idles (rollout-bound)", st.learnerIdle > 0.2, `idle=${(st.learnerIdle * 100).toFixed(0)}%`);
}
// Law 2 — producers outpace consumer: gap ≈ occupancy ≈ capacity − in-flight (measured 39).
{
  const s = makeSim(OSMO31).run(20000), st = s.stats();
  check("3:1 gap matches measured run (39)", Math.abs(st.gap - 39) <= 1.5, `gap=${st.gap.toFixed(1)}`);
  check("3:1 backlog pinned near capacity", st.backlog > s.nBlocks - 4, `backlog=${st.backlog.toFixed(1)}/${s.nBlocks}`);
  check("3:1 learner ~never idle", st.learnerIdle < 0.10, `idle=${(st.learnerIdle * 100).toFixed(1)}%`);
  check("3:1 workers blocked ~55%", st.workerBlocked > 0.4 && st.workerBlocked < 0.7, `blocked=${(st.workerBlocked * 100).toFixed(0)}%`);
}
// Law 3 — rate-matched consumption: gap collapses even with 3 producers.
{
  const st = makeSim(RATE_MATCHED).run(20000).stats();
  check("rate-matched gap ≤ 2", st.gap <= 2.01, `gap=${st.gap.toFixed(2)}`);
}
// Law 4 — a sub-fill read (learner_batch_slots < envs_per_rollout) drains fills
// front to back: same UTD, no deadlock, block = the learner's read.
{
  const s = makeSim({ ...RATE_MATCHED, learner_batch_slots: 2048 }).run(20000), st = s.stats();
  check("sub-fill read runs FIFO without wedging", s.block === 2048 && st.updates > 100 && Math.abs(st.utd - 1) < 0.15,
        `block=${s.block} updates=${st.updates} utd=${st.utd.toFixed(2)}`);
}
// Law 5 — 4+4 sync CI shape: lockstep learners, gap ~1.
{
  const st = makeSim(CI44).run(20000).stats();
  check("4+4 sync gap ≈ 1", st.gap <= 2.01, `gap=${st.gap.toFixed(2)}`);
  check("4+4 sync learner waits on fill", st.learnerIdle > 0.2, `idle=${(st.learnerIdle * 100).toFixed(0)}%`);
}

// ── Policy laws (algo_cfg.replay) ────────────────────────────────────────

// Law 6 — KeepUntilStale + VersionWindow caps the gap at max_version_gap and
// sweeps the stale tail at consume without training it.
{
  const st = makeSim({ ...OSMO31, sampling: "VersionWindow", retention: "KeepUntilStale", learner_read: "copy_out",
    sampling_params: { max_version_gap: 5 }, retention_params: { max_version_gap: 5 } }).run(20000).stats();
  check("VersionWindow caps gap ≤ max_version_gap", st.gap <= 5.01, `gap=${st.gap.toFixed(2)}`);
  check("KeepUntilStale discards the untrained stale tail", st.discarded > 0, `discarded=${st.discarded}`);
}
// Law 7 — RecycleOldest + UniformReplay: data is reused; under zero_copy
// (natural eviction) nothing unread is ever burned.
{
  const s = makeSim({ ...LOCAL11, sampling: "UniformReplay", retention: "RecycleOldest", learner_read: "zero_copy" }).run(20000);
  const st = s.stats();
  check("RecycleOldest reuses data (UTD > 1)", st.utd > 1.0 && st.updates > 100, `utd=${st.utd.toFixed(2)} updates=${st.updates}`);
  check("RecycleOldest × zero_copy never burns unread data", st.discarded === 0, `discarded=${st.discarded}`);
  check("RecycleOldest learner never idle", st.learnerIdle < 0.05, `idle=${(st.learnerIdle * 100).toFixed(1)}%`);
}
// Law 8 — KeepKUses frees at exactly k reads; under claim pressure the escape
// hatch recycles read blocks, so steady UTD sits in [1, k].
{
  const st = makeSim({ ...RATE_MATCHED, sampling: "UniformReplay", retention: "KeepKUses", learner_read: "copy_out",
    retention_params: { k: 2 } }).run(20000).stats();
  check("KeepKUses(k=2): 1 ≤ UTD ≤ 2", st.utd >= 0.95 && st.utd <= 2.05, `utd=${st.utd.toFixed(2)}`);
}
// Law 9 — ReplayRatio makes UTD a blocking invariant (≈ target) on both sides.
{
  const st = makeSim({ ...OSMO31, flow_control: "ReplayRatio",
    flow_control_params: { target: 1.0, tolerance_rounds: 1 } }).run(20000).stats();
  check("ReplayRatio pins UTD ≈ target", Math.abs(st.utd - 1) < 0.15, `utd=${st.utd.toFixed(2)}`);
  check("ReplayRatio caps the gap (no runaway backlog)", st.gap < 10, `gap=${st.gap.toFixed(1)} (39 unbounded)`);
}
// Law 10 — composition rule (d): a gating flow over a policy that never
// recycles is rejected (a full pool deadlocks).
{
  const bad = throws({ ...OSMO31, flow_control: "MinFreshFraction", flow_control_params: { fraction: 0.9 } });
  check("MinFreshFraction × FreeAfterUse rejected by composition", /wedges at 100% blocked/.test(bad), bad);
}
// Law 11 — a gate must never wait on a read it is itself preventing. Blocks a
// strategy can no longer select (VersionWindow: aged out of the gap) are dead
// and recyclable unread, so VersionWindow × KeepUntilStale × MinFreshFraction
// breathes; a gate over a policy that can free nothing without a read
// (MinFreshFraction × KeepKUses) is refused by rule (d) instead of wedging.
{
  const bad = throws({ ...OSMO31, sampling: "UniformReplay", retention: "KeepKUses", flow_control: "MinFreshFraction",
    learner_read: "copy_out", retention_params: { k: 1000 }, flow_control_params: { fraction: 0.9 } });
  check("MinFreshFraction × KeepKUses refused by rule (d)", /wedges at 100% blocked/.test(bad), bad);
  const st = makeSim({ ...OSMO31, sampling: "VersionWindow", retention: "KeepUntilStale", flow_control: "MinFreshFraction",
    learner_read: "copy_out", sampling_params: { max_version_gap: 3 }, retention_params: { max_version_gap: 3 },
    flow_control_params: { fraction: 0.5 } }).run(20000).stats();
  check("VersionWindow × KeepUntilStale × MinFreshFraction never wedges (dead blocks recycle)",
        st.workerBlocked < 0.9 && st.updates > 100, `blocked=${(st.workerBlocked * 100).toFixed(0)}% updates=${st.updates}`);
  check("and the gap stays within the window", st.gap <= 3.01, `gap=${st.gap.toFixed(2)}`);
  const bad2 = throws({ ...LOCAL11, sampling: "OldestFirst", retention: "RecycleOldest" });
  check("OldestFirst × RecycleOldest refused by rule (e) naming LeastTrainedFirst", /LeastTrainedFirst/.test(bad2), bad2);
}
// Law 12 — MixedFreshReplay re-draws units, so it needs a retained pool
// (rejected over FreeAfterUse); over RecycleOldest it mixes (UTD > 1).
{
  const bad = throws({ ...RATE_MATCHED, sampling: "MixedFreshReplay" });
  check("MixedFreshReplay × FreeAfterUse rejected (re-draws units)", /frees at first use/.test(bad), bad);
  const st = makeSim({ ...LOCAL11, learner_batch_slots: 4096 * 2, sampling: "MixedFreshReplay", retention: "RecycleOldest",
    learner_read: "copy_out", sampling_params: { fresh_fraction: 0.5 } }).run(20000).stats();
  check("MixedFreshReplay × RecycleOldest mixes (UTD > 1)", st.updates > 100 && st.utd > 1.0,
        `updates=${st.updates} utd=${st.utd.toFixed(2)}`);
}

// ── learner_read laws ────────────────────────────────────────────────────

// Law 13 — copy_out releases at the copy event: on a one-round buffer the
// fill and the update overlap (cycle = max), zero_copy serializes them (sum).
{
  const tight = { ...LOCAL11, capacity_slots: 4096 };
  const a = makeSim({ ...tight, learner_read: "zero_copy" }).run(20000).stats();
  const b = makeSim({ ...tight, learner_read: "copy_out" }).run(20000).stats();
  check("copy_out overlaps fill with update (more updates)", b.updates > a.updates * 1.4, `updates ${a.updates} -> ${b.updates}`);
  check("copy_out unblocks the writer", b.workerBlocked < a.workerBlocked - 0.2,
        `blocked ${(a.workerBlocked * 100).toFixed(0)}% -> ${(b.workerBlocked * 100).toFixed(0)}%`);
}
// Law 14 — composition mirrors check_composition, reason for reason.
{
  check("KeepUntilStale × zero_copy rejected (legal_reads)",
        /legal_reads/.test(throws({ ...LOCAL11, retention: "KeepUntilStale", learner_read: "zero_copy" })), "rule a");
  check("window strategy under a slot consumer rejected (granularity)",
        /granularity/.test(throws({ ...LOCAL11, sampling: "UniformWindows", retention: "RecycleOldest" })), "rule b");
  check("UniformWindows × FreeAfterUse rejected (needs a retained pool)",
        /requires retaining/.test(throws({ ...LOCAL11, ...WINDOWS, retention: "FreeAfterUse" })), "window residency");
  check("learner_batch_slots on a per-draw algorithm rejected",
        /learner_batch_slots does not apply/.test(throws({ ...LOCAL11, ...WINDOWS, learner_batch_slots: 4096 })), "granularity rule");
  check("min_complete_slots missing on a per-draw algorithm rejected",
        /min_complete_slots is required/.test(throws({ ...LOCAL11, ...WINDOWS, min_complete_slots: undefined })), "granularity rule");
  check("min_complete_slots on a whole-horizon algorithm rejected",
        /min_complete_slots does not apply/.test(throws({ ...LOCAL11, min_complete_slots: 4096 })), "granularity rule");
  check("capacity_slots must be a multiple of envs_per_rollout",
        /capacity_slots\/envs_per_rollout/.test(throws({ ...LOCAL11, capacity_slots: 4096 * 20 + 1 })), "host rule");
  check("checkComposition reports null for a legal combo", checkComposition({ ...PARAM_DEFAULTS, ...LOCAL11 }) === null, "PPO defaults");
}

// ── per-draw laws (window granularity) ───────────────────────────────────

// Law 15 — SAC per-draw mode (UniformWindows · RecycleOldest · copy_out): the
// learner never idles once warm, writers never wait (every block is touched,
// so the cursor always finds a read block), UTD floats to fill/update.
{
  const st = makeSim({ ...LOCAL11, ...WINDOWS }).run(20000).stats();
  check("per-draw replay: learner never idle", st.learnerIdle < 0.05, `idle=${(st.learnerIdle * 100).toFixed(1)}%`);
  check("per-draw replay: writers wait only the turnaround", st.workerBlocked < 1.5 / LOCAL11.fill_ticks,
        `blocked=${(st.workerBlocked * 100).toFixed(1)}%`);
  check("per-draw replay: UTD ≈ fill/update speed ratio (42/27)", Math.abs(st.utd - 42 / 27) < 0.25, `utd=${st.utd.toFixed(2)}`);
}
// Law 16 — ReplayRatio gates window draws too: the floating UTD pins to target.
{
  const st = makeSim({ ...LOCAL11, ...WINDOWS, flow_control: "ReplayRatio",
    flow_control_params: { target: 1.0, tolerance_rounds: 1 } }).run(20000).stats();
  check("ReplayRatio pins per-draw UTD ≈ 1", Math.abs(st.utd - 1) < 0.15, `utd=${st.utd.toFixed(2)}`);
  check("ReplayRatio blocks the learner side (draws wait on inserts)", st.learnerIdle > 0.2, `idle=${(st.learnerIdle * 100).toFixed(0)}%`);
}
// Law 17 — MinFreshFraction paces window draws to fresh arrivals without wedging.
{
  const free = makeSim({ ...LOCAL11, ...WINDOWS }).run(20000).stats();
  const st = makeSim({ ...LOCAL11, ...WINDOWS, flow_control: "MinFreshFraction",
    flow_control_params: { fraction: 0.1 } }).run(20000).stats();
  check("MinFreshFraction paces window draws without deadlock",
        st.updates < free.updates && st.updates > free.updates * 0.4 && st.workerBlocked < 0.1,
        `updates=${st.updates} (unbounded ${free.updates}) blocked=${(st.workerBlocked * 100).toFixed(0)}%`);
}
// Law 18 — copy_ticks: the copy_out lease is held exactly copy_ticks, then released.
{
  const a = makeSim({ ...LOCAL11, ...WINDOWS, copy_ticks: 3 }).run(20000).stats();
  const b = makeSim({ ...LOCAL11, ...WINDOWS, copy_ticks: 0 }).run(20000).stats();
  check("copy phase stretches the update cycle by copy_ticks",
        Math.abs(a.updates - 20000 / 30) < 15 && Math.abs(b.updates - 20000 / 27) < 15,
        `updates copy=3t: ${a.updates} (30t cycle) vs copy=0: ${b.updates} (27t)`);
  check("zero_copy ignores copy_ticks (no copy phase exists)",
        makeSim({ ...LOCAL11, copy_ticks: 5 }).copyTicks === 0, "leases span the update instead");
}
// Law 19 — a window draw leases exactly the blocks its anchors touch; UTD
// counts transitions (W per anchor), not touched blocks.
{
  const s = makeSim({ ...LOCAL11, ...WINDOWS, copy_ticks: 3 });
  s.run(5000);
  for (let i = 0; i < 2000; i++) { s.step(); if (s.learner.copyLeft === 2) break; }
  const leased = s.blocks.filter(b => b.lease > 0).length;
  check("iid draw leases ~the whole resident pool during the copy", leased >= s.nBlocks - 2, `leased=${leased}/${s.nBlocks}`);
  s.run(13000);
  check("UTD counts transitions (42/30 cycle)", Math.abs(s.stats().utd - 42 / 30) < 0.2, `utd=${s.stats().utd.toFixed(2)}`);
}
// Law 20 — RecycleOldest × copy_out is the ring allocator: claims walk the
// address cursor (age ≡ address). iid window draws touch every block, so
// here nothing unread is reached (Law 29 has the case where it is).
{
  const s = makeSim({ ...OSMO31, ...WINDOWS, copy_ticks: 3 }).run(8000), st = s.stats();
  check("iid draws over the ring leave nothing unread to burn", st.discarded === 0, `discarded=${st.discarded}`);
  check("cursor stall is bounded by the copy, not the update", st.workerBlocked < 0.10, `blocked=${(st.workerBlocked * 100).toFixed(1)}%`);
}
// Law 21 — the cursor's address walk is strictly cyclic (single writer).
{
  const s = makeSim({ ...LOCAL11, ...WINDOWS }).run(2000);
  const seq = [];
  for (let i = 0; i < 4000 && seq.length < 30; i++) {
    const before = s.blocks.map(b => b.status);
    s.step();
    s.blocks.forEach((b, j) => { if (b.status === 1 && before[j] === COMPLETE) seq.push(j); });
  }
  let breaks = 0;
  for (let i = 1; i < seq.length; i++) if ((seq[i] - seq[i - 1] + s.nBlocks) % s.nBlocks !== 1) breaks++;
  check("ring allocator: address walk strictly cyclic", seq.length === 30 && breaks === 0, `evictions=${seq.length} breaks=${breaks}`);
}
// Law 22 — RecycleOldest × zero_copy: natural eviction around update-length
// leases; unread data is never sacrificed (per-round never-evict-unread).
{
  const st = makeSim({ ...LOCAL11, sampling: "UniformReplay", retention: "RecycleOldest", learner_read: "zero_copy" }).run(20000).stats();
  check("zero_copy recycling never burns unread data", st.discarded === 0, `discarded=${st.discarded}`);
  check("zero_copy recycling still trains and reuses (UTD > 1)", st.updates > 100 && st.utd > 1.0,
        `updates=${st.updates} utd=${st.utd.toFixed(2)}`);
}
// Law 23 — min_complete_slots gates the first draw: nothing is drawn until
// that many slots are COMPLETE, then draws proceed.
{
  const s = makeSim({ ...LOCAL11, ...WINDOWS, min_complete_slots: 4096 * 4 });
  let first = null;
  for (let i = 0; i < 1000 && first === null; i++) { s.step(); if (s.learner.training || s.learner.batch) first = s.tick; }
  check("min_complete_slots delays the first draw to the 4th complete fill",
        first !== null && first >= 4 * LOCAL11.fill_ticks && first < 5 * LOCAL11.fill_ticks + 2, `first draw at tick ${first}`);
  s.run(5000);
  check("and draws proceed afterwards", s.learner.updates > 50, `updates=${s.learner.updates}`);
}
// Law 24 — the circular-FIFO contract: under OldestFirst × FreeAfterUse every
// round is read exactly once, in claim order, with non-decreasing version, and
// no slot is acquired twice while resident — for any capacity ≥ one round and
// both read modes. Its retention counterpart: under LeastTrainedFirst ×
// RecycleOldest each resident round is read once before any is read twice.
{
  for (const rounds of [1, 2, 5]) for (const learner_read of ["zero_copy", "copy_out"]) {
    const s = makeSim({ ...LOCAL11, capacity_slots: 4096 * rounds, learner_read }).run(6000);
    const seqs = s.acquisitions.map(a => Math.min(...a.claim_seqs));
    const inOrder = seqs.every((v, i) => i === 0 || v === seqs[i - 1] + 1);
    const versions = s.acquisitions.map(a => Math.min(...a.versions));
    const monotone = versions.every((v, i) => i === 0 || v >= versions[i - 1]);
    const once = s.acquisitions.every(a => a.reads.every(r => r === 0));
    check(`OldestFirst × FreeAfterUse is a circular FIFO (capacity ${rounds} round(s), ${learner_read})`,
          s.acquisitions.length > 20 && inOrder && monotone && once,
          `${s.acquisitions.length} reads, claim order ${inOrder}, versions monotone ${monotone}, each slot once ${once}`);
  }
  const s = makeSim({ ...LOCAL11, sampling: "LeastTrainedFirst", retention: "RecycleOldest" }).run(20000);
  const fair = s.acquisitions.every(a => a.reads.every(r => r === a.pool_min_reads));
  check("LeastTrainedFirst × RecycleOldest reads every resident round once before any twice",
        s.acquisitions.length > 100 && fair, `${s.acquisitions.length} reads, fair ${fair}`);
}
// Law 26 — current-config and illustrative presets all construct and run.
{
  for (const [name, p] of Object.entries(PRESETS)) {
    const err = throws(p);
    const st = err ? null : makeSim(p).run(3000).stats();
    check(`preset runs: ${name}`, !err && st.updates > 0, err || `updates=${st.updates} gap=${st.gap.toFixed(1)}`);
  }
}

// Law 25 — headless UI smoke: for every consumer granularity × every plugin of
// each family × both read modes, drive the state machine as the page does
// (select → defaults → params → 100 ticks). Illegal choices must be reported
// as greyed (a reason), legal ones must construct and run; nothing may throw.
{
  let combos = 0, threw = 0, ran = 0, greyed = 0;
  for (const granularity of ["slot", "window"]) {
    for (const learner_read of ["zero_copy", "copy_out"]) {
      let base = uiSelect({ ...PARAM_DEFAULTS, ...LOCAL11, learner_read }, "granularity", granularity);
      if (base.sampling !== DEFAULT_SAMPLING[granularity]) { threw++; check("granularity switch resets sampling", false, granularity); }
      for (const [knob, family] of [["sampling", STRATEGIES], ["retention", RETENTIONS], ["flow_control", FLOWS]]) {
        for (const name of Object.keys(family)) {
          combos++;
          try {
            const reason = optionReasons(base)[knob][name];
            if (reason) { greyed++; continue; }                   // greyed out in the UI, never selectable
            const cfg = uiSelect(base, knob, name);
            makeSim(cfg).run(100); ran++;
          } catch (e) { threw++; console.log(`  smoke threw: ${granularity}/${learner_read} ${knob}=${name}: ${e.message}`); }
        }
      }
    }
  }
  check("UI smoke: every choice is greyed with a reason or runs; nothing throws",
        threw === 0 && ran + greyed === combos && ran > 0, `${combos} choices: ${ran} ran, ${greyed} greyed, ${threw} threw`);
}

// Law 27 — greying over every reachable UI state (every preset × consumer
// granularity × read mode × retention × flow, reached through uiSelect as the
// page does): the current selection is never disabled; an option is disabled
// iff no choice of the other two families can make it legal; and every legal
// composition at that granularity / read mode is reachable by clicking only
// enabled options (so no legal state is ever a dead end).
{
  const FAMILIES = { sampling: STRATEGIES, retention: RETENTIONS, flow_control: FLOWS };
  let states = 0, bad = [];
  const legalHere = cfg => {
    const out = [];
    for (const s of Object.keys(STRATEGIES)) for (const r of Object.keys(RETENTIONS)) for (const f of Object.keys(FLOWS))
      if (checkComposition({ ...cfg, sampling: s, retention: r, flow_control: f }) === null) out.push({ sampling: s, retention: r, flow_control: f });
    return out;
  };
  const key = c => `${c.sampling}|${c.retention}|${c.flow_control}`;
  const reachable = start => {                      // BFS over single enabled clicks
    const seen = new Set([key(start)]), queue = [start];
    while (queue.length) {
      const cfg = queue.shift(), disabled = disabledOptions(cfg);
      for (const knob of Object.keys(FAMILIES))
        for (const name of Object.keys(FAMILIES[knob]))
          if (!disabled[knob].includes(name)) {
            const next = uiSelect(cfg, knob, name);
            if (!seen.has(key(next))) { seen.add(key(next)); queue.push(next); }
          }
    }
    return seen;
  };
  for (const [pname, preset] of Object.entries(PRESETS)) {
    for (const granularity of ["slot", "window"]) for (const learner_read of ["zero_copy", "copy_out"]) {
      const start = uiSelect({ ...PARAM_DEFAULTS, ...preset, learner_read }, "granularity", granularity);
      const seen = reachable(start), legal = legalHere(start);
      for (const t of legal) if (!seen.has(key(t))) bad.push(`${pname}/${granularity}/${learner_read}: ${key(t)} unreachable`);
      for (const retention of Object.keys(RETENTIONS)) for (const flow_control of Object.keys(FLOWS)) {
        const cfg = uiSelect(uiSelect(start, "retention", retention), "flow_control", flow_control);
        states++;
        const disabled = disabledOptions(cfg);
        for (const knob of Object.keys(FAMILIES)) {
          if (disabled[knob].includes(cfg[knob])) bad.push(`${key(cfg)}: current ${knob} disabled`);
          for (const name of Object.keys(FAMILIES[knob])) {
            if (name === cfg[knob]) continue;
            const completable = legal.some(t => t[knob] === name);
            if (completable === disabled[knob].includes(name)) bad.push(`${key(cfg)}: ${knob}=${name} disabled≠uncompletable`);
          }
        }
      }
    }
  }
  check("UI greying: current never disabled, disabled ⇔ no legal completion, every legal composition reachable",
        bad.length === 0, `${states} states${bad.length ? "; " + bad.slice(0, 3).join(" | ") : ""}`);
}
// Law 28 — vanilla PPO FIFO with zero_copy excludes window samplers,
// KeepUntilStale and MinFreshFraction. Other incompatible choices can be
// completed by changing a partner and remain selectable with their reason.
{
  const cfg = { ...PARAM_DEFAULTS, ...PRESETS["PPO FIFO baseline (illustrative timing)"], learner_read: "zero_copy",
                sampling_params: {}, retention_params: {}, flow_control_params: {} };
  const d = disabledOptions(cfg), r = optionReasons(cfg), sorted = a => [...a].sort().join(",");
  const refused = knob => sorted(Object.keys(r[knob]).filter(n => r[knob][n]));
  const greyOk = sorted(d.sampling) === "PrioritizedWindows,UniformWindows" && sorted(d.retention) === "KeepUntilStale"
    && sorted(d.flow_control) === "MinFreshFraction";
  const reasonOk = refused("sampling") === sorted(Object.keys(STRATEGIES).filter(n => n !== "OldestFirst"))
    && refused("retention") === "KeepKUses,KeepUntilStale,RecycleOldest" && refused("flow_control") === "MinFreshFraction";
  check("FIFO preset: only uncompletable options greyed; dex-rl's refusals carry reasons",
        checkComposition(cfg) === null && greyOk && reasonOk,
        `greyed sampling=[${d.sampling}] retention=[${d.retention}] flow=[${d.flow_control}]; refused sampling=[${refused("sampling")}]`);
}

// Law 29 — RecycleOldest × copy_out is the classic ring: the cursor overwrites
// its block read or not, so a writer waits at most one copy and the unread
// data it sacrifices shows in discarded_unread; under zero_copy the natural
// variant never evicts unread data (discarded 0) and writers wait for reads.
{
  const slow = { ...WINDOWS, rollout_gpus: 3, envs_per_rollout: 4096, capacity_slots: 4096 * 4, fill_ticks: 10,
                 update_ticks: 80, batch_size: 4096, copy_ticks: 2 };
  const ring = makeSim(slow).run(4000).stats();
  const natural = makeSim({ ...slow, learner_read: "zero_copy" }).run(4000).stats();
  check("copy_out ring sacrifices unread, never waits on a read; zero_copy natural waits, loses nothing",
        ring.discarded > 0 && natural.discarded === 0 && ring.workerBlocked < natural.workerBlocked,
        `ring discarded=${ring.discarded} blocked=${ring.workerBlocked.toFixed(2)} | natural discarded=${natural.discarded} blocked=${natural.workerBlocked.toFixed(2)}`);
}

// Law 31 — the config spelling shown for a plugin is the call form dex-rl parses.
check("call form spelling", callForm("ReplayRatio", { target: 1.0, tolerance_rounds: 1 }) === "ReplayRatio(target=1, tolerance_rounds=1)"
      && callForm("RecycleOldest", {}) === "RecycleOldest", callForm("ReplayRatio", { target: 1.0, tolerance_rounds: 1 }));

// Law 32 — ReplayRatio seeds at cold start and then keeps BOTH sides moving:
// with tolerance_rounds=1 and target > 1 the ratio gate alone refuses the
// first claim forever, and after seeding the two gates must overlap in steady
// state — the writer gates on CURRENT debt (inserted·target − trained ≤ slack),
// the learner on its post-draw debt; a wedge shows as updates stalling in the
// second half of the run. Rule (g): target > 1 over FreeAfterUse can never be
// met by a read-once consumer and is refused at composition.
{
  const bad = [];
  for (const target of [1, 2, 3, 5]) {
    const s = makeSim({ ...LOCAL11, sampling: "LeastTrainedFirst", retention: "RecycleOldest", flow_control: "ReplayRatio",
      flow_control_params: { target, tolerance_rounds: 1 }, envs_per_rollout: 8192, capacity_slots: 81920,
      learner_batch_slots: 8192, rollout_horizon: 16 });
    const half = s.run(3000).learner.updates, st = s.run(3000).stats();
    if (!(half > 0 && st.updates > half * 1.5 && Math.abs(st.utd - target) < 0.25 * target))
      bad.push(`target=${target}: updates ${half}→${st.updates} utd=${st.utd.toFixed(2)}`);
  }
  check("ReplayRatio seeds at cold start, never wedges, pins UTD ≈ target for target 1,2,3,5", bad.length === 0, bad.join(" | ") || "all converge");
  const g = throws({ ...LOCAL11, flow_control: "ReplayRatio", flow_control_params: { target: 2, tolerance_rounds: 1 } });
  check("rule (g): ReplayRatio target > 1 over FreeAfterUse refused naming the fix", /target 1.0 or a retaining retention/.test(g), String(g).slice(0, 100));
  const ok = throws({ ...LOCAL11, flow_control: "ReplayRatio", flow_control_params: { target: 1, tolerance_rounds: 1 } });
  check("rule (g): target 1.0 over FreeAfterUse stays legal", ok === false, String(ok));
}

// Law 33 — rule (h): a window learner never consumes, so a retention that
// frees only at consume (KeepKUses, KeepUntilStale) would silently act as
// RecycleOldest under it; refused, while RecycleOldest stays legal.
{
  const h = throws({ ...LOCAL11, ...WINDOWS, retention: "KeepKUses", retention_params: { k: 2 } });
  check("rule (h): KeepKUses under a window learner refused", /frees_at_consume/.test(h) && /RecycleOldest/.test(h), String(h).slice(0, 90));
  check("rule (h): RecycleOldest under a window learner legal", throws({ ...LOCAL11, ...WINDOWS }) === false, "");
}

// Law 34 — ReplayRatio refuses a draw larger than two slacks at the first
// draw (writer and learner could block at once = wedge), naming the knobs.
{
  const big = { ...LOCAL11, sampling: "LeastTrainedFirst", retention: "RecycleOldest", flow_control: "ReplayRatio",
                flow_control_params: { target: 1, tolerance_rounds: 1 }, envs_per_rollout: 4096, capacity_slots: 4096 * 8,
                learner_batch_slots: 4096 * 3, rollout_horizon: 16 };
  let err = null;
  try { makeSim(big).run(2000); } catch (e) { err = e.message; }
  check("ReplayRatio fails loud on a draw > 2 slacks", /cannot admit a draw/.test(err) && /tolerance_rounds/.test(err), String(err).slice(0, 80));
  const ok = { ...big, flow_control_params: { target: 1, tolerance_rounds: 2 } };
  check("…and admits it once tolerance covers two draws", throws(ok) === false && makeSim(ok).run(2000).stats().updates > 0, "");
}

// Law 35 — claim_locality: a lone colocated writer under `require` never
// leaves its shard (the other shard stays EMPTY, so the lockstep learner never
// reads and the writer waits); under `prefer` it falls through once its shard
// is full and the learner steps.
{
  const two = { ...LOCAL11, learner_gpus: 2, capacity_slots: 4096 * 4, learner_batch_slots: 4096 };
  const held = makeSim(two).run(400).stats();
  const fell = makeSim({ ...two, claim_locality: "prefer" }).run(400).stats();
  check("require: the writer touches only its own shard and waits", held.blocksTouched === 2 && held.updates === 0,
        `touched=${held.blocksTouched} updates=${held.updates}`);
  check("prefer: the writer falls through and the learner steps", fell.blocksTouched === 4 && fell.updates > 0,
        `touched=${fell.blocksTouched} updates=${fell.updates}`);
  check("claim_locality is validated", /claim_locality/.test(throws({ ...two, claim_locality: "sometimes" })), "");
}

require("./window_modes.test.cjs");

console.log(`\n${laws} laws, ${failures} failed`);
process.exit(failures ? 1 : 0);

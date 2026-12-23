> Current playback: dex-rl owns standalone `scripts/play.py`. Dex-scale’s
> `runners/eval_policy.py` retains remote evaluation/recording and delegates policy
> inference and evaluation to dex-rl. Sections 1–10 below retain the original
> investigation and proposals, including interfaces and commands that were never
> shipped or have since changed; they are not current setup instructions.
> Use [policy playback](tutorials/03_playing_policies.md),
> [the dashboard guide](tutorials/11_dashboards.md) and the
> [CLI reference](cli_reference.md) for current operations. Sections 11–13 record
> the later recorder/player implementation and its dated validation limits.

Checkpoint playback now restores DexScale's saved task identity for a selected task:
`extra_state.task_slots` supplies its slot, and the resolved policy observation spec
supplies the reserved width. This applies to both evaluation and recorder playback;
missing metadata fails before environment construction. Automatic scheduling across
all tasks remains separate.

# Evaluation service and dashboard tab — design and prototype

Status: prototype, 2026-09-24. CPU tests green; not yet run on a
worker with Isaac Sim. Sections marked **unverified** need a GPU pass.

## 1. What exists today (investigation)

**dex-rl** has a complete evaluation block: `EvaluationRunner` (`dex_rl/utils/evaluation.py`)
steps a `PolicyRuntime` deterministically (mean/mode action, `policy.eval()`, normalizers
frozen, `torch.no_grad()`), accumulates episode returns/lengths and every scalar step-info
key, and returns an `EvaluationResult`. `EvaluationConfig` (`dex_rl/config.py`) schedules it
inside `default_train_loop` in episode-length units, with an `EvaluationObserver` protocol
and a video *config* (`observations` / `viewport`) but no video implementation: "host
projects own construction and rendering".

Why that block is inefficient as wired in dex-rl's own trainer:

| Cost | Evidence |
|---|---|
| Synchronous and learner-blocking | `training.py:247` runs it between `algo.update()` and logging; no overlap |
| +50 % environment steps at defaults | `frequency_episodes=2.0`, `duration_episodes=1.0`: one eval episode per two training episodes, all non-learning, on *all* training envs and *every* rank |
| Two full vector-env resets per eval | `evaluation.py:145` and `collectors/local.py:306` (collector reset afterward) |
| Training statistics destroyed | collector reset NaNs `mean_episode_reward/length`; pending rollouts discarded |
| Per-step host syncs | `finished.any()`, boolean-mask indexing, `float(...)` for every info key every step, `.tolist()` |
| Chatty reduction | ~5 scalar all-reduces + `all_gather_object` + 2 all-reduces per info key |
| Measures a moving target | reuses the training env, consumes its RNG and advances ADR/curriculum (documented limitation; "separate eval env deferred") |
| Step-bounded, never episode-bounded | `Eval/Env/ep_rew_mean` can be absent; `EarlyStopMonitor` then raises |

**dex-scale** never wires that block: the dex-scale learner has no environment, its loop is
its own (`agents/dex_rl/learner.py:366`), and `evaluation.*` in a YAML is silently ignored.
At the time of this design, standalone playback was the only shipped evaluation path. There was no
video capture anywhere; `WandbConfig.video_log/video_freq/video_resolution` are dead
fields. The dashboard has a "Coming Soon" *Isaac Arena Evaluation* tab and a per-job
"Policy Preview" placeholder. Telemetry reaches the dashboard through one file per run,
`metrics.json`, read by `/server/state`.

**Isaac Lab 3** replaced gym `RecordVideo` with a native step-driven recorder:
`VideoRecorderCfg` on `env_cfg.video_recorders`, stepped by `DirectRLEnv.step`, mp4 via
moviepy (installed). Sources: `visualizer:kit`, `visualizer:newton`, `sensor:NAME[:rgb|depth]`.

## 2. Decisions

### One evaluator per experiment, not per node

Every DDP rank holds identical weights and only rank 0 writes checkpoints. A per-node
evaluator would repeat the same measurement, occupy one worker per node, and (if it
attached to live IPC) add one connection per node to each learner's shutdown drain.
Node rank 0's orchestrator owns the schedule and places the evaluator on one idle worker,
preferring a GPU that hosts no learner rank. On-demand evaluations can target any server
that holds the run's checkpoints (today: rank 0's node).

Per-task evaluation in multi-task runs stays a follow-up: the evaluator takes one task;
`MultiTaskOrchestrator` would submit one evaluator per task.

### Policy source: newest periodic checkpoint, never live IPC

`SharedPolicy(is_owner=False)` increments the owner's connection count (5 s stall on
learner `close()` if a client lingers), and in frozen mode a reader holding `read_guard`
skips or delays publishes (`Perf/frozen_publish_skips`). A checkpoint-sourced evaluator is
invisible to training. Freshness is bounded by `save_interval`, which is the right cadence
for a metric that costs minutes anyway. The evaluator reads `nn/last_*.pth` by mtime;
`final_checkpoint.txt` exists only after completion.

### Run on a rollout worker with dex-rl's runner, no replay writes

`runners/eval_policy.py` is a worker script in the shape of `runners/rollout.py`: argv is
injected via `sys.argv`, all top-level imports precede `main`, no Isaac Lab import at module
scope, and `dex_worker` (the injected `ScriptExecutor`) supplies `simulation_app`. It reuses
`resolve_checkpoint`/`load_run_config` (the checkpoint's recorded `dex_rl_exp.yaml`,
including `task_overrides`, so the engine matches training), `create_isaac_env`,
`PolicyPlayer` and `EvaluationRunner.run(num_episodes=...)` — episode-bounded, which the
in-learner schedule never uses. The `DexRLRollout` write path is not touched: adding an
"eval mode" to `fill_buffer` would thread a null storage through claim/complete/heartbeat
code for no gain.

### Video: Isaac Lab's recorder, attached after construction

`_attach_video_recorder` appends a `VideoRecorder(VideoRecorderCfg(source, output_dir,
video_length, video_interval=0, prefix=record_id), env)` to `env.video_recorders`, the list
`DirectRLEnv` steps and closes. This needs no dex-rl change and no env-cfg mutation. Clips
land in `<run_dir>/eval/clips/<record_id>_0000.mp4`.

Capability: Kit viewport and scene sensors need workers started with
`dex_scale serve --enable_cameras` (`kit_cameras_enabled` in discovery); `visualizer:newton`
does not. `choose_worker` enforces this for the requested video source and the submit
fails loud when no worker qualifies. It does not inspect the saved renderer in
`dex_rl_exp.yaml`: an inherited RTX or custom Kit camera preset still requires a
camera-capable worker when no video is requested. Start all eligible evaluation
workers with `serve --enable_cameras`, or pin `evaluation.gpu` / `eval run --gpu`
to a GPU whose eligible idle workers all have that capability. The Policy Player's
recorder worker must also have that startup capability for such saved presets.
**Unverified:** on a headless persistent worker there is no Kit visualizer unless the slot
was started with `--viz kit`; `visualizer:kit` may need `KitVisualizerCfg(headless=True)`
injected into `env_cfg.sim.visualizer_cfgs` before `gym.make`, which would justify a small
dex-rl companion (`create_isaac_env(env_cfg_transform=...)`). Sensor sources on
camera tasks (Dextrah stereo) need nothing extra.

### Result contract: `eval/eval.json`, not `metrics.json`

`metrics.json` has one writer (learner rank 0) that clobbers the file each iteration.
Evaluations append under `fcntl` lock to `<run_dir>/eval/eval.json` (`utils/eval_records.py`,
schema v1: `records[]` of `EvalRecord`). `eval_summary()` gives `/server/state` and
`/server/orchestrator_history` a compact `{count, latest, history[], clips[], success_key}`.
Failed evaluations write a `status="error"` record with the exception, so the dashboard
shows the failure instead of silence.

### W&B: the evaluator logs into the training run

`wandb_url.txt` (written by learner rank 0) gives entity/project/run id;
`wandb.init(id=..., resume="allow")` from the evaluator process logs `Eval/Env/ep_rew_mean`,
`Eval/Env/ep_len_mean`, `Eval/Info/<key>`, `Eval/Perf/fps`, `Eval/episodes` keyed by
`update` (the checkpoint's iteration, so charts align with training rows) plus
`Eval/Video/<clip>`. The key vocabulary is dex-rl's, so a run that uses the in-learner block
elsewhere charts identically. This also works for finished runs (no learner alive), which
learner-side ingestion of records would not. **Unverified:** concurrent writers to one W&B
run are supported with a custom step metric but W&B warns about internal step order; if
that proves noisy, fall back to a sibling run in the same `group`.

### Metric contract

dex-rl computes no success rate; `Eval/Info/<key>` is whatever the env reports.
`success_key` names the step-info key surfaced as the headline (`in_success_region` for
Dextrah, matching `dex_scale policy`'s capability headline). Without it the headline is mean
return. Multi-metric envs stay generic in `info_means`.

## 3. Wiring (prototype)

```
ExperimentConfig.evaluation: EvaluationConfig      cluster/config.py
  └─ build_evaluation_json() → --evaluation <json>  cluster/commands/launch.py
      └─ runners/{single,multi}_task_orchestrator.py --evaluation
          └─ BaseOrchestrator(evaluation_json=)      rank 0 only
              ├─ EvaluationManager(settings, run_dir, task, agent, learner_gpus, …)
              │    poll() from _monitor_loop every health_check_interval
              │    ├─ find_latest_checkpoint(run_dir)  new path? seen += 1
              │    ├─ seen % every_checkpoints == 0 and no in-flight eval
              │    ├─ choose_worker(discover_sim_workers())  idle, gpu pin, cameras, non-learner GPU
              │    └─ submit_eval_script(worker, build_eval_args(...))  POST /submit or queue dir
              └─ orchestrator.json["evaluation"] = manager.state()

runners/eval_policy.py (on the worker)
  resolve_checkpoint → load_run_config → create_isaac_env → [VideoRecorder] → PolicyPlayer
  → EvaluationRunner.run(num_episodes) → EvalRecord → wandb (optional) → eval/eval.json
  → release_environment (persistent worker) | env.close (standalone)

On demand
  dex_scale eval run --experiment_name X [--num_episodes --video_source --gpu --success_key …]
  POST /experiments/<name>/eval {overrides}            dex_server/http_api.py
  dashboard ▶ Evaluate now → /api/run_eval → DexScaleClient.run_evaluation
  all three → evaluation_manager.submit_for_experiment(orchestrator.json)

Read side
  /server/state active_jobs[].evaluation, /server/orchestrator_history entries[].evaluation
  GET /experiments/<run>/eval/clips/<file>              mp4
  dashboard /api/evaluations (coalesced by run_name, 15 s TTL), /api/eval_clip proxy
  dex_scale eval status
```

## 4. Dashboard: the Evaluation tab

Replaces the placeholder tab. One card per evaluated run (active or finished), newest
evaluation first:

- Header: experiment, run name, task, *Training* / *Finished* badge.
- Four tiles: headline (success rate when `success_key` is set, else return), mean return,
  evaluated iteration, episodes.
- Sparkline of the headline metric over all evaluations of the run.
- Tags: evaluation count, envs, wall time, age, "in W&B" flag, W&B run link, up to six other
  `Eval/Info/*` means, checkpoint name, servers.
- Error box when the latest evaluation failed.
- Clip gallery (`<video controls muted loop>`) streamed through the dashboard from the
  owning server.
- *▶ Evaluate now* opens a modal (episodes, envs, video source, success key, GPU) that posts
  to the owning server.

The Jobs tab's *Policy Preview* section now renders the latest evaluation headline,
sparkline and the two newest clips for the job, and each job card has *▶ Evaluate now*.
The Home tab is unchanged.

## 5. Efficiency versus the in-learner block

| | dex-rl in-learner block | dex-scale service |
|---|---|---|
| Learner GPU time | blocks every update it fires | zero |
| Extra env steps on training envs | +50 % at defaults | zero (own envs on a spare worker) |
| Training statistics | reset each eval | untouched |
| Env distribution | training distribution, RNG consumed | held-out settings possible via `env.*` overrides and seed |
| Cadence | rollout-boundary quantized | per checkpoint |
| Bound | steps | episodes |
| DDP | every rank evaluates, ~30 collectives | one process, no collectives |
| Cost | learner wall clock | one idle worker for minutes per checkpoint |

Remaining cost inside `EvaluationRunner` (per-step syncs, per-key `float()`) is dex-rl's to
trim; at 64 envs for tens of episodes on a spare worker it does not gate training.

## 6. Configuration examples

```python
ExperimentConfig(
    ...,
    learner="dex_rl_ppo",
    rollout="dex_rl_ppo",
    evaluation=EvaluationConfig(
        every_checkpoints=2,          # every 2nd save_interval
        num_envs=64, num_episodes=64,
        video_source="sensor:tiled_camera:rgb",   # or "visualizer:kit" / None
        success_key="in_success_region",
    ),
)
```

```
dex_scale eval run --experiment_name ka_lift --num_episodes 32 --video_source visualizer:newton
dex_scale eval status --experiment_name ka_lift
```

## 7. Gaps and follow-ups

1. **GPU validation** of `eval_policy.py` on a persistent worker (adopt `dex_worker`,
   `release_environment`, recorder attach, W&B attach) and standalone.
2. **Headless Kit visualizer injection** for `visualizer:kit` on workers started without
   `--viz` (see §2); decide on a dex-rl `create_isaac_env(env_cfg_transform=)` seam.
3. **Refuse `evaluation.enabled=true` in dex-scale task args**: the learner ignores it today;
   fail loud pointing at `ExperimentConfig.evaluation`.
4. **Multi-task**: one evaluator per task; `per_task_args` for the eval env.
5. **Held-out evaluation settings**: `EvaluationConfig.env_overrides` (list of `env.*`
   tokens) and a fixed seed, which the in-learner block cannot offer.
6. **Clip retention**: `keep_last_n_clips` / prune old records; clips are small but unbounded.
7. **rl_games**: use the framework’s native player for standalone playback; remote
   evaluation support would require a separate integration.
8. **Dashboard**: Home-tab alert when the latest evaluation errored or the headline dropped;
   compare two runs' sparklines; ADR-aware headline (capability = ADR × SR).
9. `WandbConfig.video_log/video_freq/video_resolution` are dead and should be removed in
   favour of `EvaluationConfig` (pre-release, no shim).

## 8. Plan: one collector-side evaluation code path in dex-rl (decided 2026-09-24)

Evaluation belongs conceptually on the rollout/collector side in
dex-rl too, and dex-rl local training and dex-scale must hit the same code path. The
prototype above proves the topology; this section is the refactor that makes the
implementation dex-rl's and leaves dex-scale with placement and transport only.

### Target shape (dex-rl, `dex_rl/evaluation/`)

- **`PolicySource`**: `LivePolicy(module)` (local runner: `unwrap_ddp(algo.policy)`) or
  `CheckpointPolicy(path, run_cfg)` (dex-scale worker: `Algorithm.load_policy`). Both
  yield a `PolicyRuntime`; everything downstream is identical.
- **`PolicyEvaluator`**: owns a *separate* evaluation `VecEnv` built with
  `create_isaac_env` from `EvaluationEnvConfig` (`num_envs`, `seed`, `env_overrides` for
  held-out settings), the `EvaluationRunner`, and clip capture via
  `attach_video_recorder(env, source, length, prefix)` (Isaac Lab native recorder;
  moves from dex-scale's `eval_policy.py` into `dex_rl/utils/env.py`).
  `evaluate(source, *, update) -> EvaluationReport`.
- **`EvaluationReport`**: `Eval/*` metrics (today's `run_periodic_evaluation` vocabulary),
  episode stats, `info_means`, clip paths, policy identity (`update`, checkpoint), elapsed.
  One reduction helper for DDP hosts; single-process hosts skip it.
- **`EvaluationSink`** protocol `publish(report)`: dex-rl ships `LoggerSink` (merges
  `Eval/*` into the run's logger at `update`, `wandb.Video` for clips through the existing
  `WandbLogger`). Replaces the `EvaluationObserver` video protocol and the host
  `recorder_type` dotted path (pre-release: removed, not shimmed).
- **Schedule**: `EvaluationConfig` gains `every_checkpoints` beside `frequency_episodes`;
  the trigger point in `default_train_loop` moves to *after* `ckpt_mgr.step` so both hosts
  key evaluations to checkpoints. Rank 0 runs the evaluator; the evaluation env is rank-0
  owned, so the per-info-key all-reduce chatter disappears.
- **Video config**: `EvaluationVideoConfig` becomes Isaac Lab's vocabulary — `source`
  (`visualizer:kit`, `visualizer:newton`, `sensor:NAME[:rgb|depth]`), `video_length`,
  `num_clips`, `upload_to_wandb`. Observation-tensor videos are `sensor:` sources.

### What each host does

| | dex-rl local runner | dex-scale |
|---|---|---|
| Collector side | `LocalCollector` process; evaluator beside it, called from the train loop | rollout worker; `runners/eval_policy.py` is a ~40-line script: parse argv → `PolicyEvaluator.from_run_config(...).evaluate(CheckpointPolicy(...))` → sinks |
| Policy source | `LivePolicy` | `CheckpointPolicy` |
| Sinks | `LoggerSink` | `LoggerSink` (attached to the training W&B run) + `EvalRecordSink` (`eval/eval.json`, host transport only) |
| Cadence | train loop, after checkpoint step | `EvaluationManager` watching `nn/last_*.pth` |
| Placement | same process, rank 0 | idle worker, non-learner GPU, camera capability |

### One source of truth for the knobs

The dex-rl YAML `evaluation:` block is the config (like `algo_cfg`); dex-scale stops
mirroring its fields. `dex_scale launch` resolves it with `EvaluationConfig.from_dict`
(the config class is already available at launch) and forwards it; `ExperimentConfig`
keeps only placement (`evaluation_gpu`, in-flight timeout). `task_args["evaluation.*"]`
overrides work unchanged. The dex-scale learner still never runs the block: with the
trigger on the collector side, `evaluation.enabled` on dex-scale means "the orchestrator
schedules it", not "the learner blocks".

### Proof test

A toy `VecEnv` + toy policy in dex-rl's tests produces an `EvaluationReport` through
`PolicyEvaluator`. dex-scale's test runs `eval_policy.main` against the same toy pair with
a fake `dex_worker` and asserts the record is a pure mapping of that report — no
evaluation logic in dex-scale to test.

### Landing order

1. dex-rl MR: `dex_rl/evaluation/` (`PolicySource`, `PolicyEvaluator`, `EvaluationReport`,
   `EvaluationSink`, `LoggerSink`), `attach_video_recorder`, `EvaluationEnvConfig`,
   `every_checkpoints`, Isaac Lab video vocabulary; `run_sync_training` builds a separate
   eval env and calls the evaluator after the checkpoint step (drops training-env reuse,
   collector reset and RNG consumption); remove `EvaluationObserver` video hooks.
2. dex-scale MR (after the dex-rl pin advances): `eval_policy.py`
   collapses onto `PolicyEvaluator`; delete `_attach_video_recorder`, `eval_metrics`,
   `_log_wandb`; `EvaluationSettings` becomes placement + a pass-through of the dex-rl
   block; `EvaluationManager`, `eval_records`, server routes, dashboard and CLI stay.
3. Later, in dex-rl: trim `EvaluationRunner`'s per-step host syncs (benefits both hosts).

## 9. Review of the merged dex-rl evaluation block (ba43116a, 3d8845e7)

This component-by-component review identifies gaps in the merged block and feeds
the §8 refactor. Pre-release: replace, do not shim.

### Evidence it was premature

- No shipped YAML enables it; `scripts/train.py` passes no observer, so `evaluation.video`
  can never record in-repo. ~150 lines of validated video config have no implementation.
- Step-bounded segments (`duration_episodes` on the shared training env) can finish with
  zero completed episodes; `Eval/Env/ep_rew_mean` is then absent and `EarlyStopMonitor`
  raises `KeyError`.
- It reuses `collector.env`: two full vector resets per segment, collector statistics
  NaN'd, pending rollouts discarded, RNG and ADR state advanced by the measurement.
- Every rank evaluates its own shard and the reduction issues two collectives per info
  key plus an `all_gather_object`; a key seen on one rank only raises.
- `EvaluationRunner` calls `runtime.reset()` without `preserve_state_addresses`, so the
  capture-safety `PolicyRuntime` provides is bypassed on the eval path.
- `ResolvedEvaluationSchedule` (`count_through`, `_periodic_at_epoch`, exact-integer
  step mapping) exists mainly so resume accounting matches a horizon-quantized cadence;
  a worker-side host cannot express epochs at all.

### Keep

| Component | Why |
|---|---|
| `EvaluationRunner.run(num_episodes, max_env_steps, should_continue)` | Clean, host-agnostic inner loop; touches no buffer/optimizer. Keep the API, fix internals (below). |
| `PolicyRuntime` + `evaluation_mode()` | The one inference contract (clips, deterministic action, exact mode restore). |
| `PolicyPlayer` via `algo_cls.load_policy` | Registry dispatch works for PPO/DAgger/SFZ; it is the `CheckpointPolicy` source. |
| `Eval/*` vocabulary | Already what dashboards and W&B panels key on. |
| `EarlyStopMonitor` | Gate, window gain, reduced vote, checkpointed state are sound; feed it from `EvaluationReport`. |
| `dex_rl_cfg` materializing the default block on the first `evaluation.*` override | Correct override ergonomics. |

### Change

1. **Trigger unit.** `frequency_episodes` / `duration_episodes` / `early_episodes` →
   `every_checkpoints` (+ optional `early_checkpoints`) and `num_episodes`. Checkpoints are
   the one event both hosts share; episode-bounded runs cannot produce an empty result;
   `save_interval` already sets the early cadence. `ResolvedEvaluationSchedule` is deleted.
2. **Separate evaluation env.** `EvaluationEnvConfig(num_envs, seed, env_overrides)` built
   by `PolicyEvaluator`; no `collector.reset()`, no RNG/ADR contamination, held-out settings
   become possible, episodes are no longer phase-locked to one reset.
3. **Rank 0 evaluates.** The evaluation env is rank-0 owned; delete the per-key reduction
   in `run_periodic_evaluation`. If early stop needs the values on every rank, broadcast the
   small report dict once.
4. **Video config → Isaac Lab vocabulary.** `EvaluationVideoConfig(source, video_length,
   num_clips, upload_to_wandb)`; drop `type`, `recorder_type` (host dotted path contradicts
   "same code path"), `modality_priority`, `image_keys`, `reward_component_keys`, and the
   `viewport` eye/lookat/resolution block until a caller needs camera placement (it belongs
   on the visualizer cfg anyway). Observation videos are `sensor:` sources.
5. **`EvaluationObserver` → `EvaluationSink.publish(report)`.** The per-step
   `after_env_step` hook exists for a frame grabber Isaac Lab now does natively; removing it
   also removes the per-step `episode_return.clone()` + `dict(tracked_sums)` allocations.
   Standalone play keeps a plain progress-print callback.
6. **Camera capability derivation.** `launch.evaluation_requires_viewport(run_cfg)` →
   `needs_kit_cameras(source)` in dex-rl, shared by the launcher and dex-scale's worker
   choice (today duplicated as `video_source_needs_kit`).
7. **Episode-level success.** `_accumulate_step_info` averages per step across envs, so
   `Eval/Info/in_success_region` is a step fraction. Add `episode_keys`: value at the
   finished step, averaged per completed episode, reported as `Eval/Episode/<key>`; keep
   step means for continuous signals. The dashboard headline reads the episode metric.
8. **Runner internals.** One `finished.any()` per step; accumulate info sums on-device and
   read once at the end (today one `float()` sync per key per step); `.tolist()` only when
   episodes finish; capture-safe resets via `preserve_state_addresses` when the host asks.

### Remove

`ResolvedEvaluationSchedule` and `TrainingRunConfig._evaluation_schedule`,
`run_periodic_evaluation`'s distributed reduction, `EvaluationObserver`,
`EvaluationObservationVideoConfig`, `EvaluationViewportVideoConfig`,
`evaluation_requires_viewport`, `EvaluationProgress.tracked_episode_sums` per-step copy,
`Eval/duration_episodes` and `Eval/env_steps_per_env` (→ `Eval/episodes`, `Eval/env_steps`).

### Tests

`tests/test_periodic_evaluation.py` (24 tests) mostly pins the schedule arithmetic and
the observer protocol; rewrite around `PolicyEvaluator` with a toy `VecEnv`/policy pair
(the §8 proof test). Keep the early-stop tests, retargeted at `EvaluationReport` input.
Update `configs/README.md:146-210` and the three AGENTS.md paragraphs.

## 10. Where should evaluation run? Full option study (2026-09-30)

### Facts that constrain the answer

| Fact | Evidence | Consequence |
|---|---|---|
| One simulation per process | `SimulationContext` is a singleton; `DirectRLEnv`/`ManagerBasedEnv` raise if a context already exists | A "second env for recording" is always a second Isaac Sim process, i.e. a worker slot |
| Idle persistent worker ≈ 300 MB GPU | `nvidia-smi` on the pool (262–324 MB per idle worker) | A dedicated 1–8-env recorder slot is cheap in memory; the cost is a Kit process and its startup |
| Pool supports several workers per GPU | `serve --gpus 0:2 1:1`, `desired_count` per pool, `GPU:IDX` slot vocabulary for `--viz`/presets | Roles can be assigned per slot without new infrastructure |
| ADR advances on mean success | Dextrah `ADRParameterNode._check_and_advance_adr`: `in_success_region.mean() > success_for_adr` after `min_steps_for_dr_change`, synced across GPUs | A deterministic policy evaluated on the training env pushes the curriculum |
| ADR can be pinned | `start_at_max_adr` / distillation students freeze the level | An env-side `evaluation_context()` (freeze, optionally pin a level) is a small change, not a new mechanism |
| Step fraction ≠ success rate | `play.py --track` reports per-step fraction, 3–4× under the episode SR under truncation | Evaluation must aggregate at episode end at a fixed tolerance |
| Statistics need episodes | 95 % CI on SR at p = 0.5: n = 64 → ±12 pts, 256 → ±6, 1024 → ±3 | A 1-env recorder cannot produce statistics; a 4096-env collector produces thousands per episode length |
| Rendering costs the collector | Kit viewport / RTX per step is ms-scale; state-only collectors are started without cameras | Video on a training collector either slows every step or is impossible; camera tasks already render their sensors |
| Third evaluator in the ecosystem | `src/dextrah/newton/policy_wedge/evaluation_runner.py` (48 envs, 3000 steps, ADR 0, own report schema) | Pressure for one dex-rl-owned evaluator with pluggable report validators |

### Candidate architectures

**A. Designated collector pauses.** One collector (rollout_idx 0 on rank 0) pauses between
horizons, snapshots the policy, evaluates N episodes on its own env, resumes. dex-rl local
runner does exactly this.

**B. Dedicated evaluation worker.** A worker slot with its own N-env instance, fed by
checkpoint or live policy; the §2–§3 prototype.

**C. Dedicated recorder slot.** A worker slot with 1–8 envs, started with cameras or a
visualizer, attached to the policy like a collector (persistent client, one attach), running
deterministic episodes and recording clips continuously or on cadence. No statistics.

**D. Deterministic slice.** A fraction of each collector's envs act deterministically and
their rows are excluded from training. Continuous `Eval/*` without pausing.

**E. Learner-side.** The merged dex-rl block. Impossible in dex-scale (learner has no env).

**F. Post-hoc batch.** Standalone checkpoint evaluation jobs (paper protocol, policy library).

### Decision matrix

| Criterion | A pause | B eval worker | C recorder | D slice | F post-hoc |
|---|---|---|---|---|---|
| Extra GPU memory | policy snapshot only | full env (GBs) | ~0.3–1 GB | none | separate job |
| Training throughput | one collector idle ~30–60 s per eval | none | none | −slice % forever | none |
| Statistics (episodes/eval) | thousands | hundreds–thousands | none | continuous | any |
| Distribution measured | training (ADR level), or pinned via env hook | any: held-out, fixed ADR | n/a | training | any |
| Contaminates ADR/RNG | yes unless env hook | no | its own env only | yes | no |
| Video | only on camera tasks / camera-started collectors; slows collector | if slot has cameras | yes, by design, no impact on training | no | yes |
| Freshness | live version N | checkpoint (save_interval) or live | live version N | live | old |
| dex-rl local parity | identical | needs a second process dex-rl has not got | same | replay-layout change in dex-rl | same script |
| Complexity | pause/resume protocol | placement + scheduler (built) | new agent role, slot role | replay/sampler masking | exists |
| On demand | request file at horizon boundary | submit (built) | request or always-on | n/a | CLI |

### Why not D

Excluding rows breaks the claim geometry (`envs_per_rollout` wide blocks) or needs a row
mask through dex-rl's retention and samplers; it also contaminates ADR permanently and
costs throughput on every horizon. Off-policy algorithms could ingest the rows, on-policy
PPO cannot. Park it.

### Recommendation: layered, one code path

1. **Statistics = A.** The designated collector pauses and evaluates on its own env with
   dex-rl's `PolicyEvaluator`. Thousands of episodes per segment, live policy version, zero
   extra memory, identical to the dex-rl local runner. Requires the env hook
   `evaluation_context(pin_level=...)` in dex-rl's `TrainingEnv` (Dextrah implements it on
   the ADR node; envs without curriculum return a no-op) so evaluation neither advances the
   curriculum nor, when pinned, moves with it — comparable curves over the run.
2. **Video = C.** An optional recorder slot per experiment (`NodeConfig.recorder_slot =
   "GPU:IDX"`, started with `--enable_cameras` or `--viz kit`), a `RecorderAgent` sharing
   `Rollout`'s env/policy plumbing with a deterministic no-storage loop and Isaac
   Lab's recorder attached. It is a persistent policy client like a collector, so the
   attach-count and frozen-reader objections to transient evaluators do not apply. It
   doubles as the dashboard's live Policy Preview and costs one Kit process. When absent,
   camera tasks can still record env 0 during an A segment at no extra render cost.
3. **Held-out / fixed-distribution = B, opt-in.** Same `PolicyEvaluator`, own env with
   `env_overrides`, placed by the existing manager. Use when contamination must be exactly
   zero or the eval distribution differs from training.
4. **Post-hoc = F.** The same worker script with a checkpoint source; already exists.

All four call one dex-rl function; dex-scale contributes only the process boundary, slot
roles and the record sink.

### Open decisions

- Pin level for A: evaluate at the live ADR level (tracks capability = ADR × SR) or at a
  fixed level (comparable SR). Both are useful; propose recording both when cheap
  (two short segments) and defaulting to live level.
- Recorder cadence: always-on low-rate stream vs clips on checkpoint cadence. Always-on is
  simplest and gives the dashboard a live view; clips on cadence save disk and W&B quota.
- Whether the recorder also serves as the on-demand evaluator for finished runs (F).

## 11. Prototype: dormant clip recorder on a dedicated worker slot (2026-10-01)

Implements option C from §10. `rollouts/recorder.py` registers `dex_rl_recorder`, a
`DexRLRollout` variant that:

- builds the same environment and policy as a collector (`_create_environment`,
  `create_policy_wrapper`), with `envs_per_rollout` = `recorder_envs` (default 4);
- attaches to the learner's `SharedPolicy` through the same `LearnerSession` fence as
  collectors, requesting only the actor and forcing `rollout_policy_sync_strategy=copy`
  so the clip never reads weights the learner is rewriting; it never attaches to replay
  storage and never publishes env info (the recorder's 4-env instance must not enter
  collector schema publication or learner metadata reconciliation);
- sleeps (2 s poll, heartbeat every 10 s) until the published policy version has advanced
  by `recorder_every_versions` (first attach records immediately) or an on-demand request
  appears under `<run_dir>/eval/record_requests/`, then runs one deterministic segment of
  `recorder_video_length` steps through dex-rl's `EvaluationRunner` + `PolicyRuntime` with
  Isaac Lab's `VideoRecorder` attached (`utils/video_clips.py`), appends a `kind="clip"`
  record with `policy_version` to `eval/eval.json`, and logs the clip into the training
  W&B run (`utils/eval_wandb.TrainingRunAttachment`, one run attachment kept open);
- follows learner replacement: a retired generation drops the policy client and waits for
  the next ready one; `stopped` ends the script.

Wiring (2026-10-02, recorder as a pool **role**): capability lives in the pool, usage in
the experiment. `dex_scale serve --recorder GPU:IDX[:viz]` makes `WorkerPoolManager` spawn
that slot with the recorder's visualizer (default `rerun`) and `--worker_role recorder`;
status and discovery report `role`, `visualizer` and the rerun ports, collector discovery
(`WorkerDiscovery.discover_workers`, `rollout add`, the eval-worker chooser) skips recorder
slots, and the worker reaps rerun's server child on exit. `EvaluationConfig.recorder=True`
(+ `recorder_envs`, `recorder_every_versions`, `recorder_video_source`,
`recorder_video_length`) travels in the `--evaluation` JSON; once the learner is ready the
orchestrator asks `WorkerDiscovery.discover_recorder()` for the node's idle recorder worker
(loud failure when the pool has none) and `RolloutManager.submit_recorder` submits
`runners/rollout.py` with `--rollout dex_rl_recorder` through the shared `_script_args`
builder (identical env/config/hook arguments to collectors). `orchestrator.json` records
the recorder slot and ports. On demand: `dex_scale eval record`, `POST /experiments/<name>/record`,
and the dashboard's **● Record clip** button all write a request file. `eval_summary` keeps
the headline from evaluation records and the gallery from the newest record with clips, so
clip records never blank the success-rate tile.

Operational notes: `sensor:NAME` sources need the slot's pool started with
`serve --enable_cameras`; `visualizer:kit` needs `--recorder GPU:IDX:kit`. A node needs a
spare slot (`serve --gpus 0:2 --recorder 0:1`). One rerun slot per node: the rerun ports
are Isaac Lab cfg defaults that `--viz` cannot pin per slot. The recorder is not a `RolloutAssignment`: the orchestrator does
not health-check or restart it yet. Not run on a GPU worker; the capture-after-construction
path and the policy-only attach are the two things a worker pass must confirm.

## 12. Policy Player: play any checkpoint on the recorder, watch it through rerun (2026-10-02)

Decoupled from orchestrators and learners by request. The recorder-role worker
(`serve --recorder GPU:IDX[:viz]`, §11) is just a pool worker with a visualizer; the
dashboard's **Policy Player** panel (Evaluation tab) picks a policy — a Policy Library entry
or a typed checkpoint path / `wandb:` ref plus task — and the DexScaleServer submits
`runners/eval_policy.py` to the idle recorder through the ordinary worker `/submit` path
with the stage flags (`reuse_sim` → hot stage adopted when the build fingerprint matches,
else `create_new_stage`). The script plays deterministically, paced to the simulation step
period (`--real_time`), until stopped (`--num_episodes 0 --max_steps 0`) or for a bounded
segment, optionally recording mp4 (`--video_source`); without `--run_dir` nothing is
recorded to `eval.json` or W&B. **Stop** is the worker's `/kill` interrupt; the script
releases the environment and hands the stage back.

Server: `GET /recorder` (recorder workers with `viewer_url` =
`http://<host>:<web>/?url=rerun+http://<host>:<grpc>/proxy`, host as the caller reached
the server), `POST /recorder/play` (`PlayRequest` fields: checkpoint, task, num_envs,
num_episodes, max_steps, real_time, seed, video_source, video_length, run_dir,
setup_scripts, env_overrides, reuse_sim, slot), `POST /recorder/stop`. Dashboard:
`/api/recorder`, `/api/recorder/play`, `/api/recorder/stop`; the panel polls the recorder
every 5 s and embeds the rerun web viewer in an iframe while a visualizer is reported.
`dex_server/recorder_control.py` holds the pure logic (worker selection, argument build,
submission, stop); `DexScaleClient.recorder_status/play/stop` wrap the routes.

Rerun binds both its web and gRPC ports to the worker's loopback interface. A URL using
the remote worker's hostname does not reach that listener. Forward both ports (defaults
9090 and 9876) to the browser's host and pass the forwarded viewer URL with `--viewer`.
For example, when those local ports are unchanged, the URL is
`http://127.0.0.1:9090/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy`.
Keep the forwards running while playing. The dashboard checks readiness at the explicit
viewer URL, so that endpoint must also be reachable from the dashboard process.
On OSMO these are two additional forwards next to the server's 9000 port; the registry
script forwards only the configured server port and does not add the Rerun ports.
The pinned Isaac Lab binds Viser (`--viz GPU:IDX:viser`) to loopback as well and refuses
any other bind address. Viser has one port (default 8080); forward it to reach a remote
worker's Viser viewer.

### Direct recorder mode (2026-10-02)

The player needs no DexScaleServer: `dex_scale dashboard --web --recorder HOST:PORT [--viewer URL]`
names one recorder worker's own HTTP endpoint and the Policy Player drives it directly
(`/info` + `/status` for state, `/submit` for play, `/kill` for stop;
`recorder_control.direct_recorder/direct_play/direct_stop`). The worker's `/info` is
self-describing (`role`, `visualizer`, `device`, rerun ports), so the viewer URL is derived
from it; `--viewer` overrides it when the derived host or ports are not reachable from the
browser (forwarded setups). `--servers` becomes optional with `--recorder`. The Policy Player
drives only that worker: there is no server selector, and a dashboard started without
`--recorder` shows the panel disabled with the flag to add. `/api/config` names the bound
recorder; the DexScaleServer `/recorder` routes remain for CLI use.

**Replay on the recorded revision.** A checkpoint trained before a task-code change (the
GlobalFabric consolidation turned old `JointTargetFabric` parameters into a hard error) only
plays on the code it was trained with. The play request's `replay_revision` reads the run's
`dex_scale_launch_config.yaml` (`resolved_dependencies`, written by `launch_provenance` since
2026-10-06) and pins the task-code repos, dex (which ships dex_tensors in its tree)
and fabrics-sim, to the recorded commits: `utils/revision_pins.py` gives each a detached git worktree under
`~/.cache/dex_scale/replay_worktrees/<repo>/<commit>` on the recorder host, the play script puts
those first on its import path, drops the shared checkout's modules, runs setup scripts and the
play, then restores the path and drops the pinned modules again. The shared checkouts are never
touched, so collectors on the same host keep running, and the play always starts a fresh stage.
Refused loudly: a run without recorded revisions (launched before provenance landed), a run
launched from a dirty tree, and a dex-rl or dex_scale commit that differs from what the
recorder worker reports in `/info` (`builds`); those are kept loaded for the worker's lifetime
and need a recorder started on that revision.
A run from before dex_tensors shipped inside dex (it recorded a separate dex-tensors
checkout, or its dex tree has no `src/dex_tensors`) is refused the same way: replay it
on a recorder started from the run's recorded workspace.
Runs whose dependency records name the earlier `dextrah` or `dextrah-unified`
checkout are also refused. Start a recorder from the run's recorded workspace;
the current release does not silently map those repository names to `dex`.

Isaac Lab starts a loopback Rerun CLI process for its visualizer and disconnects the
recording before closing that process. Stage reuse retains the visualizer; a fresh
simulation starts a new server. The native `open_browser=False` default
keeps browser tabs off the worker. Dex-scale disables scalar live plots, but does not
override the CLI's replay-buffer limit. It preserves a fixed recording identity across
plays so a reconnecting browser does not accumulate recordings. The former SDK-only
256 MiB limit does not apply to the CLI server.

The pool manager leaves a single-worker pool's CPU threads uncapped
(`_resolve_thread_budget` returns None for one worker), so Kit's task scheduler takes every
core. Together with the rerun web viewer's renderer this can saturate a shared workstation;
there, pass `serve --cpu_threads_per_worker N`.

### Local verification (2026-10-02, GPU 1, Isaac-Cartpole-Direct, 30-update dex-rl checkpoint)

This is historical evidence for the former in-process SDK servers. It does not qualify
the loopback CLI server used by the current Isaac Lab pin.

Pool: `dex_scale serve --gpus 1:1 --recorder 1:0 --http_port 9400`; plays submitted through
`POST /recorder/play`, outcomes read from the worker log and `/status`.

| Check | Result |
|---|---|
| Recorder spawn | worker started with `--viz rerun --worker_role recorder`; `/recorder` reports role, ports and `viewer_url` |
| Fresh build | first play builds the env, rerun serves `*:9090` (web) and `:9876` (gRPC) in-process; viewer HTTP 200 |
| Stage adoption | same build with `reuse_sim` → `reusing the hot simulation`, ~1 s to first step instead of a rebuild |
| Refused reuse | different `num_envs` → `hot-sim reuse refused, rebuilding` → fresh build in the same worker |
| Real-time pacing | `max_steps` counts env steps: 1200 on 4 envs = 300 vector steps × 16.67 ms step period = 5.0 s observed (pacer slept 3.3 s) vs 1.5 s unpaced |
| Open-ended play + stop | `num_episodes=0, max_steps=0` streams until `POST /recorder/stop`; interrupted within 1 s, `[Eval] stopped`, script completes (not failed), stage reused by the next play |
| rerun lifecycle | **defect found and fixed**: rerun 0.36 cannot stop its web-viewer server (`serve_web_viewer` has no handle; `disconnect`/`rerun_shutdown` leave the port bound; verified in a bare process), so after a full teardown the next `RerunVisualizer` raised *Rerun web port 9090 is in use* and the recorder was wedged until respawn. The gRPC server also died with the first recording when a later `rr.init` replaced it. `utils/rerun_lifecycle.install_persistent_rerun_servers()` (installed by `runners/worker.py` for the recorder role) starts the web server once, pins the recording that owns the gRPC server and makes `disconnect` a no-op; Isaac Lab's `_ensure_rerun_server` then attaches each new visualizer as a client (`Reusing existing rerun server`). Verified: fresh → refused rebuild → refused rebuild → adopt with both ports alive and the viewer answering after each. The earlier "rerun server is a child process" note does not hold for this SDK version: the servers are threads in the worker process and the ports are released on worker exit. |
| Worker stdout | block-buffered when it is a file; the evaluator flushes its progress lines |

Not verified locally: that the embedded viewer renders frames from a recording that attached
after a rebuild (the server reuse path is Isaac Lab's documented one), recording mp4 from a
recorder play (`video_source`), and OSMO port forwarding.

### Viewer load

The recorder itself is light (4 envs, ~20 % of a core). The heavy part is the rerun web viewer
in the browser: its WASM/WebGL renderer can pin a core on the GPU that drives the display, and
rerun's log reports "Sender has been blocked" once the browser stops draining the stream.
Mitigations: recorder slots start with `--max_visible_envs 1`, and plays
carry `viewer_stride` (default 3) which wraps each visualizer's `step` so only every Nth env
step is forwarded (`utils/viewer_stride.py`; pause pumps pass through; simulation cadence and
mp4 recording unchanged). Verified headless: 600 vector steps at 60 Hz with stride 3, one
visualizer wrapped, zero rerun backpressure warnings. If the browser still struggles, the next
step is the native viewer (`rerun --connect rerun+http://HOST:9876/proxy`) with the dashboard
showing status, controls and clips instead of embedding the live view.

dex-rl's `resolve_checkpoint`
downloads W&B files from their direct URL with size and MD5 verification instead of
`File.download`, which failed with "the service process is busy" from the worker and has
truncated large checkpoints before. The Policy Player's library entries resolve through it.

## 13. Tasks tab: the task is the pivot, not a registry (2026-10-02)

The placeholder "Task Registry" tab promised a list of registered tasks with obs/action
shapes and a quick launch. Shapes need a simulator (the task cfg only exists inside Isaac Sim),
so a shape registry would either run Kit from the dashboard host or go stale. What dex-scale
can know about a task without a simulator is more useful: who registers it, which experiment
configs train it, which library policies solve it, which runs exist and how the latest
evaluation looked. The tab is now one row per task with those columns, and every row has
the two actions the old tab wanted — launch an experiment, play a policy.

`GET /api/tasks` (web_dashboard.py) aggregates:

| Column | Source |
|---|---|
| Registered by | `scripts/workflows/*.py` containing the literal task name (same grep the Policy Player uses for setup scripts) |
| Experiments | every `experiments/configs/*.py` imported in isolation by `load_experiment_summary` (name, agent, nodes, total envs, evaluation on/off); a config that fails to import is shown as a red chip with its error, never fatal |
| Policies | `<library>/<task>/*.yaml`, where `library_root()` reads `DEX_SCALE_POLICY_LIBRARY` or defaults to `~/.cache/dex_scale/policy_library`, with the best `Best/*` metric and W&B link |
| Runs | `/server/orchestrator_history` on every configured server (entries now carry `tasks`, derived server-side from the rollouts or `learner_task`; older entries fall back to the experiment config of the same name) plus `/server/state` active jobs, deduplicated per task and run name |
| Latest eval | newest `evaluation.latest` across those history entries |

The response is cached for 60 s (`?fresh=1` refreshes; the tab's ↻ button sets it).

Actions:

- **🚀 Launch** opens a modal (config, server checkboxes from `--servers`, `--set key=value`
  lines, rollout stage reuse) and `POST /api/launch` starts
  `python -m dex_scale launch <config> --servers ... [--set ...] [--rollout_stage reuse]`
  detached (`start_new_session`) with its output in `logs/dashboard_launches/<config>_<stamp>.log`.
  The dashboard does not supervise the launcher; the run appears in Jobs once the server accepts
  it. Configs must live under `experiments/configs`.
- **▶ Play** fills the Policy Player (checkpoint, task, registering scripts) and switches to the
  Evaluation tab.

Tests: `tests/test_web_dashboard_tasks.py` (aggregation incl. a broken config, cache, launch
command and its rejections, placeholder gone).

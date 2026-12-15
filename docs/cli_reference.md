# `dex_scale` command reference

Generated from the CLI's own argument parser by `scripts/docs/gen_cli_reference.py`;
do not edit by hand. `dex_scale <command> --help` shows the same text in the terminal.

Conventions: every multi-word flag and subcommand is spelled with underscores
(`--num_nodes`, `wait_ready`). `HOST:PORT` is a DexScaleServer address such as
`localhost:9000`. Commands that take `--servers` fall back to the servers found in
the local registry and `scripts/osmo/osmo_dex_servers.json` when it is omitted.

## Commands

| Command | Purpose |
|---|---|
| [`serve`](#dex_scale-serve) | Start a DexScaleServer with its Isaac Sim worker pool on this machine (run under the Isaac Sim Python interpreter). |
| [`dashboard`](#dex_scale-dashboard) | Live cluster dashboard (terminal or --web). |
| [`status`](#dex_scale-status) | Show cluster status, or a job's servers and GPU placement. |
| [`setup`](#dex_scale-setup) | Bootstrap deps on cluster nodes (full path: clone missing repos, checkout branch, add to sys.path). |
| [`sync`](#dex_scale-sync) | Hot-reload deps on already-running servers. Pulls latest, drops cached modules, re-adds path. No clone, no pool restart, no relaunch. The daily iteration command. |
| [`journal`](#dex_scale-journal) | Read persistent launch, stop and failure events. |
| [`launch`](#dex_scale-launch) | Launch an experiment config on one or more servers. |
| [`wait_ready`](#dex_scale-wait_ready) | Block until worker pools are booted. |
| [`sweep`](#dex_scale-sweep) | Hyperparameter sweep over a config. |
| [`stop`](#dex_scale-stop) | Stop one active experiment or exact run and its _rankN scripts; refuse ambiguous names. |
| [`learner`](#dex_scale-learner) | Inspect, stop or start a learner group while keeping rollouts loaded |
| [`logs`](#dex_scale-logs) | View an experiment's training logs. |
| [`cleanup`](#dex_scale-cleanup) | Remove a config's deps from the servers. |
| [`clean`](#dex_scale-clean) | Kill stray DexScale processes on this machine (stuck workers, unreleased GPU memory) and report what else still holds a GPU. |
| [`pool`](#dex_scale-pool) | Worker pools: status / start / stop / restart, fanned out to servers in parallel. |
| [`server`](#dex_scale-server) | Talk to one DexScaleServer: health, state, scripts, errors, run a script, paths, OSMO file transfer. |
| [`rollout`](#dex_scale-rollout) | Admit, replace, remove or list collectors of a running job through its orchestrator |
| [`eval`](#dex_scale-eval) | Evaluate a running experiment's newest checkpoint on an idle worker, or list evaluations (server host). |
| [`reload_prefix`](#dex_scale-reload_prefix) | List / add / remove hot-reload module prefixes on workers. |
| [`osmo`](#dex_scale-osmo) | OSMO: start remote servers, connect port forwards, pull datasets. |
| [`policy`](#dex_scale-policy) | Local policy library — record + browse policies from W&B runs. Entries live at $DEX_SCALE_POLICY_LIBRARY/<task>/<name>.yaml (default ~/.cache/dex_scale/policy_library) and point to W&B checkpoint URIs (no bytes duplicated unless `add --snapshot` freezes one). |

## `dex_scale serve`

Start a DexScaleServer with its Isaac Sim worker pool on this machine (run under the Isaac Sim Python interpreter).

| Argument | Default | Meaning |
|---|---|---|
| `--cold_learners` |  | Disable warm Torch imports and launch learners in fresh interpreters. |
| `--gpus GPU_ID:COUNT` |  | GPU configuration (e.g., 0:2 means 2 workers on GPU 0) |
| `--viz GPU:IDX:VALUE` |  | Per-worker Isaac Lab visualizer, forwarded to AppLauncher (e.g. "0:0:newton_gl 1:0:kit"). Unspecified workers run headless. Values: kit, newton_gl, newton_rtx, rerun, viser. |
| `--recorder GPU:IDX[:VIZ]` |  | Worker slot(s) spawned in the recorder role: excluded from collection, started with the given visualizer (default rerun) for live viewing, and used by EvaluationConfig.recorder to record clips (e.g. "0:1" or "0:1:kit"). |
| `--disable_http` |  | Disable HTTP API for DexScaleServer pool management (default: enabled) |
| `--disable_worker_http` |  | Disable HTTP API on individual workers for status/control (default: enabled) |
| `--http_port HTTP_PORT` | `9000` | Port for HTTP API (default: 9000) |
| `--no_respawn GPU_ID` |  | Disable auto-respawn for specific GPUs |
| `--monitor_interval MONITOR_INTERVAL` | `5.0` | Health check interval in seconds (default: 5.0) |
| `--spawn_delay SPAWN_DELAY` | `2.0` | Delay between spawning workers in seconds (default: 2.0, reduces startup load) |
| `--enable_cameras` |  | Enable Kit camera support on every worker. Choose the task renderer with dex_scale launch --enable_cameras NAME. |
| `--enable_interrupt_trace` |  | Enable interrupt trace for debugging (default: disabled for better performance) |
| `--enable_profiling` |  | Enable nsys profiling for specified worker |
| `--profile_worker GPU:WORKER_IDX` |  | Worker to profile in format "gpu:worker_index" (e.g., "0:0") |
| `--profile_delay PROFILE_DELAY` | `30` | Seconds to wait before nsys starts capturing (default: 30). Bump to ~300 for Isaac Sim workloads so capture lands in steady-state. |
| `--profile_duration PROFILE_DURATION` | `30` | Seconds of nsys capture window (default: 30). |
| `--cpu_threads_per_worker N` |  | Per-worker CPU-thread cap (carb taskScheduler + Hydra + BLAS). Default: auto = cpu_count() // total_workers when >1 worker is configured. Pass 0 to disable the cap. |

## `dex_scale dashboard`

Live cluster dashboard (terminal or --web).

| Argument | Default | Meaning |
|---|---|---|
| `--servers SERVERS` |  | Server addresses (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--web` |  | Serve the web dashboard instead. |
| `--host HOST` |  | Web dashboard bind address (default: 127.0.0.1). Controls are unauthenticated. |
| `--port PORT` | `8080` | Web dashboard port (default: 8080). |
| `--recorder HOST:PORT` |  | Web only: the recorder worker the Policy Player drives, by its own HTTP endpoint (no DexScaleServer needed); without it the Policy Player is disabled. --servers becomes optional. |
| `--viewer URL` |  | Web only: rerun web viewer URL to embed for --recorder when the derived host/ports are not reachable. |
| `--refresh REFRESH` | `5` | Terminal refresh period in seconds. |

## `dex_scale status`

Show cluster status, or a job's servers and GPU placement.

| Argument | Default | Meaning |
|---|---|---|
| `[NAME]` |  | Exact experiment/run name for live GPU placement, or a config .py to check cluster deps. |
| `--json` |  | Return job placement as JSON (requires NAME). |
| `--servers SERVERS` |  | Server addresses (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |

## `dex_scale setup`

Bootstrap deps on cluster nodes (full path: clone missing repos, checkout branch, add to sys.path).

| Argument | Default | Meaning |
|---|---|---|
| `config` |  | Config .py |
| `--servers SERVERS` |  | Server addresses (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--reload` |  | Also drop cached modules from sys.modules on both server and workers before re-adding the paths. Use when code in an existing dep was edited and you want the new code picked up without a pool restart. For pure-code-pull iteration use 'dex_scale sync' instead — it's faster (no re-clone, no setup-script registration). |

## `dex_scale sync`

Hot-reload deps on already-running servers. Pulls latest, drops cached modules, re-adds path. No clone, no pool restart, no relaunch. The daily iteration command.

| Argument | Default | Meaning |
|---|---|---|
| `[config]` |  | Experiment config .py (provides deps_root + dep list). Omit when using --path for ad-hoc single-repo sync. |
| `--servers SERVERS` |  | Required when no config is provided. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--deps DEP_PATH` |  | Sync only these deps from the config (matched by Dep.path). Default: every dep in config.deps. Ignored in direct mode. |
| `--branch BRANCH` |  | Check out this branch (overrides config's Dep.branch in config mode; sets the branch in direct mode). Useful for trying a feature branch without editing the config. |
| `--path PATH` |  | Direct mode — sync one repo at this absolute path on the remote, no config needed. Example: '/workspace/dex-rl'. Combine with --branch (required in this mode) and optionally --repo to clone if the dir doesn't exist yet. |
| `--repo URL` |  | Direct mode — full git URL to clone from if the --path directory doesn't exist on the remote. Otherwise unused. |
| `--no_pull` |  | Skip git fetch/checkout/pull; just flush sys.modules and re-add paths. Use when you've edited files directly in the container or already manually pulled. |
| `--no_idle_check` |  | Sync even if the server reports running scripts. By default sync refuses (reloading code under a running task corrupts the task's already-loaded modules). |

## `dex_scale journal`

Read persistent launch, stop and failure events.

| Argument | Default | Meaning |
|---|---|---|
| `--servers SERVERS` |  | Read journals from these servers; omitted reads the local journal. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--name NAME` |  | Exact run/script name |
| `--limit LIMIT` | `100` | Recent events per server (1-10000) |
| `--json` |  |  |

## `dex_scale launch`

Launch an experiment config on one or more servers.

| Argument | Default | Meaning |
|---|---|---|
| `config` |  | Config .py |
| `--servers SERVERS` |  | Explicit server addresses (skips auto-selection). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--all` |  | Use every discovered server. |
| `--num_servers NUM_SERVERS` |  | Pick first N idle servers (legacy; no affinity). |
| `--num_nodes NUM_NODES` |  | Auto-pick N servers with workflow / host affinity and capacity checks. Overrides config.world_size. If omitted, auto-selection uses config.world_size. |
| `--skip_setup` |  | Assume deps are already set up on the servers. |
| `--submit_only` |  | Return after submission instead of confirming the first learner update; incompatible with --wait. |
| `--server_launch` |  | Run validation, claims and setup inside each server (requires updated servers). |
| `--boot_timeout BOOT_TIMEOUT` | `600.0` | Max seconds to wait for workers on the requested rollout GPUs to finish booting before aborting the launch (default: 600). Isaac Sim workers take minutes to come up after the pool starts. |
| `--set KEY=VALUE` |  | Override config fields (dotted keys, e.g. per_node.envs_per_rollout=2048). |
| `--physics NAME` |  | Override every node's physics selection after --set. Use one task preset or GPU:IDX:NAME entries; omission preserves the config. |
| `--enable_cameras RENDERER` |  | Override every node's camera renderer after --set: rtx, isaacsim_rtx or newton_renderer, or GPU:IDX:NAME entries. Requires a renderer value and an already capable worker; omission preserves the config. |
| `--reload_modules MODULE` |  | Reload selected task modules before the next rollout job. |
| `--rollout_stage ROLLOUT_STAGE` |  | Override every node's rollout_stage after --set; omission preserves the config (fresh by default). Reuse keeps a compatible simulator stage between experiments. |
| `--wait` |  | Block until every rank exits; propagate worst non-zero return code as this command's exit code. Used by disaggregated single-job OSMO workflows. |
| `--shutdown_on_exit` |  | After --wait returns, POST /pool/stop on each server so the worker pool tears itself down. Useful when the OSMO task should exit (and free its GPU slot) as soon as the one job finishes. |
| `--profile_learner` |  | Wrap the learner subprocess in nsys profile. |
| `--profile_delay PROFILE_DELAY` | `30` | Seconds to wait before nsys starts capturing (default: 30). Bump to ~300 for Isaac Sim workloads so capture lands in steady-state. |
| `--profile_duration PROFILE_DURATION` | `30` | Seconds of nsys capture window (default: 30). |

## `dex_scale wait_ready`

Block until worker pools are booted.

| Argument | Default | Meaning |
|---|---|---|
| `--servers SERVERS` |  | Server addresses to wait on (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--timeout TIMEOUT` | `600.0` | Max seconds to wait before failing (default: 600). |
| `--min_workers MIN_WORKERS` |  | Require at least N healthy workers per server instead of the full desired pool count. |
| `--poll_interval POLL_INTERVAL` | `5.0` | Seconds between worker-pool readiness checks; does not control learner batch polling. |

## `dex_scale sweep`

Runs each trial through completion and waits for worker GPU claims to be released before reusing its server. A server with unconfirmed cleanup is removed from this sweep; pending trials fail if no servers remain.

| Argument | Default | Meaning |
|---|---|---|
| `config` |  | Config .py |
| `--sweep SWEEP` |  | Sweep .yaml |
| `--servers SERVERS` |  | Server addresses (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--all` |  |  |
| `--num_servers NUM_SERVERS` |  |  |
| `--count COUNT` | `10` |  |

## `dex_scale stop`

Stop one active experiment or exact run and its _rankN scripts; refuse ambiguous names.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Experiment name, exact run name or config .py |
| `--servers SERVERS` |  | Server addresses (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |

## `dex_scale learner`

Inspect, stop or start a learner group while keeping rollouts loaded

| Action | Purpose |
|---|---|
| `status` | Inspect every node's learner process and lifecycle state. |
| `stop` | Stop learner processes and release their allocations; keep rollouts loaded. |
| `start` | Start fresh learner processes after a clean stop, keeping rollout environments. |
| `restart` | Stop and start the complete learner group in one coordinated operation. |
| `modify` | Apply supported learner changes at an update boundary without restarting. |
| `abort` | Release an interrupted lifecycle operation after cleanup. |
| `complete` | Recover final completion acknowledgements for ready learners. |
| `resize` | Add learners on the listed GPUs, or remove them with --shrink. |

### `dex_scale learner status`

Inspect every node's learner process and lifecycle state.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |

### `dex_scale learner stop`

Stop learner processes and release their allocations; keep rollouts loaded.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Per-phase wait limit in seconds; timeout does not cancel an operation |

### `dex_scale learner start`

Start fresh learner processes after a clean stop, keeping rollout environments.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `1000.0` | Per-phase wait limit in seconds; timeout does not cancel an operation |
| `--checkpoint CHECKPOINT` |  | Checkpoint path on the learner server |
| `--fresh_start` |  | Explicitly reset training state |
| `--config LEARNER_CONFIG` |  | Optional learner-only YAML overrides on each learner server |

### `dex_scale learner restart`

Stop and start the complete learner group in one coordinated operation.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `1000.0` | Per-phase wait limit in seconds; timeout does not cancel an operation |
| `--checkpoint CHECKPOINT` |  | Checkpoint path on the learner server |
| `--fresh_start` |  | Explicitly reset training state |
| `--config LEARNER_CONFIG` |  | Optional learner-only YAML overrides on each learner server |

### `dex_scale learner modify`

Apply supported learner changes at an update boundary without restarting.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Per-phase wait limit in seconds; timeout does not cancel an operation |
| `--config CONFIG` |  | Python experiment config, resolved locally as for launch |
| `--checkpoint CHECKPOINT` |  | Explicit checkpoint path on every learner node; policy weights only by default |
| `--restore_training_state` |  | Explicitly restore full checkpoint training state |

### `dex_scale learner abort`

Release an interrupted lifecycle operation after cleanup.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Per-phase wait limit in seconds; timeout does not cancel an operation |
| `--operation_id OPERATION_ID` |  | Recover the named lifecycle operation after checking status |

### `dex_scale learner complete`

Recover final completion acknowledgements for ready learners.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Per-phase wait limit in seconds; timeout does not cancel an operation |
| `--operation_id OPERATION_ID` |  | Recover the named lifecycle operation after checking status |

### `dex_scale learner resize`

Add learners on the listed GPUs, or remove them with --shrink.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | DexScaleServer addresses to search for the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Per-phase wait limit in seconds; timeout does not cancel an operation |
| `--server HOST:PORT` |  | Server whose learner GPU placement will change |
| `--gpus cuda:N` |  | Learner GPUs to add, or to remove with --shrink |
| `--shrink` |  | Remove the listed learners and drain their buffers |
| `--collectors cuda:M` |  | Collector GPUs admitted on the node together with its first learner (required when --server names a node new to the job) |
| `--task TASK` |  | Task for those collectors (default: the job's lead task) |

## `dex_scale logs`

View an experiment's training logs.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Experiment name, exact run name or config .py |
| `--servers SERVERS` |  | Server addresses (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--tail TAIL` | `50` |  |
| `--stderr` |  |  |
| `--workers` |  | Also tail saved worker-slot logs (may include other jobs) |

## `dex_scale cleanup`

Remove a config's deps from the servers.

| Argument | Default | Meaning |
|---|---|---|
| `config` |  | Config .py |
| `--servers SERVERS` |  | Server addresses (e.g. localhost:9000). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |

## `dex_scale clean`

Kill stray DexScale processes on this machine (stuck workers, unreleased GPU memory) and report what else still holds a GPU.

| Argument | Default | Meaning |
|---|---|---|
| `--dry_run` |  | List what would be killed and exit. |
| `--force` |  | Skip the confirmation prompt. |
| `--include REGEX` |  | Also kill processes whose command line matches REGEX (repeatable). |

## `dex_scale pool`

Worker pools: status / start / stop / restart, fanned out to servers in parallel.

| Action | Purpose |
|---|---|
| `status` | Show each server's worker pool. |
| `start` | Start stopped worker pools (POST /pool/start). |
| `stop` | Stop worker pools; the serving process exits (POST /pool/stop). |
| `restart` | Restart worker pools (POST /pool/restart). Fans out so total wall time ≈ slowest server (Isaac Sim warmup ~3-5 min each). |

### `dex_scale pool status`

Show each server's worker pool.

| Argument | Default | Meaning |
|---|---|---|
| `[SERVER]` |  | Positional server addresses (e.g. localhost:8000 host:9001). Falls back to --servers, then discovered servers. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--servers SERVERS` |  | Server addresses (alternative to positional). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--timeout TIMEOUT` | `600` | Per-server HTTP timeout in seconds (default: 600). |

### `dex_scale pool start`

Start stopped worker pools (POST /pool/start).

| Argument | Default | Meaning |
|---|---|---|
| `[SERVER]` |  | Positional server addresses (e.g. localhost:8000 host:9001). Falls back to --servers, then discovered servers. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--servers SERVERS` |  | Server addresses (alternative to positional). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--timeout TIMEOUT` | `600` | Per-server HTTP timeout in seconds (default: 600). |

### `dex_scale pool stop`

Stop worker pools; the serving process exits (POST /pool/stop).

| Argument | Default | Meaning |
|---|---|---|
| `[SERVER]` |  | Positional server addresses (e.g. localhost:8000 host:9001). Falls back to --servers, then discovered servers. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--servers SERVERS` |  | Server addresses (alternative to positional). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--timeout TIMEOUT` | `600` | Per-server HTTP timeout in seconds (default: 600). |

### `dex_scale pool restart`

Restart worker pools (POST /pool/restart). Fans out so total wall time ≈ slowest server (Isaac Sim warmup ~3-5 min each).

| Argument | Default | Meaning |
|---|---|---|
| `[SERVER]` |  | Positional server addresses (e.g. localhost:8000 host:9001). Falls back to --servers, then discovered servers. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--servers SERVERS` |  | Server addresses (alternative to positional). Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--timeout TIMEOUT` | `600` | Per-server HTTP timeout in seconds (default: 600). |

## `dex_scale server`

Talk to one DexScaleServer: health, state, scripts, errors, run a script, paths, OSMO file transfer.

| Action | Purpose |
|---|---|
| `status` | Health plus a worker-pool summary. |
| `state` | Full server state as JSON (deps, active jobs, workers). |
| `lifecycle` | Loaded/on-disk revision, boot identity and restart readiness. |
| `restart` | Reload an idle server and its workers using the original serve arguments. |
| `scripts` | List running / finished scripts, or one script's detail. |
| `errors` | Failed scripts with their stderr tails, plus rollout errors. |
| `run` | Run a script or module as a standalone process on the server. |
| `discover` | List the workers this server manages. |
| `discover_ip` | OSMO-internal IP of the server's pod (DDP master_addr). |
| `add_path` | Add a directory to the server's sys.path. |
| `remove_path` | Remove a directory from the server's sys.path. |
| `list_paths` | Show the server's sys.path. |
| `workers_add_path` | Add a directory to every worker's sys.path. |
| `workers_remove_path` | Remove a directory from every worker's sys.path. |
| `submit_to_workers` | Queue a script on every worker of this server (e.g. a task-registration script). |
| `rsync` | Copy a local path into the server's OSMO pod (osmo workflow rsync). |
| `checkpoint_pull` | Pull a checkpoint out of the server's OSMO pod. |

### `dex_scale server status`

Health plus a worker-pool summary.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |

### `dex_scale server state`

Full server state as JSON (deps, active jobs, workers).

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |

### `dex_scale server lifecycle`

Loaded/on-disk revision, boot identity and restart readiness.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |

### `dex_scale server restart`

Reload an idle server and its workers using the original serve arguments.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `--branch BRANCH` |  | Fetch this DexScale branch from origin and restart at its exact commit. |
| `--timeout TIMEOUT` | `300` | Seconds to wait for replacement readiness. |
| `--expected_revision EXPECTED_REVISION` |  | Require this full revision; defaults to the fetched branch commit or current checkout. |

### `dex_scale server scripts`

List running / finished scripts, or one script's detail.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `[name]` |  | Script name for detail view. |

### `dex_scale server errors`

Failed scripts with their stderr tails, plus rollout errors.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |

### `dex_scale server run`

Run a script or module as a standalone process on the server.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `script` |  | Path on the server, or a dotted module (dex_scale.runners.…). |
| `--name NAME` |  | Process name (default: script stem). |
| `--env KEY=VALUE` |  | Environment variable for the process (repeatable). |
| `--cwd CWD` |  | Working directory on the server. |
| `--no_output` |  | Don't inherit the server's stdout/stderr. |
| `args` |  | Everything after the script: run options, then '--', then the script's own arguments. |

### `dex_scale server discover`

List the workers this server manages.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |

### `dex_scale server discover_ip`

OSMO-internal IP of the server's pod (DDP master_addr).

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |

### `dex_scale server add_path`

Add a directory to the server's sys.path.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `path` |  |  |

### `dex_scale server remove_path`

Remove a directory from the server's sys.path.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `path` |  |  |

### `dex_scale server list_paths`

Show the server's sys.path.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |

### `dex_scale server workers_add_path`

Add a directory to every worker's sys.path.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `path` |  |  |

### `dex_scale server workers_remove_path`

Remove a directory from every worker's sys.path.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `path` |  |  |

### `dex_scale server submit_to_workers`

Queue a script on every worker of this server (e.g. a task-registration script).

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `script` |  | Script path on the server. |
| `args` |  | Arguments for the script; put them after '--'. |

### `dex_scale server rsync`

Copy a local path into the server's OSMO pod (osmo workflow rsync).

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `local_path` |  |  |
| `remote_path` |  |  |

### `dex_scale server checkpoint_pull`

Pull a checkpoint out of the server's OSMO pod.

| Argument | Default | Meaning |
|---|---|---|
| `HOST:PORT` |  | DexScaleServer address, e.g. localhost:9000. |
| `experiment` |  | Experiment name under logs/experiments on the pod. |
| `[local_dir]` |  | Destination directory (default: logs/experiments/<experiment>/nn). |
| `--checkpoint_name CHECKPOINT_NAME` | `dextrah_lstm.pth` | File under <experiment>/nn/ (default: dextrah_lstm.pth). |
| `--checkpoint_path CHECKPOINT_PATH` |  | Explicit remote file; relative paths resolve under /workspace/dex_scale/logs. |
| `--uri URI` |  | Storage URI (e.g. s3://bucket/prefix) the pod uploads to and this host downloads from; each pull retains its own sub-prefix. Use a storage lifecycle rule to expire these transfer objects. |

## `dex_scale rollout`

Admit, replace, remove or list collectors of a running job through its orchestrator

| Action | Purpose |
|---|---|
| `add` | Admit a collector for a task on an idle worker GPU of the job's node. |
| `replace` | Replace one collector, optionally reloading task modules; keep learner and replay alive. |
| `remove` | Interrupt one collector and release its GPU claim; the worker stays loaded. |
| `status` | List the collectors the node's orchestrator tracks. |
| `operation` | Read the journaled outcome of an add/remove/replace by its operation id (a lost reply is not a failure). |

### `dex_scale rollout add`

Admit a collector for a task on an idle worker GPU of the job's node.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | The node running the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Wait limit in seconds; timeout does not cancel the request |
| `--server HOST:PORT` |  | DexScaleServer of another node of the job that hosts the collector (default: the coordinator node named by --servers) |
| `--task TASK` |  | Task name; multi-node jobs require a task declared at launch |
| `--gpu cuda:N` |  | Worker GPU for the new collector |
| `--per_task_args KEY=VALUE` |  | Override tokens for this task (fixed per task for the run) |
| `--asset_trees JSON` |  | Asset trees the task reads, as in ExperimentConfig.asset_trees ('{"tree": "hf://datasets/ORG/REPO@COMMIT/FOLDER"}'); they join the run's trees, and a tree the run reads must keep its root. Single-node runs only for new trees |
| `--wait SECONDS` | `90.0` | Hold the request until the collector runs or fails at startup (0 = return right after submission) |

### `dex_scale rollout replace`

Replace one collector, optionally reloading task modules; keep learner and replay alive.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | The node running the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Wait limit in seconds; timeout does not cancel the request |
| `--server HOST:PORT` |  | DexScaleServer of another node of the job that hosts the collector (default: the coordinator node named by --servers) |
| `--config DEPS.py` |  | DepsConfig for task checkouts on this worker; requires explicit --reload_modules |
| `--reload_modules MODULE` |  | Exact task modules to reload in dependency order (omission inherits current selection) |
| `--wait SECONDS` | `90.0` | Wait for replacement setup (0 returns after submission); timeout does not cancel |
| `--gpu cuda:N` |  | GPU of the collector (use worker_id if more than one matches) |
| `--worker_id WORKER_ID` |  | Tracked worker_id from rollout status |

### `dex_scale rollout remove`

Interrupt one collector and release its GPU claim; the worker stays loaded.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | The node running the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--timeout TIMEOUT` | `120.0` | Wait limit in seconds; timeout does not cancel the request |
| `--server HOST:PORT` |  | DexScaleServer of another node of the job that hosts the collector (default: the coordinator node named by --servers) |
| `--gpu cuda:N` |  | GPU of the collector (use worker_id if more than one matches) |
| `--worker_id WORKER_ID` |  | Tracked worker_id from rollout status |

### `dex_scale rollout status`

List the collectors the node's orchestrator tracks.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | The node running the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |

### `dex_scale rollout operation`

Read the journaled outcome of an add/remove/replace by its operation id (a lost reply is not a failure).

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Exact experiment or run name (no prefix matching) |
| `--servers SERVERS` |  | The node running the job; otherwise discover locally. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |
| `--json` |  | Print one machine-readable JSON result |
| `--operation_id OPERATION_ID` |  | The id printed by the collector mutation command |

## `dex_scale eval`

Evaluate a running experiment's newest checkpoint on an idle worker, or list evaluations (server host).

| Action | Purpose |
|---|---|
| `run` | Evaluate the newest (or a given) checkpoint on an idle worker now. |
| `record` | Ask the experiment's dormant recorder for a clip now. |
| `status` | List recorded evaluations of an experiment. |

### `dex_scale eval run`

Evaluate the newest (or a given) checkpoint on an idle worker now.

| Argument | Default | Meaning |
|---|---|---|
| `--experiment_name EXPERIMENT_NAME` |  |  |
| `--state_file STATE_FILE` |  | Explicit orchestrator.json path. |
| `--checkpoint CHECKPOINT` |  | Checkpoint path or wandb: ref. |
| `--gpu GPU` |  | Pin the evaluator to one worker GPU (cuda:N). |
| `--num_envs NUM_ENVS` |  |  |
| `--num_episodes NUM_EPISODES` |  |  |
| `--video_source VIDEO_SOURCE` |  | Isaac Lab recorder source (visualizer:kit, sensor:NAME[:rgb\|depth]). |
| `--video_length VIDEO_LENGTH` |  | Env steps per clip. |
| `--success_key SUCCESS_KEY` |  | Step-info key for the headline success rate. |
| `--no_wandb` |  | Skip logging into the training W&B run. |
| `--json` |  | Print the submission as one JSON document. |

### `dex_scale eval record`

Ask the experiment's dormant recorder for a clip now.

| Argument | Default | Meaning |
|---|---|---|
| `--experiment_name EXPERIMENT_NAME` |  |  |
| `--state_file STATE_FILE` |  |  |
| `--video_length VIDEO_LENGTH` |  | Env steps for this clip. |
| `--note NOTE` |  |  |

### `dex_scale eval status`

List recorded evaluations of an experiment.

| Argument | Default | Meaning |
|---|---|---|
| `--experiment_name EXPERIMENT_NAME` |  |  |
| `--state_file STATE_FILE` |  |  |
| `--json` |  |  |

## `dex_scale reload_prefix`

List / add / remove hot-reload module prefixes on workers.

| Action | Purpose |
|---|---|
| `list` | Show current prefixes per worker. |
| `add` | Append one or more prefixes. |
| `remove` | Remove one or more prefixes. |

### `dex_scale reload_prefix list`

Show current prefixes per worker.

| Argument | Default | Meaning |
|---|---|---|
| `--servers SERVERS` |  | Servers to target. Defaults to discovered servers. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |

### `dex_scale reload_prefix add`

Append one or more prefixes.

| Argument | Default | Meaning |
|---|---|---|
| `prefix ...` |  | Module prefix(es), e.g. 'dextrah' 'fabrics_sim'. |
| `--servers SERVERS` |  | Servers to target. Defaults to discovered servers. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |

### `dex_scale reload_prefix remove`

Remove one or more prefixes.

| Argument | Default | Meaning |
|---|---|---|
| `prefix ...` |  | Module prefix(es) to drop. |
| `--servers SERVERS` |  | Servers to target. Defaults to discovered servers. Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023). |

## `dex_scale osmo`

OSMO: start remote servers, connect port forwards, pull datasets.

| Action | Purpose |
|---|---|
| `serve` | Start headless DexScaleServers on OSMO (submit is an alias). Returns after submission; run 'osmo connect' once the workflow is running. |
| `submit` | Start headless DexScaleServers on OSMO (submit is an alias). Returns after submission; run 'osmo connect' once the workflow is running. |
| `connect` | Add running dex_server workflows to the registry and start their port forwards. Registered servers keep their local ports; only new workflows get ports. |
| `start` | Start port forwards for registered servers (no discovery). |
| `reconcile` | Compare the server registry with the live port-forward tunnels and running workflows: MISMATCH (row points at another pod than its tunnel), UNREGISTERED (tunnel with no row), GHOST (row for a workflow that is not running), DOWN (running workflow, tunnel died). Exit 1 while disagreements remain. |
| `consolidate` | Make the registry and tunnels match running OSMO workflows: prune rows of dead workflows, repair mismatched rows, register new workflows, start missing tunnels. |
| `disconnect` | Stop all port forwards. |
| `status` | Show port-forward status. |
| `dataset` | Download an OSMO dataset onto a running dex_server (uses 'osmo data download' with OSMO CLI 6.4.x over run_script). Useful when the dataset wasn't declared as a submit-time input. |

### `dex_scale osmo serve`

Start headless DexScaleServers on OSMO (submit is an alias). Returns after submission; run 'osmo connect' once the workflow is running.

| Argument | Default | Meaning |
|---|---|---|
| `--pool POOL` |  | OSMO pool name. |
| `--image IMAGE` |  | Your Isaac Lab/Sim, stage-reuse and RDMA runtime image. Required for bundled workflows; build with docker/build_rdma_image.sh --base BASE_IMAGE --tag IMAGE. A custom --workflow may supply its own default. |
| `--num_gpus NUM_GPUS` |  | Override GPUs per server, with one headless worker per GPU (workflow default: 4). |
| `--cpu CPU` |  | Override CPUs per server (workflow default: 60). |
| `--memory MEMORY` |  | Override memory per server (single: 400Gi; grouped: 300Gi). |
| `--storage STORAGE` |  | Override storage per server (workflow default: 256Gi). |
| `--name NAME` |  | Workflow name; must start with dex_server_run for automatic discovery. |
| `--enable_cameras` |  | Enable Kit camera capability; omission preserves the workflow YAML default. Workers remain headless. |
| `--disable_cameras` |  | Disable Kit camera capability, overriding the workflow YAML default. |
| `--hf_token` |  | Mount the hf-token OSMO credential so the server can fetch an experiment's hf:// asset trees (the dex Kuka-Allegro/Rizon-Sharpa recipe configs); register it once with osmo credential set hf-token --type GENERIC --payload-file token=<file>. |
| `--dex_scale_branch BRANCH` |  | Override the dex-scale server checkout branch; omitted preserves the workflow default. |
| `--multinode` |  | Use the grouped workflow: eight servers, four GPUs each by default (32 GPUs total). |
| `--workflow WORKFLOW` |  | Use a custom workflow YAML instead of the bundled single-server or --multinode workflow. |

### `dex_scale osmo submit`

Start headless DexScaleServers on OSMO (submit is an alias). Returns after submission; run 'osmo connect' once the workflow is running.

| Argument | Default | Meaning |
|---|---|---|
| `--pool POOL` |  | OSMO pool name. |
| `--image IMAGE` |  | Your Isaac Lab/Sim, stage-reuse and RDMA runtime image. Required for bundled workflows; build with docker/build_rdma_image.sh --base BASE_IMAGE --tag IMAGE. A custom --workflow may supply its own default. |
| `--num_gpus NUM_GPUS` |  | Override GPUs per server, with one headless worker per GPU (workflow default: 4). |
| `--cpu CPU` |  | Override CPUs per server (workflow default: 60). |
| `--memory MEMORY` |  | Override memory per server (single: 400Gi; grouped: 300Gi). |
| `--storage STORAGE` |  | Override storage per server (workflow default: 256Gi). |
| `--name NAME` |  | Workflow name; must start with dex_server_run for automatic discovery. |
| `--enable_cameras` |  | Enable Kit camera capability; omission preserves the workflow YAML default. Workers remain headless. |
| `--disable_cameras` |  | Disable Kit camera capability, overriding the workflow YAML default. |
| `--hf_token` |  | Mount the hf-token OSMO credential so the server can fetch an experiment's hf:// asset trees (the dex Kuka-Allegro/Rizon-Sharpa recipe configs); register it once with osmo credential set hf-token --type GENERIC --payload-file token=<file>. |
| `--dex_scale_branch BRANCH` |  | Override the dex-scale server checkout branch; omitted preserves the workflow default. |
| `--multinode` |  | Use the grouped workflow: eight servers, four GPUs each by default (32 GPUs total). |
| `--workflow WORKFLOW` |  | Use a custom workflow YAML instead of the bundled single-server or --multinode workflow. |

### `dex_scale osmo connect`

Add running dex_server workflows to the registry and start their port forwards. Registered servers keep their local ports; only new workflows get ports.

| Argument | Default | Meaning |
|---|---|---|
| `--workflow NAME` |  | Only these OSMO workflow names (e.g. dex_server_run_multi-76); each must be running. Default: every running dex_server_run* workflow. |
| `--no_start` |  | Update the registry only; start the forwards later with 'osmo start'. |

### `dex_scale osmo start`

Start port forwards for registered servers (no discovery).

| Argument | Default | Meaning |
|---|---|---|
| `--workflow NAME` |  | Only servers of these workflows. Default: every registered server. |

### `dex_scale osmo reconcile`

Compare the server registry with the live port-forward tunnels and running workflows: MISMATCH (row points at another pod than its tunnel), UNREGISTERED (tunnel with no row), GHOST (row for a workflow that is not running), DOWN (running workflow, tunnel died). Exit 1 while disagreements remain.

| Argument | Default | Meaning |
|---|---|---|
| `--fix` |  | Rewrite MISMATCH rows to their tunnel and add UNREGISTERED tunnels. |
| `--prune` |  | Drop GHOST rows. |
| `--force_drop NAME` |  | Remove exact registry row names without stopping tunnels or workflows. Use separately from --fix/--prune. |

### `dex_scale osmo consolidate`

Make the registry and tunnels match running OSMO workflows: prune rows of dead workflows, repair mismatched rows, register new workflows, start missing tunnels.

### `dex_scale osmo disconnect`

Stop all port forwards.

### `dex_scale osmo status`

Show port-forward status.

### `dex_scale osmo dataset`

Download an OSMO dataset onto a running dex_server (uses 'osmo data download' with OSMO CLI 6.4.x over run_script). Useful when the dataset wasn't declared as a submit-time input.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Local dataset directory name (e.g. my-dataset). |
| `--uri URI` |  | Storage URI (e.g. s3://bucket/data/); bare dataset names are unsupported. |
| `--target TARGET` |  | Absolute PARENT directory on the remote. The download runner creates a <name>/ wrapper inside, so the dataset itself lands at <target>/<name>/. Defaults to /workspace. |
| `--symlink_to SYMLINK_TO` |  | Optional absolute path on the remote where a symlink to the downloaded asset should be created, without '..' components (e.g. /dex_ws/my-project/data/my-dataset). |
| `--symlink_subpath SYMLINK_SUBPATH` |  | Relative sub-path without '..' inside the downloaded dataset that --symlink_to should point at (e.g. 'data'). Combined with <target>/<name> to form the link's target. |
| `--servers SERVERS` |  | Server address(es) to download to. Required — datasets must land on the specific server that will use them, so there's no sensible default. Use 'dex_scale status' to list available servers. Pass multiple to mirror the dataset onto each (e.g. multi-node training). |
| `--wait WAIT` |  | Block this many seconds before returning. Default: return immediately after submitting (poll via 'dex_scale status'). |

## `dex_scale policy`

Local policy library — record + browse policies from W&B runs. Entries live at $DEX_SCALE_POLICY_LIBRARY/<task>/<name>.yaml (default ~/.cache/dex_scale/policy_library) and point to W&B checkpoint URIs (no bytes duplicated unless `add --snapshot` freezes one).

| Action | Purpose |
|---|---|
| `add` | Promote a run or a --file checkpoint to the library. Run entries include W&B summary metrics; --file entries describe only the selected checkpoint. |
| `list` | List library entries. |
| `show` | Print one entry's yaml. |
| `remove` | Delete an entry. |
| `clear` | Delete every entry (or one task's). |

### `dex_scale policy add`

Promote a run or a --file checkpoint to the library. Run entries include W&B summary metrics; --file entries describe only the selected checkpoint.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Library entry name (e.g. tube_32768_v1). |
| `--wandb_run WANDB_RUN` |  | W&B run URL or wandb:<entity>/<project>/<id>. Records the trained-out (latest) checkpoint unless --best_group or --file is given. |
| `--best_group GROUP` |  | Record the run's best checkpoint for one Best/<GROUP> bucket (e.g. adr50) instead of the trained-out checkpoint. |
| `--file PATH` |  | Freeze this exact .pth run file with --snapshot. Use its full W&B run-file path, or a unique filename. Cannot be combined with --best_group. |
| `--snapshot` |  | Freeze the checkpoint: copy the trained-out (or --best_group / --file) .pth plus the run's configs/dex_rl_exp.yaml and dex_scale_launch_config.yaml into an immutable W&B model artifact named after the entry, record its md5 / size / update counter, and point the entry's checkpoint at wandb-artifact://<entity>/<project>/<name>:vN/nn/<file> instead of the run, whose latest_*.pth keeps changing while it trains. The source run stays recorded as source_run. |
| `--task TASK` |  | Override task ID (defaults to the run's task, task_id, or first tasks entry; required if none is available). |
| `--parent PARENT` |  | Optional: parent library entry this improved on. |
| `--notes NOTES` |  | Optional free-form notes. |
| `--force` |  | Overwrite an existing entry with the same name. |

### `dex_scale policy list`

List library entries.

| Argument | Default | Meaning |
|---|---|---|
| `--task TASK` |  | Filter by task ID. |

### `dex_scale policy show`

Print one entry's yaml.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Entry name. |

### `dex_scale policy remove`

Delete an entry.

| Argument | Default | Meaning |
|---|---|---|
| `name` |  | Entry name. |

### `dex_scale policy clear`

Delete every entry (or one task's).

| Argument | Default | Meaning |
|---|---|---|
| `--task TASK` |  | Only clear this task's entries. |
| `--force` |  | Skip the confirmation prompt. |

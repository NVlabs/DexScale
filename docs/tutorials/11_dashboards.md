# Cluster dashboards

Use the terminal or browser dashboard to connect a job's progress to its learner,
rollout assignments and server capacity. The walkthrough starts with monitoring,
then explains the scope of the browser's rollout controls.

**Prerequisites:** a reachable DexScaleServer and an experiment from
[the Ant tutorial](02_first_training_ant.md) or a longer run. The control
installation includes Flask and Rich as base dependencies; no dashboard extra
is required. Follow the [installation guide](../getting-started/installation.md). Examples use
`localhost:9000`.

```{raw} html
<figure class="dex-screenshot">
  <img src="../../../_static/media/dashboard.webp" alt="DexScale Jobs dashboard showing experiment cards with reward, throughput, iteration progress, learner and rollout assignments" width="1920" height="850">
  <figcaption>The Jobs view from the project's dashboard recording, captured on 20 November 2026. Metrics and controls reflect that capture.</figcaption>
</figure>
<details class="dex-transcript" id="dashboard-walkthrough">
  <summary>Watch the recorded dashboard walkthrough</summary>
  <video controls playsinline preload="none" poster="../../../_static/media/dashboard.webp" aria-label="Recorded navigation through DexScale servers, jobs, agent activity and policy library">
    <source src="../../../_static/media/dashboard.mp4" type="video/mp4">
    <a href="../../../_static/media/dashboard.mp4">Watch the dashboard recording</a>.
  </video>
</details>
```

## Understanding the Architecture

A DexScaleServer manages server scripts, GPU claims and persistent simulator workers.
An orchestrator assigns rollouts and starts learners. Each worker executes one
script at a time; multiple workers can run different tasks when their schemas
are compatible with the experiment.

Server, learner and worker processes have separate import state. This does not
mean each worker has a separate Python installation. See the
[architecture overview](../concepts/architecture.md) for process and library
ownership.

## Terminal Dashboard

Start with an explicit server:

```bash
dex_scale dashboard --servers localhost:9000
```

The terminal view refreshes every five seconds by default. Compare its job name,
GPU assignment and progress with a one-shot status check in another terminal:

```bash
dex_scale status --servers localhost:9000
```

### What Each Column Means

| Display | Interpretation |
| --- | --- |
| Reward | The latest learner-reported reward summary; it is not a separate evaluation |
| FPS | The learner's reported throughput field; inspect the metrics reference before equating it with simulator FPS or unique training samples |
| Progress | Reported iteration relative to the configured iteration budget |
| GPUs and rollouts | Server claims and orchestrator assignments |
| Missing values | Metrics have not arrived or are unavailable; inspect job logs before diagnosing failure |

Press `Ctrl+C` to close the terminal dashboard. This stops the viewer, not the
experiment. To change the terminal refresh interval:

```bash
dex_scale dashboard --servers localhost:9000 --refresh 2
```

The terminal view groups records by timestamped run name on each server, so
concurrent runs of the same experiment remain separate. Claimed GPUs belong to
that run's row; `starting...` appears only before its orchestrator record arrives.
Multi-node runs still have one row per server, so row count is not a count of
independent runs.

Launch checks rollout GPUs against worker-pool slots and learner GPUs against
the server's cached GPU inventory and `CUDA_VISIBLE_DEVICES`. A learner-only
GPU does not need a simulation worker. Successful inventory queries are cached;
an unavailable boot query is retried on the next server-state request, including
launch validation. A still-unavailable inventory reports its query errors and refuses
validation. An unsupported visibility selector also refuses validation.
Visibility masks must use either ordinals or GPU UUIDs throughout; SMI ordering
does not reliably identify which UUID corresponds to a CUDA ordinal in a mixed mask.

## Web Dashboard

Browser control requests must come from the dashboard's own origin (the same
scheme, host and port). Cross-origin control requests are rejected before they
reach job or OSMO operations. Non-browser clients without browser origin headers
remain supported; this check does not authenticate those clients.
Request hostnames must also match a loopback host or the configured bind address,
so an unrelated hostname cannot rebind to the local listener.

```bash
dex_scale dashboard --web --servers localhost:9000 --port 8080
```

Open `http://127.0.0.1:8080` in your browser. The dashboard binds to loopback by
default. For a remote dashboard host, forward the port with
`ssh -L 8080:127.0.0.1:8080 USER@HOST`, then open the same local URL.

Use `--host ADDRESS` with a specific IP address or hostname to bind another
interface explicitly, and open the dashboard using that address. Wildcard binds
(`0.0.0.0` or `::`) accept only loopback hostnames. The dashboard includes unauthenticated controls, including
workflow cancellation using the dashboard host's credentials. Anyone who can
reach the listener can use them; expose it only through trusted access.

The default host and origin checks do not support a reverse proxy that forwards
its public `Host` or `Origin` unchanged: those requests receive HTTP 403.
The SSH tunnel above preserves the dashboard's origin and needs no proxy
configuration. Do not disable these checks to make an arbitrary public hostname
reach a loopback listener.

When launching a W&B-enabled experiment from the Tasks tab, enter
`wandb.entity=YOUR_ENTITY` in the launch modal's Overrides field, replacing
`YOUR_ENTITY` with your W&B username or team, or enter `wandb=null` to disable
logging. The shipped placeholder is refused. The modal's launch acknowledgement
starts the CLI process; check the run's status and logs to confirm training starts.

### Job Cards

Find the same run you inspected in the terminal. Check its task names, learner
progress, assigned rollouts and environment count. For multi-node runs, the web
view merges entries by run name and prefers the host with learner metrics.
Reward, throughput and an ETA describe reported training progress; none replaces
a completed-run check or policy evaluation.

### Which controls are connected?

The current **Pause Learner / Resume Learner** button changes its label only;
it does not send a request to the learner. Use the CLI's
[learner stop/start procedure](../guides/learner-lifecycle.md) when you need to
replace learner allocations while keeping rollout scripts loaded. That operation
discards replay and is not a consumption-only pause.

**Policy Preview** shows the run's latest evaluation, score history and recorded
clips. The **Evaluation** tab collects these results across runs; **Evaluate now**
requests checkpoint evaluation on an eligible idle worker. **Record clip** uses an
experiment's configured recorder and is separate from a scored evaluation. An empty
preview means no evaluation has been recorded yet. See the
[evaluation service](../evaluation_service_design.md) for configuration and worker
requirements.

The separate **Policy Player** plays a checkpoint on the recorder worker supplied
when starting the dashboard:

```bash
dex_scale dashboard --web --servers localhost:9000 --recorder HOST:WORKER_PORT
```

Use that recorder worker's own HTTP endpoint, not the DexScaleServer port. The
player is disabled without `--recorder`; it does not choose a recorder from the
server list. The worker must have the required visualizer and camera capability.
Playback is not a training run or a scored evaluation.

### Aggregate Metrics Bar

The summary combines the displayed jobs' throughput and environment counts with
server/worker availability. Use it to spot missing workers and stalled jobs.
A sum of learner throughput fields is not a hardware utilization measurement or
a cross-task policy-quality score. Read [data-plane metrics](../data_plane_metrics.md)
for the distinctions between claimed, drawn and unique transitions.
The web view merges a multi-node run into one representative job entry; its
rollout and environment fields are not a sum of all node-local assignments.
Inspect each server's state when checking total collection capacity.

### Server Cards

Inspect the server's workers, active jobs and dependency branches. If a worker
is starting or busy, reconcile that with the job's assignments before launching
more work. The server view and worker-detail view help locate a process; use
[logs and script exit states](09_monitoring_experiments.md) for the failure itself.

### Multi-Task Rollout Bars

Rollout bars show how many workers are assigned to each task. They describe
collection allocation, not a measured distribution of samples consumed by the
learner. Worker rates, replay sampling and flow control affect the actual data
mixture.

### Add Rollout Task (Interactive)

The browser's **+ Add Rollout Task** control still invokes the retired
`--experiment_name` CLI option and does not pass the selected server. Removal has
a backend route but no browser control. Use the current
CLI instead, after completing [multi-task training](08_multi_task_training.md) and
checking the experiment's task/schema constraints:

```bash
dex_scale rollout status RUN_NAME --servers localhost:9000
dex_scale rollout add RUN_NAME --task REGISTERED_TASK --gpu cuda:0 --servers localhost:9000
dex_scale rollout remove RUN_NAME --worker_id 3 --servers localhost:9000
```

Replace the run, task, GPU and worker ID with the actual values. Select the owning
server for a fixed job; for an elastic job, select its coordinator and use
`--server HOST:PORT` to place the collector remotely. Check the response, assignment
and worker logs before judging learner progress. Keep collection on each learner
node; see the [elastic node-removal limitation](../elastic_learners.md).

The request does not rebuild the learner's model, replay schema or DDP topology.
An available button is not a guarantee that any task or override can join a
running learner. Changed observation/action structures require a compatible new
experiment. Remove a rollout deliberately through the supported control; do not
interpret a missing card as proof that a worker stopped.

## How Metrics Flow

The learner writes a small `metrics.json` under its run directory. DexScaleServer
includes that state in its job report, and the dashboard polls the server.
The basic metrics view reads structured state rather than parsing logs.
Worker detail, history and other browser views make additional requests.

The web view polls every five seconds; `--refresh` changes only the terminal
dashboard. If progress seems stale, compare the dashboard with `server state`
and learner logs. Refreshing the page cannot repair a stopped producer or
failed connection.

## History and the local policy library

History reads up to 50 recent `orchestrator.json` files per reachable server and
merges entries by run name. Its **COMPLETED** label currently means the recorded
orchestrator PID was not found among that server's running scripts. It does not
check the exit code, update budget or final checkpoint marker; stopped and failed
runs can receive the same label. Follow the
[completion checks](09_monitoring_experiments.md#check-completion-and-preserve-evidence)
before retaining a result. History responses are cached for 30 seconds; its
Refresh control requests a fresh snapshot.

Policy Library reads YAML entries from the dashboard host's local checkout.
It does not aggregate the connected servers' libraries. Add and inspect entries
with the [policy-library workflow](15_policy_library.md) on that same host.

## Options

```bash
dex_scale dashboard --servers localhost:9000 localhost:9001
dex_scale dashboard --web --servers localhost:9000 localhost:9001 --port 3000
```

An explicit `--servers` list stays fixed until the dashboard restarts. Without
that flag, the web dashboard repeats server discovery on status polls, so updated
OSMO registry entries appear without restarting the viewer. Its **consolidate**
control reconciles registry entries and port forwards; it does not launch training.

## OSMO

After [connecting OSMO servers](07_training_on_osmo.md), pass the forwarded
addresses explicitly. Remote monitoring uses those connections; use the CLI for
rollout changes as described above. Closing the
viewer or tunnel does not request experiment shutdown.

## When to Use What

| Tool | Use |
| --- | --- |
| Terminal dashboard | Continuous status over SSH |
| Web dashboard | Job/server inspection, evaluation and recorder controls |
| `dex_scale status` | A one-shot server/job snapshot |
| `dex_scale logs` and `server scripts` | Diagnose output and process exit state |
| W&B, when enabled | Persistent metrics and uploaded run artifacts |

Continue with [monitoring and completion evidence](09_monitoring_experiments.md)
or [multi-task training](08_multi_task_training.md) before changing collection.

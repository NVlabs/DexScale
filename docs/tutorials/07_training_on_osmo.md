# Training on OSMO from a local CLI

Once a DexScaleServer is forwarded locally, the same `dex_scale launch`, `status`,
`logs` and lifecycle commands operate on the remote workers. The local machine
coordinates HTTP requests; simulation, learner processes and GPU data remain
on the remote node.

First complete [Starting DexScaleServers on OSMO](06_starting_dex_servers_on_osmo.md).
Use the address printed by `dex_scale osmo connect` in the commands below.

## Launch against the installed workspace

The OSMO task installs the selected application repositories before starting
DexScaleServer and exposes the selected Dex checkout's `src/` on `PYTHONPATH`,
inherited by its workers and learners. Use `--skip_setup` to preserve those versions and set
`deps_root` to the remote workspace:

```bash
dex_scale launch experiment.py --servers localhost:8000 \
  --skip_setup --set deps_root=/dex_ws --wait
```

The experiment file is loaded locally. Its task arguments are sent to the
remote orchestrator; any referenced environment, learner or rollout files and registration
scripts must exist in the remote workspace or be explicitly uploaded. A path
under your local `/home/.../Development` is not a remote path.

`--skip_setup` skips dependency mutation; rollout registration scripts declared
by the experiment still execute. The server's mounted W&B credential is inherited
by learners. An explicit local `WANDB_API_KEY` overrides it when the experiment
enables W&B.

Replace any `wandb.entity` placeholder in the experiment, or pass
`--set wandb.entity=your_username_or_team`. The experiment's explicit entity
takes precedence over `WANDB_ENTITY` on the server. Teacher checkpoint
placeholders also need real references before launch.

`--wait` retries a disconnected HTTP tunnel for up to 60 seconds. If contact
cannot be restored, it exits nonzero because completion cannot be verified;
the remote experiment may still be running. Reconnect before inspecting or
stopping it. A submitted script that disappears from the server registry also
fails the wait, including after `dex_scale stop`; absence is not successful
completion. Signal-terminated ranks produce nonzero shell-style exit codes.

`dex_scale setup` is intended for deliberate source changes: it fetches and
pulls configured dependency branches and updates import paths. To start new
servers with different application revisions, change the workflow's repository
parameters. Bundled workflows have no image default: pass your runtime image with
`--image`. To replay an old run, pin its application revisions and pass its image
digest with `--image` when starting servers.
The selected dex-scale checkout must support the helper's `--patch-only` mode;
use the matching older workflow and image when replaying earlier revisions.
Startup applies the native patch from the selected checkout; compatible patch
changes need no image rebuild. Rebuild when changing the simulator stack.

## Run a small fresh/reuse smoke

Save this local file as `ant_smoke.py`:

```python
from dex_scale.cluster.config import ExperimentConfig, NodeConfig, WandbConfig

config = ExperimentConfig(
    name="osmo_ant_smoke",
    tasks=["Isaac-Ant-Direct"],
    learner="dex_rl", rollout="dex_rl",
    deps_root="/dex_ws",
    per_node=NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=512,
        learner_batch_slots=512,
        replay_buffer={"capacity_slots": 512, "learner_read": "zero_copy"},
    ),
    task_args={
        "algorithm": "ppo",
        "algo_cfg.num_updates": 10,
        "algo_cfg.minibatch_size": 1024,
    },
    wandb=WandbConfig(project="dex_scale_ci", entity="<your-wandb-entity>"),
)
```

Run two experiments on the same persistent worker:

```bash
dex_scale launch ant_smoke.py --servers localhost:8000 \
  --skip_setup --physics physx --rollout_stage fresh --wait
dex_scale launch ant_smoke.py --servers localhost:8000 \
  --skip_setup --physics physx --rollout_stage reuse --wait
```

Both should finish ten updates and write a final checkpoint. After the first
experiment, the worker retains the simulation. The second builds new environment
wrappers while adopting compatible simulator state. Inspect the worker logs for
reuse and check that the worker PID is unchanged. Repeat with `newton_mjwarp`:
start with `fresh` when changing physics, then run another `reuse` experiment.
This validates transport and startup; ten updates do not measure learning quality.

For a Dextrah smoke, use a Dextrah experiment whose registration scripts and
objects are present in the remote workspace. Keep task-specific
Newton settings from its recipe; selecting a generic physics preset can replace those
settings. Missing external datasets must be provisioned before launch.

## Select physics and rendering

Selections belong to experiments, with launch overrides available per worker:

```bash
dex_scale launch experiment.py --servers localhost:8000 --skip_setup \
  --physics 0:0:physx 1:0:newton_mjwarp \
  --enable_cameras 0:0:rtx 1:0:newton_renderer
```

Each slot must be used by the experiment and each task must declare the preset.
The server must have been submitted with boolean `--enable_cameras` before an
RTX request. These launch flags require names; they do not change worker startup
capabilities. Omission preserves the experiment's `NodeConfig` selections and the
task's defaults.

## Multi-node learners

An experiment with a `per_node` list needs one entry per selected server:

```bash
dex_scale launch multi_node_experiment.py \
  --servers localhost:8000 localhost:8001 \
  --skip_setup --set deps_root=/dex_ws --wait
```

Server order supplies node ranks: the first address is node zero. The launcher
discovers that server's internal IP and uses torchrun's **c10d rendezvous**
with the configured node count. Every node must reach that IP and
the job's selected rendezvous port (`master_port=0` by default; an explicit
`--set master_port=8911` requests a fixed port). The rank-0 server selects and
probes the automatic port before all nodes receive it. This
also requires any bootstrap hostname advertised by torchrun to resolve between
nodes. Separate allocations with unresolvable pod hostnames failed this step;
that deployment case remains unresolved. Use the grouped server workflow.

The localhost forwards carry control traffic; NCCL and Gloo communicate between
remote nodes directly. The server workflows set `GLOO_SOCKET_IFNAME=eth0` for
CPU coordination. Verify that this interface and NCCL's configured interfaces
are reachable on the cluster. All nodes must
run matching installed package builds and compatible environment configurations;
the learner cohort currently has fixed size. Dynamic learner membership is not
implemented by these lifecycle controls.
The templates require an active InfiniBand port and forbid NCCL's TCP fallback.
If allocations have different RDMA
device access, investigate their capabilities and workflow settings before
retrying. See [RDMA requirements](06_starting_dex_servers_on_osmo.md#nccl-transport).
For cross-host validation, also [verify the physical node names](06_starting_dex_servers_on_osmo.md#verify-physical-hosts);
separate server allocations can run on the same host.

## Monitor and control

For the web dashboard's workflow links, set `DEX_OSMO_URL_BASE` to your site's
HTTP(S) workflow URL prefix (without a query or fragment) before starting the dashboard:

```bash
export DEX_OSMO_URL_BASE="https://osmo.example.com/workflows"
dex_scale dashboard --web
```

An initial OSMO fleet without this setting fails at startup. If discovery later
adds OSMO servers to a local-only dashboard, it reports the missing setting;
set it and restart the dashboard. Local-only dashboards do not require it.

```bash
dex_scale status --servers localhost:8000
dex_scale logs osmo_ant_smoke --servers localhost:8000 --tail 200
dex_scale server errors localhost:8000
dex_scale learner status EXPERIMENT_NAME --servers localhost:8000
```

`status` queries servers concurrently with a 10-second HTTP request timeout.
An unreachable result means the query failed, not that training stopped. For
cold worker startup, use `wait_ready --timeout 900` rather than a status snapshot.

W&B receives the launch configuration and learner metrics. Use the URL printed
by the learner. A successful bounded dex-rl run writes `final_checkpoint.txt`;
an interrupted run may save a recovery checkpoint without a completion marker.

For an intentional learner replacement while keeping rollout scripts loaded,
use `dex_scale learner stop`, then `start --checkpoint PATH`, or `restart`.
The checkpoint must exist on every learner node, and commands must address the
full server cohort. See [learner lifecycle controls](../learner_lifecycle_design.md).
These operations replace buffer and policy allocations; they are not a consumption
pause.

## Retrieve artifacts and clean up

```bash
RUN_NAME='paste-the-exact-timestamped-run-name'
dex_scale stop "$RUN_NAME" --servers localhost:8000
dex_scale server checkpoint_pull localhost:8000 "$RUN_NAME" ./evaluation-checkpoint \
    --checkpoint_name ACTUAL_CHECKPOINT.pth --uri s3://BUCKET/checkpoint_pulls
osmo workflow cancel WORKFLOW_ID
dex_scale osmo disconnect
```

Replace the checkpoint filename and storage URI with the values for your deployment.
`--uri` names storage that both the pod's and your OSMO credentials can write and
read: the pod uploads the file with `osmo data upload` under a fresh sub-prefix and
the command downloads it with `osmo data download`. Uploaded objects remain in
storage after both successful and failed pulls; the command prints their exact
prefix. Use a dedicated transfer prefix with a storage lifecycle rule to expire
them. The helper transfers the
named file; retrieve its required configuration and sidecars as described in
[policy evaluation](03_playing_policies.md).
Alternatively retrieve checkpoints from W&B. Copy artifacts before canceling the
workflow; container-local logs and checkpoints are not persistent storage.
`disconnect` closes all tracked forwards and leaves workflows allocated until
canceled.

For explicit file transfer, `dex_scale server rsync HOST:PORT LOCAL_PATH REMOTE_PATH`
uses the workflow/task mapping established by `osmo connect`. OSMO CLI
`6.3.1.3326e42b` was observed returning success while leaving empty remote
directories ([upstream issue](https://github.com/NVIDIA/OSMO/issues/1212)).
Verify destination file sizes and SHA256 hashes after upload; the wrapper only
reports the upstream exit code. Use a CLI containing the
[upstream fix](https://github.com/NVIDIA/OSMO/commit/5ce4e977f25a7636311a5254f6de54480068443f),
or provide required files through workflow setup. Repository installation at
task startup needs no rsync.
Changing imported source files does not update a running worker's modules;
restart workers when code changes.

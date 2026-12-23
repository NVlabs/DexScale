# Starting DexScaleServers on OSMO

Start persistent DexScaleServers remotely, then use the local `dex_scale` CLI through
HTTP port forwards. Each OSMO task uses your supplied runtime image,
clones and installs the selected application repositories, applies dex's patches
to the base image's unpatched Isaac Lab and Warp and then dex-scale's stage-reuse
patch to Isaac Lab, then starts its DexScaleServer and worker pool.

## Image and access prerequisites

Build the RDMA runtime layer on the compatible Isaac Lab 3.1.0 image, which
includes Isaac Sim. Use the digest pinned in the
[README](../../README.md#container). Use your own registry tag for `RUNTIME_IMAGE`, and log in
to that registry before pushing:

```bash
BASE_IMAGE=nvcr.io/nvidia/isaac-lab:3.1.0@sha256:ebb5720b0da15bd47cc579541c08b05ec37fd7c82a19a91bb5e5ad4114dce478
RUNTIME_IMAGE=registry.example.com/team/dex-scale:stage-reuse-runtime
./docker/build_rdma_image.sh --base "$BASE_IMAGE" --tag "$RUNTIME_IMAGE"
# If the image needs uploading for remote workers, push to your own registry.
docker push "$RUNTIME_IMAGE"
```

The push is optional when the image is already available to the selected OSMO
workers. The [Docker build guide](../../docker/README.md) describes compatible
bases and the build checks. Bundled workflows require an explicit `--image`;
a custom `--workflow` may supply its own image default. OSMO task setup selects
repository revisions and installs dex-scale, dex-rl and task dependencies under
`/dex_ws` before starting any workers. The base image's Isaac Lab is unpatched:
startup applies dex's patches from the dex clone, then the stage-reuse patch from
the dex-scale clone, skipping each one already applied. A mismatch
fails before workers boot.
Lab's editable install serves the changed sources;
startup does not rerun the Lab installer.

Both fresh and reuse requests require the patch: successful persistent workers
retain their simulation when a script finishes. See
[installation requirements](../../patches/README.md) for patch applicability
and simulator validation coverage.

Check access without displaying credentials:

```bash
osmo version
osmo pool list
osmo credential list
```

Your OSMO account needs access to the selected pool and image registry; the
application source comes from public GitHub repositories. Cold asset-tree fetches
use the public `nvidia/dex-assets` Hugging Face dataset without requiring a token. Both workflows
mount `wandb` at `/tmp/wandb` for `WANDB_API_KEY`. The optional `--hf_token` flag mounts
`hf-token` at `/tmp/hf-token`; startup sets `HF_TOKEN_PATH` when that credential is present.
Create the `wandb` credential and, if using `--hf_token`, the optional Hugging Face
credential from protected local files:

```bash
osmo credential set wandb --type GENERIC \
  --payload-file api-key=/path/to/protected/wandb-key
osmo credential set hf-token --type GENERIC \
  --payload-file token=/path/to/protected/hugging-face-token
```

An experiment whose `asset_trees` pin `hf://` roots (the dex Kuka-Allegro and
Rizon-Sharpa recipe configs) fetches them from the public `nvidia/dex-assets` Hugging Face
dataset on a cold server. To use an optional token, register an `hf-token` credential once
and submit with `--hf_token`, which mounts it at `/tmp/hf-token`:

```bash
osmo credential set hf-token --type GENERIC \
  --payload-file token=/path/to/protected/hf-token
dex_scale osmo serve --pool <pool> --hf_token
```

Credentials are mounted at runtime and are not embedded in the image or YAML.
The moving tag requires the same registry pull access as a digest in this repository.
To replay an old run, pass that run's image digest with `--image` and pin its
application revisions. Use a new immutable tag for each custom image build.

## Submit one server

From the dex-scale repository:

```bash
dex_scale osmo serve \
  --pool <your-pool> \
  --image "$RUNTIME_IMAGE" \
  --name dex_server_run_smoke
```

This requests one server with **four GPUs, 60 CPUs, 400 GiB memory and 256 GiB
storage**, and starts one headless worker on each GPU. The workflow supplies the
resource defaults. Optional `--num_gpus`, `--cpu`,
`--memory` and `--storage` flags override only the values supplied. For example,
`--num_gpus 2 --cpu 30 --memory 200Gi --storage 128Gi` requests a smaller server.
`--num_gpus` sets both the allocation and worker GPU list. CPU, memory and storage
are per server and must fit the pool's per-GPU limits.

`--pool` and `--image` are required for bundled workflows. `dex_scale osmo submit`
remains an alias for `serve`.
The command returns after OSMO accepts the workflow; allocation and workspace
setup continue remotely. Connect after the workflow is running, then use
`dex_scale wait_ready` to check the worker pools before launching experiments.

The common entry script is [start_dex_server.sh](../../scripts/osmo/start_dex_server.sh).
It checks InfiniBand access, installs the application workspace and starts
DexScaleServer with `DEX_SCALE_DEPS_ROOT=/dex_ws`. `/dex_ws/dex/src` is
prepended to the inherited `PYTHONPATH`, so `dextrah` is importable with `launch --skip_setup`.
A dex checkout without `src/dextrah` is refused. Select the matching
`release/1.1.0` branch for the coordinated release.
Existing application branches are updated with fast-forward-only merges; a
divergent checkout fails startup instead of silently installing an older revision.
Gloo uses `GLOO_SOCKET_IFNAME=eth0`
for CPU coordination. NCCL uses each template's configured interfaces and RDMA stack.
Verify that those settings match the cluster's reachable interfaces.

### Select application revisions

Repository selections remain in each workflow's `default-values`. Both server
templates select these lifecycle branches:

| Repository | Workflow parameter | Default branch |
|---|---|---|
| dex-scale | `dex_scale_branch` | `release/1.1.0` |
| dex-rl | `dex_rl` | `release/1.1.0` |
| dex | `dex_branch` | `release/1.1.0` |
| fabrics-sim | `fabrics_branch` | `release/1.1.0` |

Other dependency repositories keep their existing refs. Publish matching application branches before
submitting these workflows; a local branch is not available inside a remote task. To override
selections, submit directly with OSMO's string parameters, or edit a copy of the
workflow and select it with `dex_scale osmo serve --workflow PATH`:

```bash
osmo workflow submit scripts/osmo/dex_server_run.yaml \
  --pool <your-pool> \
  --set-string image="$RUNTIME_IMAGE" dex_scale_branch=YOUR_DEX_SCALE_REF dex_rl=YOUR_DEX_RL_REF
```

The remaining repository parameters are `fabrics_branch` and `dex_branch`
(which ships `dex_tensors` in its tree). Use commit revisions for
repeatable application installs.
Startup checks and applies the selected dex-scale clone's native patch against
the image's Isaac Lab sources before starting workers, without reinstalling Lab.
A changed patch must match those sources; an image rebuild is not required.

Startup installs FABRICS with its Hugging Face dependencies. Each experiment declares its
required pinned `asset_trees`, using `recipe_asset_roots` and `fabrics_tree_roots`
for recipe-backed Dex tasks. Launch fetches those trees into each server's
Hugging Face cache, including with `--skip_setup`; a cached tree needs no
download. See the [local training example](04_dextrah_local_training.md).
For W&B logging, set the experiment's required `wandb.entity`, either in its
configuration or with `dex_scale launch ... --set wandb.entity=YOUR_ENTITY`.
The API key comes from the mounted credential.

### NCCL transport

The server templates require InfiniBand. Before starting DexScaleServer, each task
queries its verbs devices and requires an accessible, active InfiniBand port
matching the configured `mlx5` adapters. Missing device access or an inactive
port fails the task immediately.

Both templates set `NCCL_NET="NCCL RDMA Plugin v8"`, the network name exported by
the bundled HPC-X plugin. Learner initialization fails if that network cannot
initialize; it cannot silently fall back to TCP. `NCCL_SOCKET_IFNAME=eth0`
remains available for bootstrap, and local GPU P2P selection is unchanged.
Do not enable the `DEX_SCALE_DEV_NCCL` development fallback in these workflows.

Startup checks local device access, not connectivity between nodes. Every server
in a learner cohort still needs compatible RDMA connectivity. Use the grouped
multi-task template for a multi-node deployment.

If collective initialization fails, check that each allocation exposes the
required `/dev/infiniband` devices, that NCCL's configured devices and interfaces
exist, and that the RDMA plugin's dependencies resolve. Check memory-lock
capabilities as well. Correct missing allocation capabilities or mismatched
workflow settings before retrying.

### Camera capability

Add `--enable_cameras` to **serve** when later experiments need Kit/RTX cameras:

```bash
dex_scale osmo serve --pool <your-pool> --image "$RUNTIME_IMAGE" --enable_cameras
```

This is a boolean worker startup capability. Workers remain headless. Physics
and the camera renderer belong to the experiment, selected later with
`dex_scale launch --physics NAME --enable_cameras NAME`. For example, an Ant
experiment can select `--physics physx --enable_cameras rtx` if the task declares
those variants. Renderer names include `rtx`, `isaacsim_rtx` and
`newton_renderer`; `ovrtx` is not supported in Kit workers.

A running worker cannot gain Kit camera capability. Restart its pool with the
capability enabled before requesting RTX. Different physics or renderer
selections require a fresh simulation when stage reuse is requested.

## Submit multiple peer servers

`--multinode` selects the multi-server template, placing eight peer tasks in
one OSMO group:

```bash
dex_scale osmo serve --multinode --enable_cameras --pool <your-pool> --image "$RUNTIME_IMAGE"
```

This requests **32 GPUs total**: each server gets four GPUs, 60 CPUs, 300 GiB
memory and 256 GiB storage. Omitted resource flags preserve this template's
defaults, including its different memory request. To change the server count,
copy `scripts/osmo/dex_server_run_multi.yaml`, adjust its `dex-server_N` peer
stanzas, and pass `--workflow PATH` instead of `--multinode`. These flags are
mutually exclusive. Keep exactly one
`lead: true`; it is OSMO scheduling metadata. The order of addresses passed to
`dex_scale launch --servers` determines learner node ranks.

### Verify physical hosts

Separate workflows or server pods can share one physical host. Before calling a
smoke test cross-host, compare each task's `groups[].tasks[].node_name`:

```bash
osmo workflow query WORKFLOW_ID --format-type json \
  | jq -r '.groups[].tasks[] | [.name, .node_name] | @tsv'
```

To place a second server elsewhere, add the first server's actual node name to
its resource spec in a custom workflow, then submit with `--workflow PATH`:

```yaml
workflow:
  resources:
    default:
      # Keep the existing CPU, GPU, memory and storage requests.
      nodesExcluded:
        - FIRST_SERVER_NODE_NAME
```

This is OSMO's [per-resource node exclusion](https://nvidia.github.io/OSMO/release/6.3/user_guide/workflows/specification/resources.html).
Verify the replacement's node after scheduling; excluding a node can leave a
request pending if the remaining hosts lack capacity.

## Connect and check readiness

Submission returns before simulator startup. Inspect the workflow ID returned
by OSMO:

```bash
osmo workflow query WORKFLOW_ID
# Logs stream; bound the observation when running noninteractively.
timeout 15s osmo workflow logs WORKFLOW_ID
```

`RUNNING` means the container is running, not that every worker is ready. Connect
and wait for the worker pool:

```bash
dex_scale osmo connect
dex_scale osmo status
dex_scale wait_ready --servers localhost:8000 --min_workers 4 --timeout 900
dex_scale server status localhost:8000
dex_scale server discover localhost:8000
```

Explicit `submit --name` values must start with `dex_server_run` so automatic
discovery can find them. `connect` discovers your running workflows matching `dex_server_run`,
reads their `run-dex-server` or `dex-server_N` tasks from rendered workflow
specifications, updates
`scripts/osmo/osmo_dex_servers.json`, and starts local forwards from port 8000.
Use the addresses it prints; additional workflows get subsequent ports. The
remote HTTP port is 9000. Local training on port 9000 is independent.
An occupied local port is rejected unless the tracked OSMO process owns its
listener and matches the requested workflow, task and port mapping. A stale
recorded PID does not cause an unrelated process to be stopped. Any failed
tunnel makes `connect` exit nonzero, even when other tunnels start successfully;
successful tunnels remain running.

## Stop the allocation

Stop experiments and retrieve required checkpoints before canceling the OSMO
workflow. Disconnecting a tunnel does **not** release the GPU allocation:

```bash
RUN_NAME='paste-the-exact-timestamped-run-name'
dex_scale stop "$RUN_NAME" --servers localhost:8000
osmo workflow cancel WORKFLOW_ID
dex_scale osmo disconnect
```

`disconnect` stops all forwards tracked by this tool. Keep other active remote
sessions connected when cleaning up a single test.


## Registry discovery and explicit removal

`dex_scale osmo connect` queries the running workflows in one bounded request and registers only
RUNNING server tasks. `--workflow NAME` queries that workflow directly. Existing
rows keep their local ports; newly discovered tasks skip ports occupied by other
local services. Tunnel startup checks the port again before launching a forward.

`dex_scale osmo reconcile --prune` removes entries only when OSMO confirms a
terminal workflow. A timeout or a RUNNING workflow with a missing server is not
proof that its allocation is safe to stop. To remove specific stale rows anyway,
use their exact registry names:

```bash
dex_scale osmo reconcile --force_drop dex-server-multi-76_0 dex-server-multi-76_1
```

This edits only the registry and requires no OSMO request. It does not stop
workflows, jobs, listeners or tunnels. Unknown names fail without changing the
file; use this option separately from `--fix` and `--prune`. A later `connect`
can discover those tasks again if their workflows still run, and `reconcile
--fix` can register any surviving tunnels again.

Continue with [Training on OSMO](07_training_on_osmo.md).

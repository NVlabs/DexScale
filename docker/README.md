# Build the dex-scale runtime layer

`Dockerfile.rdma` is the InfiniBand/RDMA userspace layer for custom runtime builds.
It contains no application source or Lab patches.
The bundled OSMO workflows clone their selected repositories and apply
dex's patches and dex-scale's stage-reuse patch at startup. The base is unpatched.

| Component | Responsibility |
|---|---|
| Supplied base image | Isaac Lab sources, Isaac Sim and their runtime dependencies. |
| `docker/build_rdma_image.sh` | Add and verify RDMA libraries. |
| OSMO task setup | Select application revisions, apply their patch sets and install dependencies. |

## Choose the base image

Use the Isaac Lab 3.1.0 image pinned by digest in the
[Container instructions](../README.md#container). Run that section's
`BASE_IMAGE` assignment and pull command on the build host.

Supply `--base` explicitly. Task startup activates the image's `VIRTUAL_ENV`
before installing the repositories with `uv pip install`. Its editable Lab
sources must accept the selected repositories' patch sets; see
[source requirements](../patches/README.md#prepare-the-source-base).
The default HPC-X bundle targets Ubuntu 24.04, x86_64 and CUDA 12; the base must
support that platform.

Task startup reads Lab's location from `ISAACLAB_PATH` in the public image.
An explicit `ISAACLAB_ROOT` overrides that location for a custom image.
The image build does not patch or reinstall Lab. Patch applicability alone does
not establish simulator or training compatibility.

## Build your runtime image

Both `--base BASE_IMAGE` and `--tag OUTPUT_IMAGE` are required. Replace the
example output registry with your own accessible registry and tag. Log in
to that registry, then run from the dex-scale repository root:

```bash
RUNTIME_IMAGE=registry.example.com/team/dex-scale:stage-reuse-runtime
./docker/build_rdma_image.sh \
    --base "$BASE_IMAGE" \
    --tag "$RUNTIME_IMAGE"
```

For remote OSMO workers, make the image available in a registry they can access.
Optionally add `--push` to publish to your output registry after the checks below
succeed:

```bash
./docker/build_rdma_image.sh \
    --base "$BASE_IMAGE" \
    --tag "$RUNTIME_IMAGE" \
    --push
```

The build verifies the HPC-X archive's SHA256 before extracting it. The Docker
context includes only `docker/`; local training logs and checkpoints are excluded.
Before pushing, the helper starts a short container to check that RDMA dependencies
resolve. This does not launch Isaac Sim or validate training or multi-node
communication. The image runs as root for the RDMA memory-lock requirements
explained in the Dockerfile. Server workflows require an active InfiniBand port
and select the bundled NCCL RDMA network explicitly, refusing TCP fallback.
Every learner node needs compatible RDMA allocation capabilities; see
[RDMA requirements](../docs/tutorials/06_starting_dex_servers_on_osmo.md#nccl-transport).

## Use the runtime image on OSMO

DexScale supplies the build script and workflow source. Build your runtime image
and pass its registry tag or digest explicitly with `--image`; the bundled
single-server and multi-server workflows have no image default. A custom
`--workflow` may define its own image default. Application sources do not need
to be baked into the runtime image. To replay an old run, pin its image digest
and application revisions. Select the original checkout's workflow with
`--workflow /path/to/recorded-checkout/scripts/osmo/dex_server_run.yaml` (or
`dex_server_run_multi.yaml` for multiple nodes). Its adjacent startup script is
uploaded with it; changing directories alone does not change the installed CLI's
default workflow.

```bash
dex_scale osmo submit \
    --pool YOUR_POOL \
    --image "$RUNTIME_IMAGE"
```

At startup the workflows clone the selected repositories into `/dex_ws`, install
their dependencies together, apply Dex's patches followed by dex-scale's
stage-reuse patch and start DexScaleServer. These bundled workflows install Dex
and fabrics-sim to support Dex recipes as well as standalone Isaac Lab tasks.
An already applied stage-reuse patch is skipped; a source mismatch fails before workers boot.
Lab's editable installation serves the changed sources, so startup does not rerun
its installer or resolve its dependencies.

Launch with `--skip_setup` to keep the versions installed during task startup.
No source upload or rsync is required. A changed patch must apply to the image's
Lab checkout; a Lab commit change also requires a matching base image.

Both fresh and reused stage requests need the native patch: a successful
persistent rollout detaches its environment while retaining the simulation for
the next request. This is a workspace/task setup step, not a hook in
`pip install -e .`, and no patching occurs between rollout scripts.

See [manual installation](../patches/README.md#installation-and-behavior),
[OSMO server setup](../docs/tutorials/06_starting_dex_servers_on_osmo.md) and
[lifecycle support limits](../docs/learner_lifecycle_design.md#environment-support-and-limitations).

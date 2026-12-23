# Install DexScale

For a new installation, follow the [README installation steps](../../README.md#installation):
choose a local Python environment or the public Isaac Lab container, then install
DexRL and DexScale and apply the native stage-reuse patch. Both routes use the
same package installation and patch steps. Dex and fabrics-sim are optional
add-ons for Dex recipes and experiments that set `asset_trees`.

This page explains the dependencies, patch verification and environment checks.
The **GPU runtime** starts workers and learners; the **control environment** sends
CLI requests. For a local first run, use the GPU runtime for both.

DexScale manages persistent workers and distributed experiments. It uses
[DexRL](/dex-rl/installation.md) for learning and Isaac Lab for task environments;
installing DexScale alone does not install that full simulator stack. See the
[cross-library learning path](/overview/learning-path.md) if you are choosing
between standalone learning and the distributed runtime.

## Choose your setup

| Your starting point | Follow this path |
| --- | --- |
| A machine without the simulator stack | Choose the README's [local environment](../../README.md#local-environment) or [container](../../README.md#container) route, then complete its shared installation steps |
| A prepared Dex workspace or container | [Use the existing runtime](#use-an-existing-workspace-runtime) and verify its dependencies |
| A workstation with Isaac Sim and Isaac Lab | [Prepare a local GPU environment](#prepare-a-local-gpu-environment), including the native patch |
| A laptop controlling GPU servers | [Install the remote client](#control-a-remote-server); workers run on the server |

## Prerequisites

| Component | Requirement |
| --- | --- |
| Operating system | Linux x86_64; the runtime uses POSIX shared memory and semaphores |
| Python | Python 3.12 for the release simulator stack |
| GPU runtime | NVIDIA driver 580.65.06 or newer, CUDA-enabled PyTorch and Isaac Sim 6.3.0.0 |
| Isaac Lab | The v3.1.0 release recorded in the patch manifest, with the native stage-reuse patch shipped with this DexScale revision |
| Learning library | A compatible DexRL installation, including its replay composition APIs |
| Task packages | Install any external environment, model and asset dependencies required by your task |
| Installation tools | `git`, `git-lfs` and `uv`; Docker and the NVIDIA Container Toolkit for the container route |
| Cluster access | An OSMO account and access to your cluster's runtime image for OSMO deployments |

GPU memory requirements depend on environment count, sensors, models, replay
capacity and colocated processes. The first example is intentionally small;
there is no task-independent minimum VRAM guarantee.

:::{important}
Persistent workers require patched Isaac Lab, including experiments that use
`rollout_stage="fresh"`. Successful jobs retain a simulation while idle.
`pip install -e .` does not apply the patch or install Isaac Sim.
:::

## Use an existing workspace runtime

If your workspace or container already includes the patched runtime, activate
that environment and install this checkout there:

```bash
cd /path/to/dex_scale
python -m pip install -e .
python -m dex_scale --help
```

For a new environment, follow the [standalone installation guide](../../README.md#installation),
then verify this checkout's native patch below.

Confirm that the image and application revisions belong together. NVIDIA's
public Isaac Lab image supplies simulator dependencies, but still needs the
application installation and stage-reuse patch from the README. Keep the Lab
source installed editable: the patch modifies those packages. Installing new
application source requires applying its matching patch before starting workers.

For OSMO, add the [RDMA runtime layer](../../docker/README.md) to the public image
and pass the resulting image with `--image`. The bundled workflows install Dex
and fabrics-sim along with DexRL and DexScale; startup applies Dex's patches
before stage reuse. Continue with [starting servers](../tutorials/06_starting_dex_servers_on_osmo.md).
No local simulator is needed merely to send control commands.

## Prepare a local GPU environment

Use the [README's local setup](../../README.md#local-environment) for the complete
simulator installation. Run subsequent commands with that environment active
and its `python`. Do not repeat `uv run` or `uv sync` inside the Lab checkout
after installing the application packages: they can restore Lab's locked
dependency versions over those packages.

If the simulator and other runtime dependencies are already prepared, install
your DexRL and DexScale source checkouts into that environment. From dex-scale:

```bash
python -m pip install -e /path/to/dex-rl
python -m pip install -e .
```

Replace the example paths with your dex-scale and DexRL checkouts. Keep DexRL
installed editable: `dexrl:` YAML includes read its checkout's `configs/`
directory. A standalone wheel or non-editable Git installation cannot supply
those includes. Its composed policies use the bundled `neural_blocks.BlockGraph`.

DexRL is a separate source dependency; DexScale's package metadata does not
install it for you. Follow the README's combined install command for the release
dependency constraints: `setuptools>=64,<80` preserves Kit's `pkg_resources`
dependency, and `wandb>=0.29,<0.30` keeps the supported W&B API. Install any other
dependencies required by your task. Ant needs neither Dex nor fabrics-sim;
Dex recipes and experiments with `asset_trees` require both.

For that add-on, follow [Use the Dex recipes](../../README.md#use-the-dex-recipes-optional).
Dex's patches coexist with stage reuse; on a fresh installation apply Dex's
patches first, then stage reuse. The full DexScale CPU test suite exercises Dex
recipes and fabrics-sim asset trees, so it also needs the add-on even if your
own task uses only Isaac Lab. Task assets and recipe choices are documented in
the [Dex release README](https://github.com/NVlabs/Dex/tree/release/1.1.0#installation).

Before the first Isaac Sim launch, review and accept NVIDIA's Isaac Sim EULA.
For unattended startup, set `export OMNI_KIT_ACCEPT_EULA=YES` in the environment
that starts the workers **after accepting the terms**. Leave it unset to use
the simulator's interactive acceptance flow.

On a host installation, set `export DEX_SCALE_DEPS_ROOT=/absolute/path/to/workspace`
before loading experiment configs with relative dependency paths. The default
`/dex_ws` is the container workspace, not a detected host checkout. For remote
launches this path must describe the server's filesystem.

### Apply the native Isaac Lab patch

The source base is the Isaac Lab v3.1.0 release, with no prerequisite reverts. The
[patch manifest](../../patches/isaaclab-stage-reuse.json) records the full base
commit and source hashes. Follow the
[source preparation instructions](../../patches/README.md#prepare-the-source-base)
before applying this revision's patch to another checkout.

For a prepared source tree **without the stage-reuse patch** at
`$VIRTUAL_ENV/isaaclab`, run from the dex-scale checkout and follow the documented patch order:

```bash
(
set -e
: "${VIRTUAL_ENV:?Activate the worker Python environment first}"
bash scripts/utils/install_isaaclab_patch.sh --patch-only "$VIRTUAL_ENV/isaaclab"
python -m pip install -e .
)
```

This assumes Lab is already installed editable. Replace the Lab path if your
installation stores it elsewhere (`$ISAACLAB_ROOT` in the release README). A failure exits
the subshell without closing your interactive shell. If the exact patch is already
installed, the helper skips application. If `git apply --check` fails,
resolve the source mismatch before starting workers. Patch applicability alone
does not establish compatibility of all simulator dependencies.

Restart workers after changing the runtime. Persistent processes retain loaded
modules; an editable install does not replace the code already in memory.

## Check the environment

Run these in the environment that will start the server:

```bash
nvidia-smi
python -c "import sys; print(sys.executable)"
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "from dex_rl.buffers.compose import check_composition, check_window_retention, validate_replay_intake, probe_window_starts; print('dex-rl replay APIs available')"
python -m dex_scale --version
python -m dex_scale --help
```

CUDA availability should be `True`. The import check catches a stale DexRL
checkout missing APIs used by the shared buffer. These are dependency checks;
the [first experiment](first-run.md) exercises actual simulator startup,
environment discovery, storage binding and training.

Before moving on, confirm these checkpoints:

| Checkpoint | Evidence to look for | If it fails |
| --- | --- | --- |
| Correct Python environment | `sys.executable` points to the runtime used by the worker service | Activate the simulator environment before installing packages |
| GPU access | `nvidia-smi` lists the intended GPU and Torch reports `True` | Check driver, CUDA-enabled Torch and container GPU access |
| Compatible learning package | The replay API import prints its success message | Install the DexRL revision paired with this DexScale checkout |
| DexScale entry point | `python -m dex_scale --version` and `--help` return successfully | Reinstall this checkout into that same Python environment |
| Native simulator support | The matching stage-reuse patch is installed in the Isaac Lab checkout the workers load | Follow the [patch verification instructions](../../patches/README.md) |

Package imports do not start a simulator. Worker readiness and a completed short
training run are the next two checks; the first-run tutorial performs them in
that order.

## Control a remote server

The control environment needs dex-scale and its package dependencies, but does
not boot Isaac Sim for `status`, `launch` or `logs`:

```bash
python -m pip install -e /path/to/dex_scale
dex_scale status --servers gpu-host:9000
```

The package currently declares Torch as a dependency even for this client role.
Run `serve` in the GPU environment on the remote host. Learners inherit the
server's environment, and checkpoints, setup scripts and learner overlays are
resolved on the server. The experiment config itself is loaded by the CLI.

DexScaleServer exposes process and script execution controls. Use it on your trusted
cluster network or through the intended tunnel; it is not an authenticated
public training service.

## Next step

[Run the single-GPU Ant example](first-run.md), then follow the
[tutorial progression](../tutorials/README.md). Keep the
[command and configuration cheat sheet](../reference/cheat-sheet.md) nearby for
routine operations. If a check fails, use the
[troubleshooting guide](../guides/troubleshooting.md).

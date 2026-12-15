# Native Isaac Lab stage reuse

## Which patch is installed?

This directory contains one runtime patch, `isaaclab-stage-reuse.patch`, and its
revision/hash manifest, `isaaclab-stage-reuse.json`. The shared
installation helper applies that patch.

Dextrah and Fabrics changes come through the release revisions selected by the
[installation guide](../README.md#installation), including at OSMO task startup. OSMO startup applies
the selected dex-scale clone's patch to the supplied release runtime image, skips an
already applied patch and fails if it does not match. It does not reinstall Lab. See the
[runtime image guide](../docker/README.md#use-the-runtime-image-on-osmo).

## Runtime patch provenance

`isaaclab-stage-reuse.patch` adds the native lifecycle used by dex-scale's
persistent simulation workers. It targets Isaac Lab `v3.0.0`, commit
`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`, without prerequisite reverts. It ports
the earlier `1e520e9` patch, keeping its public surface. The adjacent JSON records
the base, patch hash and resulting source hashes. Patches for earlier bases are
incompatible with this source.

The patch retains Isaac Lab's BSD-3-Clause terms. See [the copyright and
modification notice](../NOTICE) and [the upstream license](../licenses/isaaclab/LICENSE).

## Review scope

The runtime patch ports the existing lifecycle hooks to the new backend registry
and cfg-owned clone planning. It excludes tests and documentation.
Most touched runtime files add a small constructor or release hook.
The larger pieces have four responsibilities:

- `SimulationContext` scopes reuse and weakly tracks disposable view owners,
  including owners outside `InteractiveScene`.
- Environment constructors and native spawners bind existing stage objects;
  `env.detach()` releases wrappers while keeping the simulation alive.
- PhysX rebinds views; Newton retains captured kernel arrays and binds new wrappers
  to their existing addresses. Each backend restores supported physical defaults
  before new startup randomization.
- Asset, sensor and visualizer release hooks drop old callbacks and image buffers.
  Renderer lifetime fixes preserve valid captured buffers and bound native caches.

The feature is opt-in through `SimulationCfg.enable_stage_reuse`. The portable
patch contains runtime code only, including the `.pyi` export table that
Isaac Lab reads at runtime to resolve public imports.
Allocation tracing, debugger scripts and benchmark harnesses stay in ignored local
artifacts and are not part of the patch. Dextrah/Fabrics constructor optimizations
are maintained in their respective repositories.

## Prepare the source base

Use the [release installation commands](../README.md#installation) for a
standalone environment. An environment running Dex recipes also needs Dex's
patch set, as described in [Workspace patch order](#workspace-patch-order).
The dependency configuration must select this patch's base: Isaac Sim
`6.2.0.0`, Isaac Lab `v3.0.0` (`e3f7d9f`), and the optional OVRTX runtime. No recorder
revert is required. Run Lab's installer to resolve its pinned dependencies,
including Newton 1.6.1 and the CUDA 13 PyTorch stack.

To prepare a **separate clean checkout** that has not had Dex's patches or the
stage-reuse patch applied:

```bash
(
set -e
: "${VIRTUAL_ENV:?Activate the worker Python environment first}"
git -C "$VIRTUAL_ENV/isaaclab" diff --quiet
git -C "$VIRTUAL_ENV/isaaclab" diff --cached --quiet
git -C "$VIRTUAL_ENV/isaaclab" fetch origin e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
git -C "$VIRTUAL_ENV/isaaclab" switch --detach e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
)
```

The shared DexScale installer only applies the native patch; it does not switch
source revisions. Patch applicability alone does not validate simulator behavior or
training.

## Workspace patch order

For a standalone DexScale release installation, install Lab at the pinned base
and apply this patch with `--patch-only`, following the
[release README](../README.md#installation). No Dex checkout is required.

For Dex recipes, install Dex and apply its `scripts/apply_isaac_patches.sh` to the
same environment before this native patch. Isaac Lab `v3.0.0` carries the
PhysX on-demand Fabric capture fix
([#8339](https://github.com/isaac-sim/IsaacLab/pull/8339)) that Dex patched into
earlier bases, so Dex's set patches no Isaac Lab file before this one.
Adding Dex to an already patched DexScale environment is
also supported by the two patch scripts; no patch reversal is needed.
The stage-reuse helper uses `git apply --reverse --check` to skip an applied patch,
or `git apply --check` followed by `git apply`. It checks the source contents
rather than the Git HEAD; the manifest records the supported base revision.

Do not discard arbitrary Isaac Lab edits to bypass an applicability failure.

## Installation and behavior

From the dex-scale checkout, activate the worker's Python environment and apply
the patch to the prepared Isaac Lab source tree without the stage-reuse patch.
The following assumes that tree is at
`$VIRTUAL_ENV/isaaclab`; replace that path if
your installation uses another location. `python` must belong to the same worker
environment.

```bash
(
set -e
: "${VIRTUAL_ENV:?Activate the worker Python environment first}"

# Check source applicability, apply the patch and install Lab.
bash scripts/utils/install_isaaclab_patch.sh "$VIRTUAL_ENV/isaaclab"
python -m pip install -e .
)
```

`pip install -e .` does not apply the patch. Git must be installed; the Lab source
tree does not need Git metadata. The expected `source/isaaclab/isaaclab/` and backend
package directories must exist; a wheel-only `site-packages` layout cannot use
these paths. `--check` verifies applicability, not compatibility with other Lab
versions. Do not proceed after a failed check or silently switch the image's Lab
version; use matching source and simulator dependencies.

The [Docker build guide](../docker/README.md) builds an unpatched RDMA layer.
The OSMO server templates prepare the application
workspace at task startup and apply the native patch from their clone. Server
startup calls that helper with `--patch-only`. For manual installation, the shared
helper can be invoked before installing dex-scale; select `ISAACLAB_ROOT` when
set, otherwise `$VIRTUAL_ENV/isaaclab`:

```bash
bash scripts/utils/install_isaaclab_patch.sh \
    "${ISAACLAB_ROOT:-${VIRTUAL_ENV:?VIRTUAL_ENV must point to the worker environment}/isaaclab}"
python -m pip install -e .
```

The helper skips reapplying an already applied patch and otherwise checks and
applies it. By default it runs `isaaclab.sh --install`, so a previous interrupted
installation can be retried. `--patch-only` skips installation for images whose
editable Lab install already serves the source tree. Every node needs compatible sources, including images
that previously shipped only pip-installed Lab packages. Persistent workers need
the patch for both `fresh` and `reuse` requests because completion calls native
detach in either case.

With editable Isaac Lab installs, the changes are available to newly started Python processes.
Restart existing simulation workers so their loaded classes match the patch.

The patch adds `env.detach()` and `SimulationContext.reuse_stage()`. Reuse runs
the complete environment constructor, with native guards around USD spawning,
cloning and simulation initialization. Assets and sensors register their own
lifetimes, including owners outside `InteractiveScene`. Physics and its captured
buffers stay with the simulation; environment views and camera outputs are
released between scripts.

Full teardown also releases the PhysX scene-data backend's native views and cached
transform/point arrays. STOP keeps its provider binding for PLAY to rebind, while
stage reuse preserves the live native state. Newton keeps shared backend resources
on its canonical manager so clearing a solver subclass releases them immediately.
Focused CPU and simulator results are recorded in the lifecycle guide; memory
stationarity requires the separate repeated-workload measurements.

Native stage creation publishes through a scoped USD stage-cache context. Full
teardown releases Kit, cache and thread-local ownership; an external caller that
still holds its stage must release that reference before the stage can collect.
Newton reuse also keeps validated joint/body name tuples on the simulation
context, avoiding repeated temporary USD imports for unchanged articulation
ordering. This cache owns no asset views or tensors and clears on full teardown,
hard physics reset, STOP or a failed reuse.

Newton reset-time texture updates preserve descriptor and shape-index allocations
when their sizes match. A descriptor-table resize discards only sensor capture;
physics capture remains intact. The renderer owns only the currently uploaded
texture resources until replacement or full teardown, so disposable visual nodes
and image buffers can collect between environments. Stage reuse needs the native
patch; ordinary Dextrah texture randomization also supports unpatched Isaac Lab
through the compatibility path described below. Restart workers after source updates.

Persistent rollout builders enable `SimulationCfg.enable_stage_reuse` before the
first environment starts. This captures supported physical properties of owners
initialized before initial startup events, so randomization begins with their
pristine defaults on reconstruction. Physical assets initialized after this capture
are outside the restoration contract. Direct Isaac Lab callers must enable this
field themselves; ordinary standalone jobs
leave it disabled and do not allocate those snapshots.

PhysX keeps compliant-contact settings unchanged; mutating compliance values or
their stiffness/damping combine modes requires a fresh simulation. Friction-combine-only
mutation is unsupported because the native API has no getter to detect or restore it.
Material randomization is unsupported for views containing compliant contacts or
non-average observable combine modes. Unchanged materials are left untouched because
the ordinary setter clears damping and modes. That setter may also reset the
unobservable friction-combine mode; restoration cannot guarantee preservation of
a nondefault value. Default-mode rigid materials passed the simulator probe.

Use `dex_scale launch CONFIG --rollout_stage reuse` to request this path.
The incoming script makes the stage decision. A completed fresh run retains its
simulation for a later compatible reuse request. Changing the stage layout or
physics configuration requires a fresh run.

See [the lifecycle guide](../docs/learner_lifecycle_design.md) for ownership rules,
backend constraints and the direct Python API. Operational documentation stays
in dex-scale rather than being installed into Isaac Lab by the runtime patch.

## Constructor optimizations

The companion changes live in their owning repositories, fabrics-sim and Dextrah.
Fabrics-sim `release/1.0.0` contains them; Dextrah uses its new optional APIs. These companion
optimizations support ordinary construction without the native stage-reuse patch.
Select repository revisions containing these changes using the release installation guide or the
OSMO workflow's repository parameters.

Dextrah's lifecycle integration places environment roots before prototypes are
constructed in both graph and program environments, preserves idempotent close
after native detach, and routes Newton texture updates through the optional
renderer method.

The Dextrah and Fabrics changes support ordinary construction on unpatched Isaac
Lab at their validated source revisions. Only opting into stage reuse requires the native patch.
Fabrics adds no Isaac Lab dependency. Dextrah selects its texture updater once at
environment initialization: the renderer API when available, otherwise its existing
direct-array update path. Commits call the cached updater without checking capabilities.
Graph invalidation and renderer-owned texture lifetime stay entirely in the native
patch: unpatched Isaac Lab retains its existing captured-rendering reset limitation.
There is no Dextrah backport of the Newton manager's internal graph handling.
The optional API boundary has CPU regression tests; the recorded simulator
benchmarks used patched Isaac Lab, not a separate unpatched simulator run.

| Repository | Constructor optimizations |
|---|---|
| dex | Batch Fabric object poses and mesh IDs; share identical read-only query meshes within one build; resolve the stage once for wrapper prims; omit unused geometry from the Fabric metadata model; share a capture stream for sequential FabricNode graphs. |
| fabrics-sim | Batch world-object slot allocation and placement; honor geometry-free Newton URDF import requests; accept an optional caller-owned capture stream while preserving independent-stream defaults. |

These changes preserve fresh controller and world-buffer ownership on every run.
Geometry-free imports preserve authored inertial properties; they do not infer
inertia from geometry that the caller requested to omit.

`EnvRelativeObjects` reads each prim's converted points and indices before sharing
an identical query mesh within that construction. Edited geometry stays distinct,
and replacement environments build fresh meshes. These query meshes must remain
read-only: per-row point/index mutation or refitting is unsupported. General
`make_warp_mesh` calls and Fabric's mutable world meshes remain independently owned.

Dextrah's integrated private FabricNode graphs use one non-default capture stream
per CUDA device and thread, retained across environment replacement and module
reloads. This cache owns only streams; graphs, controller tensors and world buffers
remain newly constructed for each environment. Shared graphs must replay in order.
Eager FabricNode execution creates no capture stream, and direct adapter or
`capture_fabric` callers still receive an independent stream unless they explicitly
provide one. Capture establishes device-side entry and exit dependencies and
rejects default or wrong-device streams before warmup.

Dextrah opts out of geometry only for the extra Fabric metadata model when the
Fabrics importer uses Newton, independently of the Isaac simulation backend.
Collision avoidance, kinematics and centroidal dynamics use separately owned
models and world geometry. `BaseFabric` and `GlobalFabric` retain full geometry by
default for other callers. The Dextrah adapter's public `fabric.model` consequently
has no shapes and cannot infer missing inertials from them; it is not the model
used for controller dynamics.

The Kuka-Allegro path passed exact transform, Jacobian and velocity comparisons
at 4,096 configurations. A separate pre-existing race in Fabric's threaded
kinematics-with-velocity mode is outside that validated execution path.

## Explicit PhysX object replacement

The patch also exposes `SimulationContext.reuse_stage(scene_edit=callback)` for
headless PhysX object replacement between detached environments. It refreshes the
native tensor-view owner without restarting physics and deliberately performs two
boundary integration steps. Ordinary unchanged-stage reuse is unaffected. This
is an explicit programmatic API, not automatic handling of changed asset configs.
See [usage, limits and validation](../docs/physx_scene_edit.md).

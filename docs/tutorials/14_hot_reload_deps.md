# Hot-Reloading Deps on a Running DexScale server

**Update task dependencies and refresh their imports between experiments.**

Use this path for compatible task Python code after the old experiment stops.
Changes to DexScale, DexRL, neural_blocks or their build/dependency manifests
require restarting the worker pool: its boot-time core fingerprint must match
the learner. DexScale changes also require `dex_scale server restart` on the idle
server to reload its Python imports; see [updating the server code](../elastic_learners.md#updating-the-server-code).
Clearing module caches does not update that identity or replace
live objects. For one collector in an active experiment, use the explicit
[collector replacement](../collector_replacement.md) protocol instead.

- **Duration**: 5 minutes
- **Prerequisites**: A running dex_server you can reach via `dex_scale status`

---

## The key idea

After changing compatible task source on a branch, `sync` can update the
installed checkout and imports while the worker pool stays alive:

```
git fetch + checkout revision      on the remote
+ drop cached sys.modules           server+workers
+ re-add sys.path entry             server+workers
─────────────────────────────────────────────────
worker pool stays alive; transfer time depends on the repository and network
```

The next `dex_scale launch --skip_setup` imports the refreshed task code. Without
`--skip_setup`, launch runs setup and checks out each dependency's configured
branch or commit, replacing a one-shot `sync --branch` override. Changes to physical
scene construction still require a fresh stage; import refresh does not establish
stage-reuse compatibility.

---

## Pick the right command

```
                   ┌─────────────────────────────────┐
                   │ What changed?                   │
                   └─────────────────────────────────┘
                                  │
       ┌──────────────────────────┼──────────────────────────┐
       │                          │                          │
   ┌───▼──────────┐         ┌─────▼──────┐          ┌────────▼─────────┐
   │ Code in a    │         │ Switching   │          │ Adding a NEW dep │
   │ dep already  │         │ to a diff   │          │ not in any       │
   │ in config    │         │ branch      │          │ container yet    │
   └───┬──────────┘         └─────┬──────┘          └────────┬─────────┘
       │                          │                          │
       │ single repo?             │ one-shot test?           │ has pip deps?
       │                          │                          │   (numpy/etc)
       ├─ Yes ──┐                 ├─ Yes ──┐                 │
       │       │                  │       │                  ├─ No ──┐
       │   ┌───▼──────────┐       │   ┌───▼──────────┐       │       │
       │   │ sync --path  │       │   │ sync --branch│       │   ┌───▼───────────┐
       │   │ ...          │       │   │ feat/x       │       │   │ sync --path   │
       │   └──────────────┘       │   │ ...          │       │   │ --repo URL    │
       │                          │   └──────────────┘       │   └───────────────┘
       │ No (multiple repos)      │                          │
       │                          │ No (sticky switch)       │ Yes
       ├──────────┐               │                          │
       │      ┌───▼──────────┐    │      ┌──────────────┐    ├───┐
       │      │ sync         │    │      │ edit config, │    │   ▼
       │      │ <config>     │    │      │ sync <cfg>   │    │ sync + run_script
       │      └──────────────┘    │      └──────────────┘    │ pip install
       │                                                     │
       │                                                     │
       └─────────────────────────────────────────────────────┘
```

---

## The four canonical commands

### 1. Change in a single dep (the daily case)

```bash
dex_scale sync --path /dex_ws/my-task-package --branch release/1.1.0 \
    --servers localhost:8010
```

No config needed. Replace `my-task-package` with your task checkout. This pulls
its branch, flushes cached imports and re-adds its import root.

### 2. Refresh every dep declared in an experiment

```bash
dex_scale sync experiments/configs/dex_ddp.py \
    --servers localhost:8010
```

Reads `config.deps`, syncing each declared branch or immutable commit.
If that changes a core runtime package, restart its workers before the next run.

Filter to a subset with `--deps`:

```bash
dex_scale sync experiments/configs/dex_ddp.py \
    --servers localhost:8010 \
    --deps dex
```

### 3. Try a feature branch without editing config

```bash
# Direct mode — one-line test
dex_scale sync --path /dex_ws/my-task-package --branch feat/my-experiment \
    --servers localhost:8010

# OR config mode — apply override to every selected dep
dex_scale sync <config> --servers localhost:8010 --branch feat/my-experiment
```

In config mode, re-running `sync` without `--branch` uses the config's declared
branch (or immutable commit). Direct mode always needs an explicit branch.
Use `dex_scale launch --skip_setup` for the next experiment to keep the synced
checkout. For a persistent change, update the dependency's configured ref instead.

### 4. Add a brand-new dep not yet on the container

```bash
dex_scale sync \
    --path /dex_ws/my-new-pkg \
    --branch main \
    --repo https://<git-host>/<group>/my-new-pkg.git \
    --servers localhost:8010
```

`--repo` triggers `git clone <repo> <path>` if the directory doesn't exist. Then the normal sync flow registers it on `sys.path`.

After this works, add it to your `ExperimentConfig` for future runs:

```python
deps=[
    ...,
    Dep(path="my-new-pkg",
        branch="main",
        repo="https://<git-host>/<group>/my-new-pkg.git"),
]
```

---

## Safety: when sync refuses

`sync` checks both running scripts and busy workers across the whole server cohort
before changing any checkout. An active worker, running script or failed status
read refuses the operation. A busy-server error includes:

```
Cannot sync busy server: ... active workers; scripts=...
Stop the experiment before syncing.
```

Reloading code under a running task corrupts the task's already-loaded modules. **Stop the launch first**:

```bash
dex_scale stop <run_name> --servers localhost:8010
dex_scale sync ... --servers localhost:8010
dex_scale launch ... --skip_setup
```

If you really know there's no active rollout, override with `--no_idle_check`.

After preflight, updates proceed server by server. A later failure can leave
earlier servers updated; the error lists completed operations and does not roll
them back. Inspect the reported state and complete the sync before launching.

---

## When NOT to use `sync`

| Situation | Use this instead |
|---|---|
| Initial bootstrap of a fresh dex_server (no deps cloned yet) | `dex_scale setup` |
| Added a Dep that needs `pip install -e .` for transitive deps | `setup` + a one-off `run_script` to pip install |
| Changed a C extension (numpy, torch, scipy) | `dex_scale pool restart` — Python can't reload C modules |
| Changed DexScale, DexRL, neural_blocks or their build manifests | Restart the core runtime; module-cache refresh does not replace its boot identity |
| Editing files locally that aren't on the dex_server | This won't sync your local changes — push to a branch first, then sync |

---

## Two power flags

- **`--no_pull`** — skip git, just flush caches + re-add. Use when you've edited files directly inside the container (e.g. via a `run_script` shell session) and the disk is already up-to-date.
- **`--branch <name>`** — checkout this branch on every selected dep before pulling. Layer on top of any of the four canonical commands.

---

## Cheat sheet

```bash
# Daily edits on one repo (most common)
dex_scale sync --path /dex_ws/my-task-package --branch feat/x --servers HOST:9000

# Refresh everything an experiment needs
dex_scale sync <config.py> --servers HOST:9000

# Filter to specific deps from a config
dex_scale sync <config.py> --servers HOST:9000 --deps my-task-package

# Try a feature branch one-shot
dex_scale sync --path /dex_ws/my-task-package --branch feat/x --servers HOST:9000

# Clone + register a brand-new dep
dex_scale sync --path /dex_ws/foo --branch main \
    --repo https://<git-host>/<group>/foo.git --servers HOST:9000

# Force-sync even with a running launch (dangerous)
dex_scale sync ... --no_idle_check
```

---

## Layer 2: the per-script reload include list

`sync` is one tool. There's a second, finer-grained mechanism that runs *every time the worker dispatches a script*, with no user action: the simulation worker's `ScriptExecutor` walks `sys.modules` and calls `importlib.reload()` on every module whose dotted name starts with a configured **include prefix**.

Defaults (`src/dex_scale/sim_worker/script_executor.py`):

```python
self.reload_prefixes = {"dex_scale"}
```

This reload pass runs before the next script, but preserves the excluded
ownership and registry modules below. It is not a supported replacement for a
pool restart after a core package change; the build guard still compares the
boot-time runtime identity.

External packages stay cached across scripts unless selected for reload.
Restart the pool for simulator/training-runtime changes. For released task
computation, prefer explicit `--reload_modules` on the next launch, with the
ordering and identity rules in the
[task-code reload guide](../learner_lifecycle_design.md#explicit-task-code-reload-before-a-job).
The older prefix mechanism remains available for packages whose reload behavior
you control; it does not migrate retained objects. The `dextrah` package is
provided by dex. Do not include the generic `configs` name: dex-rl's `configs/`
tree is data read through `dex_rl.config_data.config_root()` and
`dex_rl.task_configs`, never imported by package name, and a top-level `configs`
may belong to another project (see [Task configuration registration](#task-configuration-registration)).

### Manage the include list with `dex_scale reload_prefix`

```bash
# Show current include list on each worker
dex_scale reload_prefix list --servers localhost:9000

# Append one or more prefixes (idempotent)
dex_scale reload_prefix add my_task_package --servers localhost:9000

# Drop a prefix
dex_scale reload_prefix remove my_task_package --servers localhost:9000
```

Set semantics — adding the same prefix twice is a no-op. Takes effect on the *next* script the worker runs.

If you need the same prefixes on every fresh worker pool, edit the defaults in
`script_executor.py`. For example, add `my_task_package` to the shipped
`{"dex_scale"}` set:

```python
self.reload_prefixes: Set[str] = {"dex_scale", "my_task_package"}
```

### Why prefix-based, not dependency-based

`importlib.reload(M)` only re-executes `M`'s source — it does not follow imports. The filter matches the dotted name against each prefix; adding a dependency's name does not reload its consumers.

You need every top-level name you want reloaded in the list explicitly.

### The registry-reset pitfall

Some modules hold a dict populated by registrations in other modules. For example,
`dex_rl.algos.registry` assigns `ALGORITHMS = {}` at module level, and algorithm
modules such as `dex_rl.algos.ppo.algo` call `register_algorithm` to fill it.
Reloading the registry re-executes `ALGORITHMS = {}` and drops every registration.
Reload order does not restore them: it runs leaf-first by dot count, so
`dex_rl.algos.ppo.algo` reloads before the registry, and its re-registration is
refused because the old entry still holds the previous class.

Symptom at runtime:

```
ValueError: Unknown algorithm 'ppo'. Registered: []
```

Or the analogous "Learner 'custom' not registered" and "Rollout 'custom' not registered" errors.

**Fix:** preserve the registry and any retained implementation or contract classes
in `exclude_patterns` in `script_executor.reload_modules()`. Relevant entries include:

```python
exclude_patterns = (
    "dex_scale.learners",       # learner registrations and retained classes
    "dex_scale.rollouts",       # rollout registrations and retained classes
    "dex_scale._registry",      # shared registry implementation
    "dex_rl.algos.registry",    # algorithm registry (@register_algorithm)
)
```

The runtime also excludes lifecycle contracts, the loaded
build fingerprint and shared ownership state. See
[`script_executor.py`](../../src/dex_scale/sim_worker/script_executor.py) for the
complete list. When adding a registry, preserve both its state and any class
identities retained by the persistent worker. Restart workers for contract changes.

### Core build identity

The rollout/learner guard compares runtime content, not the checkout's Git HEAD.
Changing docs or an experiment file outside the core packages does not require a
pool restart. Git revisions are still recorded for provenance. The digest covers
`dex_scale`, `dex_rl`, dex-rl's `src/neural_blocks` and `configs`, and each repo's
build/dependency manifests, including untracked runtime files and resources.
Bytecode caches are excluded. A changed core implementation still requires a
restart; this does not make core module hot reload safe.

Workers cache the fingerprint at boot; learners compute it once on first use.
There is no collection-step hashing or synchronization. Deploying this fingerprint
format requires restarting both workers and learners together. A pre-upgrade
worker's revision-only fingerprint cannot establish runtime compatibility.

### Task configuration registration

DexRL registers its bundled task YAMLs through `dex_rl.task_configs`, called
explicitly by `dex_rl.utils.launch.register_task()` after Isaac Lab starts.
Registration is idempotent and runs on each call, so a module imported before
its Gym task existed does not leave that task without a config on later runs.

The owned namespace also avoids collisions with other projects' top-level
`configs/` directories. Do not add the generic `configs` name to the reload
list: it may belong to another project. Normal rollout setup handles dex-rl's
registration; there is no separate reload step for task configs.

### Permissions on `__pycache__/`

IsaacLab installed from a container build ships `__pycache__/` directories owned by a different user. When `importlib.reload()` tries to write a fresh `.pyc`, it hits `PermissionError`. The executor handles this by setting `sys.dont_write_bytecode = True` for the reload pass — the in-memory module updates fine, just nothing lands on disk.

You'll see no errors in normal operation. If you're debugging and want to verify, run `dex_scale reload_prefix list` after triggering a reload; the union should match what you added.

---

## See also

- [Tutorial 7: Training on OSMO](07_training_on_osmo.md) — the setup → launch flow this fits into
- [PATH_MANAGEMENT](../PATH_MANAGEMENT.md) — the underlying `add_path` / `workers_add_path` API + how module reload actually works
- [Tutorial 13: Downloading OSMO Datasets](13_downloading_osmo_datasets.md) — the sibling "do X on the running server" command

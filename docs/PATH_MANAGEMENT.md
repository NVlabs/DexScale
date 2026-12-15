# Path Management Guide

This guide explains how to add and remove Python packages/directories from DexScaleServer and DexScaleSimWorkers.

## Table of Contents
- [Overview](#overview)
- [Quick Start](#quick-start)
- [Server vs Workers](#server-vs-workers)
- [API Reference](#api-reference)
- [Helper Scripts](#helper-scripts)
- [Common Use Cases](#common-use-cases)

---

## Overview

DexScaleServer launches orchestrator and learner subprocesses.
DexScaleSimWorkers run rollout scripts and Isaac Lab simulations. Paths added
to the server propagate to newly launched subprocesses through `PYTHONPATH`;
existing workers have a separate path-management endpoint.

To use custom packages (like `dextrah`), you need to add them to `sys.path` in the appropriate processes.

Dex uses a `src/` layout, so its import root is `/dex_ws/dex/src`. The add endpoints
also accept a checkout root and detect its `src/` directory. The remove endpoints
take the path as given: remove the same import root that was added, including
`/src` when detected. The examples below name the import root explicitly.

> **Important:** Path management (`add_path`, `workers_add_path`) is only needed when packages are **not pip-installed** in the environment. If you've already run `pip install -e .` for your packages (e.g., in an osmo container or a properly configured dev environment), all packages are already importable and you can skip path management entirely.

> **`/dex_ws` paths in this doc are examples.** Experiment-config `Dep(path=...)` entries resolve under `deps_root` on the server; its default is `DEX_SCALE_DEPS_ROOT` when set, otherwise `/dex_ws`. Set `export DEX_SCALE_DEPS_ROOT=$HOME/Development` before loading a local experiment config, or set its `deps_root`, when that is where the server's checkouts belong. The shell helpers below take absolute paths; substitute the server's actual checkout path for `/dex_ws/...`.

### When to Add Where?

| Package Usage | Add to Server? | Add to Workers? |
|---------------|----------------|-----------------|
| Task registration (Isaac Lab) | ❌ No | ✅ Yes |
| Orchestrator imports | ✅ Yes | ❌ No |
| Rollout script imports | ❌ No | ✅ Yes |
| Learner script imports | ✅ Yes | ❌ No |

**Best Practice:** When in doubt, add to **both** server and workers.

---

## Quick Start

### Using Helper Scripts (Recommended)

```bash
# Add dex to both server and workers
cd scripts/utils  # from the dex-scale checkout
./add_path_to_all.sh /dex_ws/dex/src

# Remove from both (with module cleanup)
./remove_path_from_all.sh /dex_ws/dex/src --reload-modules
```

### Using Curl Commands

```bash
# Add to server
curl -X POST http://localhost:9000/server/add_path \
  -H "Content-Type: application/json" \
  -d '{"path": "/dex_ws/dex/src"}'

# Add to all workers
curl -X POST http://localhost:9000/workers/add_path \
  -H "Content-Type: application/json" \
  -d '{"path": "/dex_ws/dex/src"}'
```

---

## Server vs Workers

### DexScaleServer Process

**What the server launches:**
- `dex_scale.runners.single_task_orchestrator`
- `dex_scale.runners.learner`
- DexRL training loop
- Policy updates

**Add paths here for:**
- Custom policy architectures registered with the learner framework
- Utilities imported by learner/orchestrator
- Configuration modules

**API Endpoints:**
- `POST /server/add_path`
- `POST /server/remove_path`
- `GET /server/paths`

### DexScaleSimWorker Processes

**What runs here:**
- `dex_scale.runners.rollout`
- Isaac Lab environment creation
- Simulation stepping
- Experience collection

**Add paths here for:**
- Custom Isaac Lab tasks (registered with `gymnasium`)
- Custom observation/action processors
- Simulation-specific utilities

**API Endpoints:**
- `POST /workers/add_path`
- `POST /workers/remove_path`

---

## API Reference

### Server Endpoints

#### `POST /server/add_path`
Add directory to server's `sys.path`.

**Request:**
```json
{
  "path": "/dex_ws/dex/src"
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Path added to server sys.path",
  "data": {
    "path": "/dex_ws/dex/src",
    "sys_path_length": 45,
    "pid": 12345
  }
}
```

#### `POST /server/remove_path`
Remove directory from server's `sys.path` and optionally unload modules.

**Request:**
```json
{
  "path": "/dex_ws/dex/src",
  "reload_modules": true
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Path removed from server sys.path",
  "data": {
    "path": "/dex_ws/dex/src",
    "removed": true,
    "unloaded_modules": ["dextrah", "dextrah.envs"],
    "sys_path_length": 44,
    "pid": 12345
  }
}
```

#### `GET /server/paths`
List all paths currently in server's `sys.path`.

**Response:**
```text
{
  "status": "success",
  "message": "Current sys.path entries",
  "data": {
    "paths": ["/dex_ws/dex/src", "/dex_ws/fabrics-sim", ...],
    "path_count": 45,
    "pid": 12345
  }
}
```

### Worker Endpoints

#### `POST /workers/add_path`
Add directory to all workers' `sys.path` and (by default) clear stale
failed-import state so the new path is actually picked up by subsequent
imports on already-running workers.

**Request:**
```json
{
  "path": "/dex_ws/dex/src",
  "reload_modules": true
}
```

`reload_modules` defaults to `true`. When set, each worker:

- Removes entries whose value is `None` from `sys.modules`. Such an entry
  blocks importing that name with `ImportError: import of 'X' halted;
  None in sys.modules`; an ordinary failed import does not necessarily
  leave one behind.
- Calls `importlib.invalidate_caches()` so the new `sys.path` entry gets
  picked up by `MetaPathFinder`s that cached "module not found" results
  from prior scans.

This clears blocked names and stale finder caches before the next import.
It does not reload successfully imported modules. Set `reload_modules` to
`false` only when preserving the prior import state is intentional.

**Response:**
```text
{
  "status": "success",
  "message": "Path added to 4/4 workers",
  "data": {
    "path": "/dex_ws/dex/src",
    "results": [
      {
        "worker_port": 8001,
        "worker_pid": 12346,
        "status": "success",
        "response": {
          "path": "/dex_ws/dex/src",
          "sys_path_length": 45,
          "cleared_modules": ["dextrah", "dextrah.envs"],
          "cleared_count": 2,
          "pid": 12346
        }
      },
      ...
    ]
  }
}
```

#### `POST /workers/remove_path`
Remove directory from all workers' `sys.path` and optionally delete it.

**Request:**
```json
{
  "path": "/tmp/shared_packages_123/site-packages",
  "delete": true,
  "reload_modules": true
}
```

---

## Helper Scripts

### `add_path_to_all.sh`

Adds path to **both** server and workers.

**Usage:**
```bash
./scripts/utils/add_path_to_all.sh <PATH> [DEX_SERVER_URL]
```

**Example:**
```bash
./scripts/utils/add_path_to_all.sh /dex_ws/dex/src http://localhost:9000
```

**Features:**
- Validates DexScaleServer connectivity
- Reports success/failure for each operation
- Pretty JSON output
- Exit codes: 0 (success), 1 (failure)

### `remove_path_from_all.sh`

Removes path from **both** server and workers.

**Usage:**
```bash
./scripts/utils/remove_path_from_all.sh <PATH> [--reload-modules] [DEX_SERVER_URL]
```

**Example:**
```bash
./scripts/utils/remove_path_from_all.sh /dex_ws/dex/src --reload-modules
```

**Options:**
- `--reload-modules`: Unload cached modules from this path

---

## Common Use Cases

> **Reminder:** The use cases below apply only when packages are **not pip-installed**. If your environment already has all packages installed (e.g., osmo workflows that run `pip install -e .`), you don't need any of this.

### 1. Set Up Dex for Training

```bash
# Add the dex checkout
./scripts/utils/add_path_to_all.sh /dex_ws/dex/src
```

### 2. Switch Dex Branch

```bash
# Remove old import cache
./scripts/utils/remove_path_from_all.sh /dex_ws/dex/src --reload-modules

# Checkout new branch
git -C /dex_ws/dex checkout new_branch

# Re-add to sys.path
./scripts/utils/add_path_to_all.sh /dex_ws/dex/src
```

### 3. Cleanup After Training

```bash
# Remove dextrah from server and workers
./scripts/utils/remove_path_from_all.sh /dex_ws/dex/src --reload-modules

# Remove fabrics-sim
./scripts/utils/remove_path_from_all.sh /dex_ws/fabrics-sim --reload-modules
```

### 4. Add Multiple Packages

```bash
for pkg in /dex_ws/dex/src /dex_ws/fabrics-sim /dex_ws/custom_pkg; do
  ./scripts/utils/add_path_to_all.sh "$pkg"
done
```

### 5. Verify Paths

```bash
# Check server paths
curl http://localhost:9000/server/paths | python3 -m json.tool

# Check worker paths (requires worker HTTP API)
curl http://localhost:8001/paths | python3 -m json.tool
```

### 6. Python API Usage

```python
import requests

# Add path to server
response = requests.post(
    "http://localhost:9000/server/add_path",
    json={"path": "/dex_ws/dex/src"}
)
print(response.json())

# Add path to all workers
response = requests.post(
    "http://localhost:9000/workers/add_path",
    json={"path": "/dex_ws/dex/src"}
)
print(response.json())
```

---

## Troubleshooting

### "Module not found" in Learner

**Problem:** Learner can't import `dextrah`

**Solution:** Add to **server**
```bash
curl -X POST http://localhost:9000/server/add_path \
  -H "Content-Type: application/json" \
  -d '{"path": "/dex_ws/dex/src"}'
```

### "Task not registered" in Rollout

**Problem:** Rollout can't find Isaac Lab task

**Solution 1:** Add path to **workers**
```bash
curl -X POST http://localhost:9000/workers/add_path \
  -H "Content-Type: application/json" \
  -d '{"path": "/dex_ws/dex/src"}'
```

**Solution 2:** Submit task registration script
```bash
dex_scale server submit_to_workers localhost:9000 \
  scripts/workflows/register_dex_tasks.py
```

### "Path already in sys.path"

**This is normal** - the endpoint is idempotent. If the path is already added, it returns success without duplicating.

### Module Changes Not Taking Effect

**Problem:** Code changes don't appear after editing files

**Solution:** Remove and re-add with `reload_modules`
```bash
./scripts/utils/remove_path_from_all.sh /dex_ws/dex/src --reload-modules
./scripts/utils/add_path_to_all.sh /dex_ws/dex/src
```

**Note:** For persistent changes, restart DexScaleServer and workers.

### `ModuleNotFoundError` persists after `workers_add_path` ran successfully

**Problem:** A worker previously failed to `import X`, you added the
path containing `X`, the call returned `success` — but the next rollout
still raises `ModuleNotFoundError: No module named 'X'` (or
`ImportError: import of 'X' halted; None in sys.modules`).

**Possible cause:** A `None` entry in `sys.modules` blocks importing that name,
or a finder has cached an earlier directory scan. Adding a path alone does not
clear either state. A missing package or an exception inside the package can
also cause an import failure; inspect the full traceback.

**Solution:** Re-issue `workers_add_path` with `reload_modules=true`
(the default). The endpoint drops the `None` sentinels and invalidates
`importlib`'s finder cache:

```bash
curl -X POST http://localhost:9000/workers/add_path \
  -H "Content-Type: application/json" \
  -d '{"path": "/dex_ws/dex/src", "reload_modules": true}'
```

If the call has already run with `reload_modules=true` and the import
*still* fails, the path itself is wrong (verify with
`curl http://localhost:8001/paths`) or the worker has a different
failure mode — escalate to `dex_scale pool restart` for a clean process.

---

## Best Practices

1. **Always add to both** server and workers when unsure
2. **Use `--reload-modules`** when switching branches
3. **Add paths before** starting training
4. **Verify imports** with a test script before full training run
5. **Document** required paths in your project README
6. **Use absolute paths** (avoid `~` or relative paths)
7. **Cleanup** unused paths to avoid conflicts

---

## Related Documentation

- [Dex Training](tutorials/04_dextrah_local_training.md)
- [Single Task Orchestrator Guide](QUICKSTART.md)
- [Server command reference](cli_reference.md#dex_scale-server)

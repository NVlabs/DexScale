# Lifecycle Hooks: extend dex_scale without forking it

This tutorial walks through dex_scale's lifecycle-hooks system —
the extension point that lets you plug custom code into the learner or rollout's
setup/run flow without editing dex_scale itself. We'll use the
real-world example shipped with dex_scale: dex's
**`DeploymentArtifacts`** hook that ships a deployment plan to wandb
at the start of every training run.

**Time: 15 minutes.**

---

## What hooks are (and aren't)

A `Hook` is a small class with methods named for the lifecycle
moments it wants to react to. The learner or rollout calls those methods at the
right times. That's the whole framework.

```python
class MyHook(Hook):
    def on_rollout_setup_complete(self, ctx):   ...
    def on_learner_setup_complete(self, ctx):   ...
```

Each method receives a `HookContext` with:

| Field | Always set? | What it carries |
|---|---|---|
| `phase` | yes | a `Phase` enum value |
| `source` | yes | the learner or rollout instance; available fields depend on that implementation and lifecycle phase (for example, a rollout's `env` after setup) |
| `run_dir` | yes | `<logdir>/<run_name>` — same on both processes |
| `data` | yes (empty by default) | phase-specific extras |

Hooks live for the entire lifetime of the learner or rollout. State you
cache in one phase is available later in the same process.

**What hooks aren't:**
- Not a way to inject training logic — that belongs in an `Algorithm`.
- Not a periodic callback — they fire on lifecycle events, not on a
  timer.
- Not a substitute for the orchestrator — they run *inside* the
  worker, after the orchestrator has spawned it.

---

## The lifecycle phases

Right now dex_scale fires three:

| Phase | Process | When |
|---|---|---|
| `rollout.setup_complete` | rollout worker | after `Rollout.setup()` returns — env, policy, buffer, and policy_manager are all live |
| `learner.setup_complete` | learner | after `Learner.setup()` returns — algorithm, replay storage and the first policy are published and the learner is ready; the loggers are not built yet |
| `learner.first_update` | learner | once, after the first update is logged — the loggers are attached, and the collectors that supplied that batch have returned from their `rollout.setup_complete` hooks |

Collectors wait for the learner to be ready before they finish setup, so
anything a rollout hook writes appears after `learner.setup_complete`. A
learner hook that consumes it fires on `learner.first_update`. That phase does
not wait for every collector: one still in setup, or one added or restarted
later, writes after it. `learner.setup_complete` stays for hooks that need the
algorithm, replay storage or published policy before training starts.

More phases (`iteration_end`, `checkpoint_saved`, `shutdown`)
**can** be added — the framework supports them — but we only declare
phases that have a real consumer. If you need one, add it (it's
three lines; see [Adding a new phase](#adding-a-new-phase) at the
bottom).

---

## The worked example: dex's `DeploymentArtifacts`

dex workflows need a `deployment_plan.json` file
shipped to wandb alongside the policy checkpoint, so the robot host
can rebuild the run's process topology. Exporting this file requires
the live env program — which only the **rollout** has access to. Uploading it requires the wandb logger — which only the
**learner** has access to. Hooks bridge that gap.

### The hook class

Lives in [`src/dex_scale/integrations/dex/hooks.py`](../../src/dex_scale/integrations/dex/hooks.py).
This shortened example shows the export and copy operations:

```python
import os
import shutil

from dex_scale.lifecycle import Hook, HookContext

class DeploymentArtifacts(Hook):
    """Export dextrah's deployment plan into <run_dir>/artifacts/.

    Pair with UploadArtifactsDir on the learner side: the rollout
    produces the file; the learner ships it to wandb.
    """

    def __init__(
        self,
        include_workflow_yaml: bool = False,
        workflow_yaml_path: str | None = None,
        artifacts_subdir: str = "artifacts",
    ) -> None:
        # __init__ args become the keys in HookSpec(args={...}).
        self.include_workflow_yaml = include_workflow_yaml
        self.workflow_yaml_path = workflow_yaml_path
        self.artifacts_subdir = artifacts_subdir

    def on_rollout_setup_complete(self, ctx: HookContext) -> None:
        # Deferred dextrah import — module stays loadable on
        # dex_scale-only machines.
        from dextrah.training.dex_rl_artifacts import export_program_deployment_plan

        out_dir = os.path.join(ctx.run_dir, self.artifacts_subdir)
        os.makedirs(out_dir, exist_ok=True)
        export_program_deployment_plan(
            ctx.source.env.unwrapped.program, ctx.source.task, out_dir)

        if self.include_workflow_yaml and self.workflow_yaml_path:
            shutil.copy2(
                self.workflow_yaml_path,
                os.path.join(out_dir, "workflow.yaml"),
            )
```

A few things worth noting about this class:

1. **No magic.** Plain `__init__`, plain methods. The base class's
   `on_rollout_setup_complete` is a no-op; this subclass overrides
   it. The dispatcher only calls methods that have been overridden.
2. **Raising is safe.** If this hook runs on an env without a
   `.program` (e.g. Ant), it raises; the dispatcher logs the error
   and carries on, so a misfiring hook never kills the training loop.
3. **`ctx.source.env`** is how you reach the env. There's no
   process-specific `ctx.env` field — instead, you ask the source for
   whatever it has. Rollouts have `env`; learners have
   `algo`/`logger`. Same `HookContext` shape, different access.
4. **Deferred imports** of optional dependencies. dex_scale doesn't
   require dex to be installed; the import only fires
   when the hook actually runs.

### The companion built-in

A second hook ships with dex_scale to handle the upload side. Import it instead
of implementing logger discovery in a task hook:

```python
from dex_scale.lifecycle.builtins import UploadArtifactsDir
```

The [implementation](../../src/dex_scale/lifecycle/builtins.py) locates the
learner's upload-capable logger. It uploads top-level files by default;
`recursive=True` includes subdirectories. A missing logger or a failed upload
is reported without stopping training, so inspect the run's uploaded files.

The rollout-side hook (`DeploymentArtifacts`) drops files into
`<run_dir>/artifacts/`; the learner-side hook (`UploadArtifactsDir`)
walks the dir once, after the learner's first update, and pushes each
file through the attached logger (which on a wandb-enabled run uploads
them as run files). Every collector writes the same `deployment_plan.json`,
so the first collector to deliver data has already written it.

### Wiring them up in an experiment config

```python
# experiments/configs/dex_distill.py
from dex_scale.cluster.config import ExperimentConfig
from dex_scale.lifecycle import HookSpec
from dex_scale.lifecycle.builtins import UploadArtifactsDir
from dex_scale.integrations.dex import DeploymentArtifacts

config = ExperimentConfig(
    name="dex_distill",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Distill-Program"],
    learner="dex_rl", rollout="dex_rl",
    # ... per_node, task_args, wandb, etc.

    hooks=[
        HookSpec(DeploymentArtifacts,
                 args={"include_workflow_yaml": True,
                       "workflow_yaml_path": "scripts/osmo/dex_server_run.yaml"}),
        HookSpec(UploadArtifactsDir),
    ],
)
```

The example selects the stereo student task because it is the one that
deploys: its program carries a robot deployment plan. The teacher lift task
(`Dextrah-KukaAllegro-Pose-Lift-Program`) is marked `NO_DEPLOY`, so the same
hooks on a teacher run write no `deployment_plan.json` and upload only the
workflow YAML.

That's it. Launch the experiment as usual; the orchestrator
serializes the `hooks` list, forwards it to both worker processes,
and they call the right methods at the right times.

### What happens at runtime

```
┌───────────────────────────────────────────────────────────────┐
│  orchestrator (loads experiment config)                       │
│    hooks = [HookSpec(DeploymentArtifacts, {...}),             │
│             HookSpec(UploadArtifactsDir)]                     │
│    │                                                          │
│    └─ build_hooks_json() → JSON payload as CLI --hooks arg    │
└───────────────────────────────────────────────────────────────┘
        │                              │
        ▼                              ▼
┌───────────────────────┐    ┌────────────────────────┐
│ runners/rollout.py    │    │ runners/learner.py     │
│   parses --hooks       │    │   parses --hooks       │
│   → [HookSpec, ...]    │    │   → [HookSpec, ...]    │
│   passes to role       │    │   passes to role       │
└───────────────────────┘    └────────────────────────┘
        │                              │
        ▼                              ▼
┌───────────────────────┐    ┌────────────────────────┐
│ Rollout       │    │ Learner       │
│   instantiate_hooks    │    │   instantiate_hooks    │
│   (one instance per    │    │   (one instance per    │
│    spec)               │    │    spec)               │
│   ...                  │    │   ...                  │
│   setup() complete     │    │   first update logged  │
│   → dispatch(          │    │   → dispatch(          │
│      ROLLOUT_SETUP_…)  │    │      LEARNER_FIRST_…)  │
│                        │    │                        │
│   DeploymentArtifacts. │    │   UploadArtifactsDir.  │
│   on_rollout_setup_…() │    │   on_learner_first_…() │
│   ▼                    │    │   ▼                    │
│   writes plan into     │ ⇨ │   walks dir,           │
│   <run_dir>/artifacts/ │    │   logger.save_file()   │
└───────────────────────┘    └────────────────────────┘
```

Both processes instantiate **both** hooks (the experiment config
doesn't know which side will run which method). Each side only fires
the methods declared in its phase — `DeploymentArtifacts` doesn't
override `on_learner_first_update`, so it's a no-op on the
learner; `UploadArtifactsDir` doesn't override
`on_rollout_setup_complete`, so it's a no-op on the rollout. The
dispatcher detects the unoverridden methods (they still resolve to
the `Hook` base class's defaults) and skips them.

---

## Writing your own hook

The minimum viable hook:

```python
# my_project/dex_scale_hooks.py
from dex_scale.lifecycle import Hook, HookContext

class MyHook(Hook):
    def on_learner_setup_complete(self, ctx: HookContext) -> None:
        print(f"[MyHook] hello from {ctx.run_dir}")
```

Reference it from an experiment config:

```python
from dex_scale.cluster.config import ExperimentConfig
from dex_scale.lifecycle import HookSpec
from my_project.dex_scale_hooks import MyHook

config = ExperimentConfig(
    ...
    hooks=[HookSpec(MyHook)],
)
```

That's the whole API. A few constraints to know about:

1. **Your hook module must be importable from the worker process.**
   This means either install your package (`pip install -e .`) or
   put it on `PYTHONPATH`. The orchestrator serializes
   `(module, qualname)` for transit; the worker reconstructs the
   class with `importlib.import_module + getattr`.
   Installing a package after a persistent worker starts does not update that
   worker's import paths or cached modules. Before launching the next job, use
   `dex_scale sync --path /absolute/path/to/my-project/src --no_pull --servers localhost:9000`
   to register the import root and refresh its modules, or restart the idle worker
   pool with `dex_scale pool restart --servers localhost:9000` after installation.
   Use `src/` for a src-layout package, or the project directory for a flat layout:
   the path must directly contain `my_project/` and exist on each server.
   This does not replace hooks in a running job.
2. **`__init__` args must be JSON-serializable.** They ride the
   `--hooks` CLI arg. Strings, numbers, lists, dicts — all fine.
   Callables, classes, custom objects — not fine.
   `HookSpec` checks the class at config construction, but it does not call the
   constructor or validate its argument types. Constructor errors are reported
   when each learner or rollout instantiates the hooks.
3. **Ordinary hook exceptions are isolated.** Constructor failures are logged
   and that hook is skipped; handler exceptions are logged and other hooks
   still fire. Process interrupts and other `BaseException` subclasses are not
   swallowed by this mechanism.

---

## Adding a new phase

If you need a hook that fires somewhere we don't currently fire
(e.g. after each checkpoint save), it's three changes:

**1. Add the enum member** (`dex_scale/lifecycle/hook.py`):

```python
class Phase(str, Enum):
    ROLLOUT_SETUP_COMPLETE   = "rollout.setup_complete"
    LEARNER_SETUP_COMPLETE   = "learner.setup_complete"
    LEARNER_FIRST_UPDATE     = "learner.first_update"
    LEARNER_CHECKPOINT_SAVED = "learner.checkpoint_saved"  # NEW
```

**2. Add the no-op default on `Hook`** (same file):

```python
class Hook:
    ...
    def on_learner_checkpoint_saved(self, ctx: HookContext) -> None: pass
```

**3. Fire it at the right moment** (in `DexRLLearner.run`,
`CheckpointManager.step`, wherever fits):

```python
from dex_scale.lifecycle.hook import Phase, dispatch
from dex_scale.utils.paths import run_dir

dispatch(self._hooks, Phase.LEARNER_CHECKPOINT_SAVED,
         source=self, run_dir=run_dir(self.config),
         iteration=update, path=ckpt_path)
```

Anything passed as `**kwargs` to `dispatch` shows up in
`ctx.data` — that's how phase-specific extras travel.

The rule: **declare phases when you have a fire site for them.** We
deliberately don't pre-declare phases that aren't fired — that's
dead surface area and a maintenance trap.

---

## Reference summary

| Public name | Module | What it is |
|---|---|---|
| `Hook` | `dex_scale.lifecycle` | base class; subclass and override `on_<phase>` methods |
| `HookContext` | `dex_scale.lifecycle` | what every hook handler receives |
| `HookSpec` | `dex_scale.lifecycle` | dataclass — `(cls, args)`. Validates `cls` is a `Hook` subclass eagerly |
| `Phase` | `dex_scale.lifecycle` | enum of declared phases |
| `UploadArtifactsDir` | `dex_scale.lifecycle.builtins` | built-in: uploads `<run_dir>/<subdir>` via learner's logger |
| `DeploymentArtifacts` | `dex_scale.integrations.dex` | dex: writes `deployment_plan.json` on rollout setup |

| Method | Process | When |
|---|---|---|
| `on_rollout_setup_complete` | rollout | env / policy / buffer / IPC live |
| `on_learner_setup_complete` | learner | algorithm, replay and first policy published; ready |
| `on_learner_first_update` | learner | first update logged; logger attached, collectors' setup hooks done |

| `ExperimentConfig` field | Type | What |
|---|---|---|
| `hooks` | `list[HookSpec]` | hooks to instantiate in both worker processes |

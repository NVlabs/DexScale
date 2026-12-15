# Select physics and cameras

Isaac Lab validates physics and renderer names against the task's declared
presets. dex-scale routes selections to the environment factory; it does not
maintain a separate preset catalog.

```{raw} html
<section class="dex-manual-media" aria-labelledby="backends-in-motion">
  <div class="dex-media-heading"><h2 id="backends-in-motion">Backends in motion</h2><span>RIZON MANIPULATION</span></div>
  <div class="dex-manual-showcase">
    <figure>
      <video controls playsinline preload="none" poster="../../../_static/media/rizon-physx-v4.webp" aria-label="Rizon robot manipulating an object in a PhysX simulation">
        <source src="../../../_static/media/rizon-physx-v4.mp4" type="video/mp4">
        <a href="../../../_static/media/rizon-physx-v4.mp4">Watch the PhysX recording</a>.
      </video>
      <figcaption><strong>PhysX</strong><span>Rizon manipulation in a rendered workcell.</span></figcaption>
    </figure>
    <figure>
      <video controls playsinline preload="none" poster="../../../_static/media/rizon-newton.webp" aria-label="Rizon robot manipulating an object in a Newton simulation">
        <source src="../../../_static/media/rizon-newton.mp4" type="video/mp4">
        <a href="../../../_static/media/rizon-newton.mp4">Watch the Newton recording</a>.
      </video>
      <figcaption><strong>Newton</strong><span>Rizon manipulation with a different simulation backend.</span></figcaption>
    </figure>
  </div>
  <p class="dex-media-note">Project recordings with their supplied playback timing preserved. These illustrate backend output, not a matched quantitative benchmark. Physics and camera rendering are selected independently below.</p>
</section>
```

## Distinguish worker capability from task selection

| Command or field | Meaning |
| --- | --- |
| `dex_scale serve --enable_cameras` | Boolean startup capability for Kit cameras; takes no renderer value |
| `dex_scale serve --viz 0:0:kit` | Interactive viewer on a worker slot |
| `NodeConfig.physics` / `launch --physics NAME` | Physics preset for the incoming environment |
| `NodeConfig.camera_renderer` / `launch --enable_cameras NAME` | Camera renderer for the incoming environment |
| Omitted selection / `None` | Keep the task's own default |

For a task that declares PhysX and RTX presets, start a capable worker:

```bash
dex_scale serve --gpus 0:1 --enable_cameras
```

Then select the presets when launching its experiment:

```bash
dex_scale launch experiment.py --servers localhost:9000 \
    --physics physx --enable_cameras rtx
```

`experiment.py` here is your prepared camera-task config. Selecting a renderer
does not add cameras to a state-only environment. RTX requires Kit camera
capability or a Kit viewport at worker startup. A running worker cannot gain
that startup capability from a launch flag; restart its pool with cameras enabled.

Newton rendering does not enable Kit RTX. Common renderer names include `rtx`,
`isaacsim_rtx` and `newton_renderer`, but the task owns which selections exist.
The Kit path rejects `ovrtx`.

## Select per worker slot

Both fields accept one name or a map keyed by `"<gpu>:<worker_index>"`:

```python
physics={"0:0": "physx", "1:0": "newton"},
camera_renderer={"0:0": "rtx", "1:0": "newton_renderer"},
```

Use these only for tasks declaring the corresponding presets. The CLI form is:

```bash
dex_scale launch experiment.py --servers localhost:9000 \
    --physics 0:0:physx 1:0:newton \
    --enable_cameras 0:0:rtx 1:0:newton_renderer
```

Each specified slot must exist among the workers used by the run. Duplicate or
unused entries fail. Per-slot resolution needs HTTP discovery's worker index;
registry-only discovery cannot guess it. Unlisted slots keep their task defaults.

In multi-task training, tasks cycle over selected workers. A slot map binds a
preset to a **worker**, not to a task. Native selector tokens in `per_task_args`
remain task-specific defaults; explicit worker selections take precedence.

## Precedence and reuse

Named launch flags override every node's corresponding field after `--set`.
Explicit `NodeConfig` selections override resolved YAML/CLI task selectors;
omission preserves them. There is no inheritance from `DEX_PHYSICS` or
`DEX_CAMERA_RENDERER`.

Changing physics or rendering makes a retained environment build incompatible
and requires fresh simulation. A failed rollout can restart only on an idle
same-GPU worker that resolves to the same effective preset pair.

Set `learner="dex_rl", rollout="dex_rl"` to route these selections through Isaac Lab's environment
factory. There is no `--renderer` flag: Isaac Lab uses that namespace for a
different Kit setting.

## Reproduce a run

The resolved per-worker selections are saved in `dex_scale_launch_config.yaml`.
When every collector uses the same effective physics or renderer selection, the
learner also records it in `dex_rl_exp.yaml` under `task_overrides`. Standalone
DexRL playback, DexScale evaluation and the dashboard Policy Player therefore
inherit those training selections from the saved configuration.

Saved renderer selection does not enable Kit cameras on an already running
worker. Evaluation worker selection checks camera capability for the requested
video source only; it does not inspect the checkpoint's saved renderer. For a
saved RTX or custom Kit camera preset, start the evaluation pool with
`serve --enable_cameras`, or set `evaluation.gpu` (on demand, `eval run --gpu`)
to a GPU whose eligible idle workers all have that capability, even when no
video is requested. The dashboard Policy Player likewise needs a recorder
worker started with Kit cameras for these saved presets.

A mixed cohort has no single playback selection. The orchestrator warns, and the
learner omits the mixed selector; choose it explicitly from the launch record. Preserve both
configurations alongside checkpoints. This records the launch configuration;
later live collector changes are not folded into it. Retained-stage compatibility
checks and learner resume behavior are unchanged.

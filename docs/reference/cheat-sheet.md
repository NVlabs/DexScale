# DexScale cheat sheet

Common commands for a configured runtime. For the complete setup and expected
outputs, follow [your first experiment](../getting-started/first-run.md). For
every option and default, use the [generated CLI reference](../cli_reference.md).

## Targets and paths

| Value | Meaning |
| --- | --- |
| `localhost:9000` | A DexScaleServer address reachable from the CLI machine; replace it with your host or forwarded port |
| `ant_quickstart` | The example's `ExperimentConfig.name`; the server creates a timestamped run name |
| `$RUN_NAME` | The exact timestamped run name copied from launch output or the `Run` field of status |
| Experiment `.py` | Loaded on the CLI machine; its dependencies must be importable there |
| Learner checkpoint or `--config` YAML | Resolved on each learner server; provide the same available path on all nodes |
| Playback artifacts | Resolved on the machine running DexRL's `scripts/play.py`; retrieve remote artifacts first |

Pass `--servers` explicitly to keep the target set visible. It accepts multiple
addresses, such as `--servers node-a:9000 node-b:9000`; a `NodeConfig` list follows
that order. `wait_ready` requires this flag. Other commands may use configured
or discovered servers when it is omitted.

**Use exact experiment or run names.** `learner` mutations require the complete
cohort. `stop` resolves an experiment name or config to one active run and refuses
multiple active matches before stopping anything. An exact run selects that run
and its numeric `_rankN` scripts. `logs` uses the same exact experiment boundary,
chooses its newest active run (otherwise its latest completed run), and includes
only that run's rollout errors. An exact script or run name takes priority;
config paths work for both commands. CI-prefixed runs resolve through live learner
controls; after a CI run finishes, pass its exact run name.

Native DexRL playback takes
an explicit local checkpoint or W&B reference; it does not select a DexScale
experiment by name.

## Start, train and inspect

Start the service in the GPU runtime and leave its terminal open:

```bash
dex_scale serve --gpus 0:1 --http_port 9000
```

`0:1` creates one simulator worker on GPU 0. Learner processes are started by
`launch`; a GPU used only by a learner does not need a simulator worker.

In another terminal, from the DexScale checkout:

```bash
dex_scale wait_ready --servers localhost:9000 --timeout 900
dex_scale status --servers localhost:9000
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000
```

Copy this launch's exact timestamped run name before controlling it:

```bash
RUN_NAME='ant_quickstart_ACTUAL_TIMESTAMP'
```

| Action | Command |
| --- | --- |
| Inspect jobs and workers | `dex_scale status --servers localhost:9000` |
| Read the latest log lines | `dex_scale logs "$RUN_NAME" --servers localhost:9000 --tail 100` |
| Read the error stream | `dex_scale logs "$RUN_NAME" --servers localhost:9000 --stderr --tail 100` |
| Inspect learner state as JSON | `dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json` |
| Open the terminal dashboard | `dex_scale dashboard --servers localhost:9000` |
| End the experiment and its rollout scripts | `dex_scale stop "$RUN_NAME" --servers localhost:9000` |

`launch` waits for the first completed learner update by default. Use
`--submit_only` to return after submission, or `--wait` to wait for every
rank to exit and propagate a nonzero result. `logs` returns a snapshot; rerun it
for new lines. Ending an experiment leaves the worker service available. Ctrl+C
in the service terminal shuts down that pool.

## Play a saved policy

Run where the simulator and saved run artifacts are available, with a sibling
DexRL checkout:

```bash
python ../dex-rl/scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint /absolute/path/to/checkpoint.pth \
    --num_envs 4 --num_episodes 5 --max_steps 5000 \
    physics=isaacsim_physx
```

Use an exact checkpoint for comparisons. See
[playback](../tutorials/03_playing_policies.md) for W&B references, visualization,
remote retrieval and task-conditioned policies.

## Change configuration in the owning layer

| Setting | Owner and example |
| --- | --- |
| Implementation | `ExperimentConfig.learner` and `ExperimentConfig.rollout`, both `"dex_rl"` by default |
| Task and seed | `ExperimentConfig.tasks`, `ExperimentConfig.seed` |
| Rollout and learner placement | `NodeConfig.rollout_gpus`, `NodeConfig.learner_gpus` |
| Worker environment count | `NodeConfig.envs_per_rollout` |
| Physical replay capacity and reads | `NodeConfig.replay_buffer`: `capacity_slots`, `learner_read` |
| Whole-horizon intake | `NodeConfig.learner_batch_slots` for PPO/DAgger |
| Algorithm and budget | `task_args`: `algorithm`, `algo_cfg.num_updates` |
| Window layout | `task_args["buffer.window_mode"]`: `default`, `logical`, `trailing` |
| Replay sampling, retention and pacing | DexRL's `algo_cfg.replay`, overridden through `task_args` |
| Physics and camera renderer | `NodeConfig.physics`, `NodeConfig.camera_renderer` |
| W&B | `ExperimentConfig.wandb=None` disables it |

One replay slot is one environment's horizon. Changing worker width requires
compatible replay capacity, learner intake and minibatch sizes. See
[configuration ownership](../guides/configuration.md) before changing geometry.

For a new run with a different seed and budget:

```bash
dex_scale launch experiments/configs/ant_quickstart.py --servers localhost:9000 \
    --set seed=7 wandb=null 'task_args={"algo_cfg.num_updates":100}' --wait
```

Mappings merge recursively. Override `task_args` as a JSON mapping to preserve
its dotted DexRL keys. Named `--physics`, `--enable_cameras NAME` and
`--rollout_stage fresh|reuse` overrides apply after `--set` on every node.
On `serve`, `--enable_cameras` is instead a boolean startup capability; see
[physics and cameras](../guides/physics-cameras.md).

## Replace a learner while keeping rollouts loaded

Use these before ordinary budget completion ends the experiment. Include every
server in the run and replace the example checkpoint path with an existing file
on every learner node.

```bash
dex_scale learner status "$RUN_NAME" --servers localhost:9000 --json
dex_scale learner stop "$RUN_NAME" --servers localhost:9000
dex_scale learner start "$RUN_NAME" --servers localhost:9000 \
    --checkpoint /checkpoints/ant/latest.pth
```

To combine stop and start for a running learner:

```bash
dex_scale learner restart "$RUN_NAME" --servers localhost:9000 \
    --checkpoint /checkpoints/ant/latest.pth
```

`start` requires every learner to be stopped and drained. Start/restart requires
exactly one of `--checkpoint PATH` or `--fresh_start`; the latter intentionally
resets training. Replacement creates fresh replay allocations. `--config PATH`
adds a permitted learner-only YAML overlay, not a new experiment configuration.

Learner stop is not a consumption pause, and `--rollout_stage reuse` controls a
different lifetime between separate rollout scripts. For uncertain control
outcomes, inspect status and follow the
[lifecycle recovery guide](../guides/learner-lifecycle.md#recover-a-control-operation)
before retrying. A command timeout does not cancel the operation.

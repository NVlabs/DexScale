# Policy Library

**Add a run to a local library that points at its W&B checkpoint.**

- **Duration**: 5 minutes
- **Level**: Beginner
- **Prerequisites**: A run on W&B you want to keep around
- **What you'll learn**: `dex_scale policy {add, list, show, remove, clear}`

---

## What it is

A flat on-disk registry at `~/.cache/dex_scale/policy_library/<task>/<name>.yaml` (relocate it with
`DEX_SCALE_POLICY_LIBRARY`); by default, checkouts and dashboards running as the same user share it.
Cross-user sharing requires a common `DEX_SCALE_POLICY_LIBRARY` path and file permissions.
Each entry points at the W&B checkpoint URI, records metrics for its checkpoint
selection, and records local git
provenance. Calling `add` is the assertion that the policy is good
enough — no thresholds to type.

Ordinary entries reference run files. `--snapshot` freezes a checkpoint and its
available configuration sidecars into an immutable W&B artifact version, so later
uploads to the run cannot change the banked weights.

---

## Add

```bash
dex_scale policy add lift_teacher_v1 \
    --wandb_run https://wandb.ai/ENTITY/PROJECT/runs/RUN_ID
```

Replace `ENTITY/PROJECT/RUN_ID` with a real run you can access. The identifiers
and output values below are examples, not a downloadable public run. The command:

1. Parses the W&B URL → `(entity, project, run_id)`.
2. Resolves the task from `r.config["task"]`, then `task_id`, then the first `tasks` entry.
3. For the default trained-out selection, snapshots `r.summary` (latest values of every logged metric) as the
   `metrics:` block — filters out W&B internals (`_step`, `_runtime`, …).
4. For that default selection, records `at_iter` (from `summary.update`).
5. Captures the local git branch + commit + UTC date.
6. Writes `<library>/<task>/<name>.yaml`.

Optional: `--task <id>` (override the discovered task; required if none is available),
`--parent <name>`, `--notes "..."`, `--force` (overwrite).

### Select and freeze a checkpoint

The default selects the trained-out (`latest_*.pth`) policy. `--best_group adr50`
selects that specific `Best/adr50` bucket; a high-scoring lower-difficulty bucket
is never chosen automatically.

A `--best_group` entry stores only that bucket's `Best/<group>` score in
`metrics`; the remaining latest run metrics live separately in `run_summary`.
Its `at_iter` is unknown because stable best-checkpoint filenames carry no update
counter. Adding a mutable reference does not download weights. With `--snapshot`,
the update counter comes from the checkpoint bytes already downloaded.

To bank one exact run file:

```bash
dex_scale policy add lift_adr50 \
    --wandb_run https://wandb.ai/ENTITY/PROJECT/runs/RUN_ID \
    --snapshot --file nn/best_adr50.pth
```

`--file` requires `--snapshot` and cannot be combined with `--best_group`.
It accepts the full W&B run-file path or a unique filename; ambiguous filenames
fail with the matching paths. The download is checked against W&B's size and MD5
before publishing. The snapshot includes available `configs/dex_rl_exp.yaml` and
`dex_scale_launch_config.yaml` from the same run. These are the run's recorded
configs, not a reconstruction of configuration changes at an older checkpoint.

The entry names an immutable `wandb-artifact://...:vN/nn/<file>` checkpoint,
records its checksum, size and saved update counter, and points `config` at the
same artifact when its recipe was available. If the source has no recipe, the
snapshot records that absence and does not link to a mutable run config.

A `--file` entry omits run-summary metrics and the `best` block: those values
may describe a different checkpoint. Its update counter comes from the selected file.

---

## Browse

```bash
dex_scale policy list                            # all entries
dex_scale policy list --task <task_id>           # filter by task
dex_scale policy show lift_teacher_v1            # full yaml
```

`list` prints:

```
TASK                                   NAME             HEADLINE                  ITER  DATE
Dextrah-KukaAllegro-Pose-Lift-Program  lift_teacher_v1  ep_rew_mean=3493.2        3867  2026-06-03
```

The headline uses available ADR and success-rate metrics, then reward or another
recorded metric. A `--best_group` entry shows its selected bucket score and does
not present the latest run's capability as the selected checkpoint's capability.

---

## Replay

Frozen entries use `wandb-artifact://` references. Play them through DexScale's
Policy Player, which resolves that scheme, or localize the checkpoint before
calling dex-rl's standalone player:

```bash
ckpt=$(dex_scale policy show lift_teacher_v1 | grep '^checkpoint:' | cut -d' ' -f2)
local_ckpt=$(python -c 'import sys; from dex_scale.utils.checkpoint_spec import localize_checkpoint; print(localize_checkpoint(sys.argv[1]))' "$ckpt" | tail -n 1)
python ../dex-rl/scripts/play.py --task TASK_ID --checkpoint "$local_ckpt" --num_envs 4
```

Replace `TASK_ID` with the entry's task and supply `--task_module` when registration
is needed. Localization keeps the snapshot's saved configuration beside its weights.
See [playback instructions](03_playing_policies.md).

---

## Remove

```bash
dex_scale policy remove lift_teacher_v1
```

Cleans up an empty task directory automatically.

To wipe the library, or one task's entries, `clear` lists what it will delete and asks first
(`--force` skips the prompt, needed from scripts):

```bash
dex_scale policy clear --task Dextrah-KukaAllegro-Pose-Lift-Program
dex_scale policy clear --force
```

---

## Entry shape

The optional `best.scores` block holds the run summary's `Best/*` scores for all
groups; `best.picked` identifies the requested group.

```yaml
name: lift_teacher_v1
task: Dextrah-KukaAllegro-Pose-Lift-Program
checkpoint: wandb:ENTITY/PROJECT/RUN_ID
config:     wandb:ENTITY/PROJECT/RUN_ID:configs/dex_rl_exp.yaml
wandb_url:  https://wandb.ai/ENTITY/PROJECT/runs/RUN_ID
metrics:
  Env/ep_rew_mean:           3493.2
  Info/in_success_region:    0.68
  Info/num_adr_increases:    17.9
at_iter: 3867
trained_on:
  branch: feature/multi-learner-ddp
  commit: 1c4e88b
  date:   '2026-06-03T13:40:12Z'
notes:  ...
parent: lift_teacher_v0    # optional
```

`trained_on` is auto-captured from `git`. For the default selection, `metrics:`
reflects the run's state at the moment you ran `add`. A `--best_group` entry has
the selected bucket score in `metrics:` and the latest run values in `run_summary:`.

---

## Where it lives

`~/.cache/dex_scale/policy_library/<task>/<name>.yaml` (or `$DEX_SCALE_POLICY_LIBRARY`). Local-first:
plain yaml outside any checkout, so the same user's worktrees and dashboard read one library; promote to a
dedicated registry later if you outgrow yaml.

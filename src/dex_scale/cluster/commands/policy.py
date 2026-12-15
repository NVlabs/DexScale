# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale policy`` — local policy library.

Flat on-disk registry at ``~/.cache/dex_scale/policy_library/<task>/<name>.yaml``.
``DEX_SCALE_POLICY_LIBRARY`` relocates the library. Each
entry points at a W&B checkpoint URI plus a snapshot of the run's
logged metrics. Ordinary entries reference run files; ``add --snapshot``
freezes the checkpoint as an immutable W&B artifact named after the
entry (a live run keeps overwriting its ``latest_*.pth``) and points
the entry's ``checkpoint`` at that artifact instead of the run.

The default library is shared by every checkout and the dashboard for the same user.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import yaml

from dex_scale.utils.checkpoint_spec import WANDB_ARTIFACT_SCHEME
from dex_scale.utils.revision_pins import LAUNCH_CONFIG

_WANDB_RE = re.compile(
    r"^(?:https?://(?:wandb\.ai|api\.wandb\.ai)/(?P<entity>[^/]+)/"
    r"(?P<project>[^/]+)/runs/(?P<run>[^/?#]+)|"
    r"wandb:(?P<wbentity>[^/]+)/(?P<wbproject>[^/]+)/(?P<wbrun>[^/:?#]+))$"
)
_WANDB_INTERNAL = ("_step", "_runtime", "_timestamp", "_wandb")


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists() and (p / "experiments").is_dir():
            return p
    return Path.cwd()


POLICY_LIBRARY_ENV = "DEX_SCALE_POLICY_LIBRARY"
DEFAULT_POLICY_LIBRARY = Path("~/.cache/dex_scale/policy_library")


def library_root() -> Path:
    """Directory holding ``<task>/<name>.yaml`` entries.

    By default, checkouts and dashboards running as the same user share this library.
    Cross-user sharing requires a common ``DEX_SCALE_POLICY_LIBRARY`` path and file permissions.
    """
    return Path(os.environ.get(POLICY_LIBRARY_ENV, str(DEFAULT_POLICY_LIBRARY))).expanduser()


def _entry_path(name: str) -> Path | None:
    for p in library_root().rglob(f"{name}.yaml"):
        return p
    return None


def _git_branch_commit() -> tuple[str, str]:
    try:
        b = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=_repo_root(), text=True).strip()
        c = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=_repo_root(), text=True).strip()
        return b, c
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", "unknown"


def _parse_wandb_ref(url_or_uri: str) -> tuple[str, str, str]:
    """``(entity, project, run_id)`` from a URL or bare ``wandb:`` run URI.

    A ``:alias`` or ``#best`` suffix is rejected: dex-rl reads ``wandb:e/p/run:x``
    as an artifact ref, so the checkpoint choice is made by ``--best_group``.
    """
    m = _WANDB_RE.match(url_or_uri.strip())
    if not m:
        raise ValueError(
            f"unrecognized W&B reference: {url_or_uri!r}\n"
            f"expected https://wandb.ai/<entity>/<project>/runs/<run_id>\n"
            f"     or  wandb:<entity>/<project>/<run_id> (pick a bucket with --best_group)"
        )
    return (
        m.group("entity") or m.group("wbentity"),
        m.group("project") or m.group("wbproject"),
        m.group("run") or m.group("wbrun"),
    )


def _fetch_wandb_metadata(entity: str, project: str, run_id: str) -> dict:
    """Return ``{task, metrics, at_iter}`` from the W&B run."""
    import wandb  # raised to caller if not installed

    run = wandb.Api().run(f"{entity}/{project}/{run_id}")
    summary = dict(run.summary or {})
    metrics = {
        k: v
        for k, v in sorted(summary.items())
        if not any(k == ik or k.startswith(ik + ".") for ik in _WANDB_INTERNAL)
        and isinstance(v, (int, float, str, bool))
    }
    # dex_scale logs ``tasks`` (list) on the top-level config; dex_rl
    # standalone runs put it under ``task`` / ``task_id``. Take the first
    # task when it's a list (multi-task entries are out of scope for now).
    tasks_field = run.config.get("tasks")
    task = (
        run.config.get("task")
        or run.config.get("task_id")
        or (tasks_field[0] if isinstance(tasks_field, list) and tasks_field else None)
    )
    # ``Best/*`` keys come from CheckpointManager.best_scores via the
    # dex_scale learner, one per bucket (e.g. ADR level).
    bests = {k[len("Best/") :]: v for k, v in summary.items() if k.startswith("Best/") and isinstance(v, (int, float))}
    return {
        "task": task,
        "metrics": metrics,
        "at_iter": summary.get("update") or summary.get("iteration"),
        "bests": bests,
    }


def _hex_md5(reported: str | None) -> str | None:
    """A W&B file's ``md5`` is the base64 of the raw digest; a bare hex digest passes through."""
    if not reported:
        return None
    if re.fullmatch(r"[0-9a-f]{32}", reported):
        return reported
    return base64.b64decode(reported).hex()


def _download_run_file(f, dest: Path) -> dict:
    """Stream a W&B run file to ``dest`` and verify its size and md5.

    ``File.download`` has returned truncated multi-hundred-MB checkpoints without an error
    (2026-09-24), so the bytes come from ``direct_url`` and are checked against the file's
    own digest before anything is frozen from them.
    """
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5()
    size = 0
    with requests.get(f.direct_url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as out:
            for chunk in r.iter_content(chunk_size=1 << 20):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
    expected_size = getattr(f, "size", None)
    if expected_size and size != expected_size:
        raise RuntimeError(f"{f.name}: downloaded {size} bytes, W&B reports {expected_size}")
    expected_md5 = _hex_md5(getattr(f, "md5", None))
    if expected_md5 and digest.hexdigest() != expected_md5:
        raise RuntimeError(f"{f.name}: md5 {digest.hexdigest()} != W&B {expected_md5}")
    return {"md5": digest.hexdigest(), "size": size}


def _pick_checkpoint_file(names, best_group: str | None, *, checkpoint_file: str | None = None) -> str:
    """Select an exact run file, or the trained-out / explicitly requested best bucket."""
    if checkpoint_file is not None:
        if best_group is not None:
            raise ValueError("--file and --best_group cannot be combined")
        path = Path(checkpoint_file)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".pth":
            raise ValueError("--file must be a relative W&B run-file path ending in .pth")
        if checkpoint_file in names:
            return checkpoint_file
        hits = [n for n in names if Path(n).name == checkpoint_file] if len(path.parts) == 1 else []
        if len(hits) > 1:
            raise ValueError(f"--file {checkpoint_file!r} is ambiguous; use one of the full paths: {sorted(hits)}")
        if not hits:
            raise FileNotFoundError(f"run has no checkpoint file {checkpoint_file!r}")
        return hits[0]
    prefix = f"best_{best_group}_" if best_group else "latest_"
    hits = sorted(n for n in names if n.endswith(".pth") and Path(n).name.startswith(prefix))
    if not hits:
        found = sorted(n for n in names if n.endswith(".pth")) or "none"
        raise FileNotFoundError(f"run has no {prefix}*.pth checkpoint file (found {found})")
    return hits[0]


def _checkpoint_update(path: Path) -> int | None:
    """The update counter inside a dex-rl checkpoint; None when torch is unavailable or the file carries none.

    A bank's metadata has disagreed with the file's own counter before (11838 vs 11800); the file is
    what a continuation's ``num_updates`` arithmetic must start from.
    """
    try:
        import torch
    except ImportError:
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - unsafe or unreadable counter metadata is optional
        return None
    if not isinstance(state, dict):
        return None
    for key in ("update", "iteration", "epoch"):
        if isinstance(state.get(key), int):
            return state[key]
    return None


SNAPSHOT_SIDECARS = ("configs/dex_rl_exp.yaml", LAUNCH_CONFIG)
"""Run files frozen beside ``nn/<checkpoint>``: the run config play/eval read next to ``nn/``, and the
launch config whose ``resolved_dependencies`` pin a replay's task code."""


def _stage_snapshot(
    files: dict,
    workdir: Path,
    best_group: str | None,
    download=_download_run_file,
    *,
    checkpoint_file: str | None = None,
) -> tuple[str, dict, dict, str]:
    """Download the checkpoint and its sidecars into a run-directory layout under ``workdir``.

    Returns artifact path, staged files, checksums, and original run-file path.
    """
    source = _pick_checkpoint_file(files, best_group, checkpoint_file=checkpoint_file)
    rel = f"nn/{Path(source).name}"
    staged = {rel: workdir / rel}
    # Keep checkpoint-specific launch provenance when the run has been relaunched.
    attachment = str(Path(source).with_suffix("")) + "_" + LAUNCH_CONFIG
    if attachment not in files and any(name.endswith("_" + LAUNCH_CONFIG) for name in files):
        raise RuntimeError("selected checkpoint predates per-checkpoint provenance; pin its task revision explicitly")
    checks = download(files[source], staged[rel])
    if attachment in files:
        destination = f"nn/{Path(attachment).name}"
        staged[destination] = workdir / destination
        download(files[attachment], staged[destination])
    for side in SNAPSHOT_SIDECARS:
        f = files.get(side) or files.get(Path(side).name)
        if f is not None:
            staged[side] = workdir / side
            download(f, staged[side])
    return rel, staged, checks, source


def _publish_snapshot(entity: str, project: str, name: str, staged: dict, metadata: dict) -> str:
    """Log ``staged`` as the next version of the W&B model artifact ``name``; returns that version (``vN``)."""
    import wandb

    artifact = wandb.Artifact(
        name,
        type="model",
        metadata=metadata,
        description=f"dex_scale policy library snapshot of run {metadata.get('source_run')}",
    )
    for rel, path in staged.items():
        artifact.add_file(str(path), name=rel)
    with wandb.init(
        entity=entity,
        project=project,
        job_type="policy-snapshot",
        name=f"policy-snapshot-{name}",
        tags=["policy-library"],
        settings=wandb.Settings(silent=True),
    ) as run:
        logged = run.log_artifact(artifact)
        logged.wait()
    return logged.version


def snapshot_checkpoint(
    entity: str,
    project: str,
    run_id: str,
    *,
    name: str,
    best_group: str | None,
    checkpoint_file: str | None = None,
    workdir: Path | None = None,
) -> tuple[str, dict]:
    """Freeze a run's checkpoint as the immutable artifact ``name``; returns ``(checkpoint spec, snapshot record)``.

    The artifact mirrors a run directory (``nn/<file>.pth``, ``configs/dex_rl_exp.yaml``,
    ``dex_scale_launch_config.yaml``), so every consumer that localizes it
    (:func:`dex_scale.utils.checkpoint_spec.localize_checkpoint`: learner restore, play, eval,
    replay pins) finds the sidecars where it looks for them beside a local checkpoint. A run's
    ``latest_*.pth`` keeps changing while it trains; an artifact version does not.
    """
    import wandb

    run = wandb.Api().run(f"{entity}/{project}/{run_id}")
    files = {f.name: f for f in run.files()}
    staging = (
        tempfile.TemporaryDirectory(prefix="dex_scale_policy_snapshot_") if workdir is None else nullcontext(workdir)
    )
    with staging as directory:
        rel, staged, checks, source = _stage_snapshot(
            files, Path(directory), best_group, checkpoint_file=checkpoint_file
        )
        update = _checkpoint_update(staged[rel])
        metadata = {
            "source_run": f"{entity}/{project}/{run_id}",
            "source_run_name": run.name,
            "source_file": source,
            "md5": checks["md5"],
            "size": checks["size"],
            "update": update,
            "best_group": best_group,
        }
        version = _publish_snapshot(entity, project, name, staged, metadata)
        checkpoint = f"{WANDB_ARTIFACT_SCHEME}{entity}/{project}/{name}:{version}/{rel}"
        record = {
            "artifact": f"{entity}/{project}/{name}:{version}",
            "file": rel,
            "source_file": source,
            "md5": checks["md5"],
            "size": checks["size"],
            "update": update,
            "sidecars": sorted(k for k in staged if k != rel),
        }
        return checkpoint, record


def run_policy_add(
    *,
    name: str,
    wandb_run: str,
    task: str | None = None,
    parent: str | None = None,
    notes: str | None = None,
    force: bool = False,
    best_group: str | None = None,
    snapshot: bool = False,
    checkpoint_file: str | None = None,
) -> int:
    if checkpoint_file is not None:
        if not snapshot:
            print("[policy] --file requires --snapshot to freeze the selected checkpoint.", file=sys.stderr)
            return 1
    from wandb.errors import CommError

    entity, project, run_id = _parse_wandb_ref(wandb_run)
    try:
        meta = _fetch_wandb_metadata(entity, project, run_id)
    except (CommError, ValueError) as error:
        # Older SDKs raise ValueError; newer SDKs use a subclass with the same message.
        if not isinstance(error, CommError) and not str(error).startswith("Could not find run "):
            raise
        print(f"[policy] Could not read W&B run {entity}/{project}/{run_id}: {error}", file=sys.stderr)
        return 1

    task = task or meta["task"]
    if not task:
        print("[policy] W&B run has no 'task' in config — pass --task.", file=sys.stderr)
        return 1

    # The trained-out checkpoint is the default: a bucket's peak score lands at
    # low curriculum difficulty, so the top-scoring bucket is the wrong policy
    # to bank. A bucket is an explicit choice, in dex-rl's ``#best:<group>`` form.
    if best_group is not None and best_group not in meta["bests"]:
        print(
            f"[policy] run has no Best/{best_group} bucket; available: {sorted(meta['bests']) or 'none'}",
            file=sys.stderr,
        )
        return 1
    run_ref = f"wandb:{entity}/{project}/{run_id}"
    checkpoint = f"{run_ref}#best:{best_group}" if best_group else run_ref

    path = library_root() / task / f"{name}.yaml"
    if path.exists() and not force:
        print(f"[policy] {path} exists (use --force)", file=sys.stderr)
        return 1

    frozen = None
    if snapshot:
        # Freeze before the entry is written: the entry must name an artifact version that exists.
        checkpoint, frozen = snapshot_checkpoint(
            entity, project, run_id, name=name, best_group=best_group, checkpoint_file=checkpoint_file
        )

    # Stable best filenames carry no update counter. A snapshot can read the
    # counter from the bytes it already downloads; a mutable reference leaves it unknown.
    at_iter = None if checkpoint_file is not None or best_group is not None else meta["at_iter"]
    branch, commit = _git_branch_commit()
    entry = {
        "name": name,
        "task": task,
        "checkpoint": checkpoint,
        "config": f"{run_ref}:configs/dex_rl_exp.yaml",
        "wandb_url": f"https://wandb.ai/{entity}/{project}/runs/{run_id}",
        "metrics": {} if checkpoint_file is not None or best_group is not None else meta["metrics"],
        "at_iter": at_iter,
        "trained_on": {
            "branch": branch,
            "commit": commit,
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        },
    }
    if best_group is not None:
        entry["metrics"] = {f"Best/{best_group}": meta["bests"][best_group]}
        entry["run_summary"] = meta["metrics"]
    if frozen is not None:
        # ``checkpoint`` now names the artifact; the run stays recorded for provenance and ``--best_group`` reads.
        entry["source_run"] = f"{run_ref}#best:{best_group}" if best_group else run_ref
        entry["snapshot"] = frozen
        if "configs/dex_rl_exp.yaml" in frozen["sidecars"]:
            entry["config"] = f"{WANDB_ARTIFACT_SCHEME}{frozen['artifact']}/configs/dex_rl_exp.yaml"
        else:
            entry.pop("config")
        if frozen.get("update") is not None:
            entry["at_iter"] = frozen["update"]  # the file's own counter, not the summary row it was banked at
    if meta["bests"] and checkpoint_file is None:
        entry["best"] = {"scores": meta["bests"]}  # {tag: score} — all buckets
        if best_group:
            entry["best"]["picked"] = best_group
    if parent:
        entry["parent"] = parent
    if notes:
        entry["notes"] = notes

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(entry, f, sort_keys=False)
    where = f" frozen as {frozen['artifact']} (md5 {frozen['md5'][:8]})" if frozen else ""
    iteration = str(entry["at_iter"]) if entry["at_iter"] is not None else "unknown"
    print(f"[policy] wrote {path} ({len(entry['metrics'])} metric(s), iter {iteration}){where}")
    return 0


# Headline metric for `list` — first match wins, falls back to first
# metric in the snapshot if none of these are present. (Used only when the
# capability headline can't be built — see _capability_headline.)
_HEADLINE_KEYS = (
    "Env/ep_rew_mean",
    "Info/in_success_region",
    "Info/num_adr_increases",
)


def _capability_headline(metrics: dict, best_scores: dict) -> str | None:
    """A policy's strength is ADR x SR, not reward. Present ``CAP a (ADR n / SR s)``
    where CAP = (ADR / ADR_ceiling) x SR — the ceiling is derived per-task from the
    run's own ``Best/adrN`` buckets (max N), so it's generic across tasks. Falls back
    gracefully: no ADR (e.g. tube) -> ``SR s``; nothing usable -> None."""
    adr = metrics.get("Info/num_adr_increases")
    if adr is None:
        adr = metrics.get("Info/adr_num_increments")
    sr = metrics.get("Info/in_success_region")
    levels = [int(str(k)[3:]) for k in (best_scores or {}) if str(k).startswith("adr") and str(k)[3:].isdigit()]
    ceiling = max(levels) if levels else None
    parts = []
    if adr is not None and sr is not None and ceiling:
        parts.append(f"CAP {min(adr / ceiling, 1.0) * sr:.2f}")
    if adr is not None:
        parts.append(f"ADR {adr:.0f}")
    if sr is not None:
        parts.append(f"SR {sr:.2f}")
    if not parts:
        return None
    return parts[0] + (f" ({', '.join(parts[1:])})" if len(parts) > 1 else "")


def run_policy_list(task: str | None = None) -> int:
    root = library_root()
    if not root.exists():
        print("[policy] empty")
        return 0
    pattern = f"{task}/*.yaml" if task else "*/*.yaml"
    rows = []
    for p in sorted(root.glob(pattern)):
        try:
            d = yaml.safe_load(p.read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        metrics = d.get("metrics") or {}
        headline = _capability_headline(metrics, (d.get("best") or {}).get("scores") or {})
        if headline is None:  # no ADR/SR — fall back to reward / first metric
            hk = next((k for k in _HEADLINE_KEYS if k in metrics), next(iter(metrics), None))
            headline = f"{hk.rsplit('/', 1)[-1]}={metrics[hk]}" if hk else "—"
        rows.append(
            (
                d.get("task", "?"),
                d.get("name", p.stem),
                headline,
                str(d["at_iter"]) if d.get("at_iter") is not None else "unknown",
                d.get("trained_on", {}).get("date", "?")[:10],
            )
        )
    if not rows:
        print("[policy] no entries" + (f" for {task!r}" if task else ""))
        return 0
    hdr = ("TASK", "NAME", "HEADLINE", "ITER", "DATE")
    w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(5)]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    print("  ".join("-" * w[i] for i in range(5)))
    for r in rows:
        print("  ".join(str(r[i]).ljust(w[i]) for i in range(5)))
    return 0


def run_policy_show(name: str) -> int:
    path = _entry_path(name)
    if path is None:
        print(f"[policy] no entry {name!r}", file=sys.stderr)
        return 1
    print(f"# {path}")
    print(path.read_text(), end="")
    return 0


def run_policy_clear(task: str | None = None, force: bool = False) -> int:
    """Delete every library entry, or only ``task``'s; asks first unless ``force``."""
    root = library_root()
    pattern = f"{task}/*.yaml" if task else "*/*.yaml"
    entries = sorted(root.glob(pattern)) if root.exists() else []
    if not entries:
        print(f"[policy] nothing to clear{f' for task {task!r}' if task else ''}")
        return 0
    for p in entries:
        print(f"  {p.parent.name}/{p.stem}")
    if not force:
        if not sys.stdin.isatty():
            print(
                "[policy] refusing to clear without confirmation on a non-interactive stdin; pass --force",
                file=sys.stderr,
            )
            return 1
        if input(
            f"Delete these {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}? [y/N] "
        ).strip().lower() not in ("y", "yes"):
            print("Cancelled.")
            return 0
    for p in entries:
        p.unlink()
        try:
            p.parent.rmdir()
        except OSError:
            pass
    print(f"[policy] cleared {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}")
    return 0


def run_policy_remove(name: str) -> int:
    path = _entry_path(name)
    if path is None:
        print(f"[policy] no entry {name!r}", file=sys.stderr)
        return 1
    path.unlink()
    try:
        path.parent.rmdir()
    except OSError:
        pass
    print(f"[policy] removed {path}")
    return 0

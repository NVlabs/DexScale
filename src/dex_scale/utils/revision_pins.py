# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Replay a checkpoint on the task-code revisions its training run recorded.

A run launched through ``dex_scale launch`` uploads ``dex_scale_launch_config.yaml`` with
``resolved_dependencies`` (path, resolved commit, dirty flag per dependency). A play that
asks to replay on that revision pins the task-code repos to those commits: each pinned
repo gets a detached git worktree under a recorder-private root, that worktree is put
first on the import path for the duration of the play, and the shared checkouts the
host's collectors run on are never touched. Infrastructure the worker keeps loaded for
its lifetime (dex_scale, dex-rl, Isaac Lab) cannot be swapped this way: a differing
revision there is refused and needs a recorder started on that revision.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

#: Repository directory name → top-level package it provides. Only these are replayable.
REPLAYABLE = {"dex": "dextrah", "fabrics-sim": "fabrics_sim"}
#: Packages a repo's tree ships beside its own: a pin of the repo imports them from the pinned tree too.
CARRIED = {"dex": ("dex_tensors",)}
#: The repo dex_tensors had of its own before dex shipped it; a run recording it is older.
SEPARATE_ENGINE_REPO = "dex-tensors"
PRE_FOLD_ADVICE = (
    "the run predates dex_tensors shipping inside dex (it recorded a separate dex-tensors "
    "checkout); replay it on a recorder started from the run's recorded workspace"
)
#: Dependencies the worker runs itself; compared against the recorder's build, never pinned.
INFRASTRUCTURE = {"dex-rl": "dex_rl", "dex_rl": "dex_rl", "dex_scale": "dex_scale", "dex-scale": "dex_scale"}
WORKTREE_ROOT = Path("~/.cache/dex_scale/replay_worktrees").expanduser()
LAUNCH_CONFIG = "dex_scale_launch_config.yaml"


def _launch_record(run, checkpoint: str | None = None) -> list[dict[str, Any]] | None:
    """``resolved_dependencies`` from a W&B run's uploaded launch config; None when it has none."""
    import requests
    import yaml

    files = {f.name: f for f in run.files()}
    selected = LAUNCH_CONFIG
    if checkpoint is not None and any(name.endswith("_" + LAUNCH_CONFIG) for name in files):
        from dex_rl.utils.checkpoint import checkpoint_attachment_path, select_checkpoint_file

        selector = checkpoint.rpartition("#")[2] if "#" in checkpoint else "latest"
        chosen = select_checkpoint_file([name for name in files if name.endswith(".pth")], selector)
        if chosen is None:
            raise RuntimeError("run has no checkpoint file for the requested provenance")
        selected = checkpoint_attachment_path(chosen, "_" + LAUNCH_CONFIG)
        if selected not in files:
            raise RuntimeError(
                "selected checkpoint predates per-checkpoint provenance; pin its task revision explicitly"
            )
    if selected not in files:
        return None
    response = requests.get(files[selected].direct_url, timeout=120)
    response.raise_for_status()
    return (yaml.safe_load(response.text) or {}).get("resolved_dependencies")


def recorded_dependencies(checkpoint: str) -> list[dict[str, Any]] | None:
    """``resolved_dependencies`` of the run that produced ``checkpoint``; None when not recorded.

    ``wandb:entity/project/run`` reads the run's record. ``wandb-artifact://…`` (a banked
    library entry) follows the artifact's ``source_run`` metadata, written by ``dex_scale
    policy add``, back to the training run. A local path reads the record beside it.
    """
    import yaml

    match = re.match(r"wandb:([^/]+)/([^/]+)/([^#/]+)", checkpoint)
    if match:
        import wandb

        return _launch_record(wandb.Api(timeout=120).run("/".join(match.groups())), checkpoint)
    if checkpoint.startswith("wandb-artifact://"):
        match = re.fullmatch(r"wandb-artifact://([^/]+)/([^/]+)/([^:/]+):([^/]+)/(.+)", checkpoint)
        if match is None:
            raise ValueError("artifact checkpoint must include entity/project/name:version/file")
        import wandb

        api = wandb.Api(timeout=120)
        entity, project, name, version, checkpoint_file = match.groups()
        artifact = api.artifact(f"{entity}/{project}/{name}:{version}")
        entries = artifact.manifest.entries
        if any(path.endswith("_" + LAUNCH_CONFIG) or path == LAUNCH_CONFIG for path in entries):
            from tempfile import TemporaryDirectory

            from dex_rl.utils.checkpoint import checkpoint_attachment_path

            attachment = checkpoint_attachment_path(checkpoint_file, "_" + LAUNCH_CONFIG)
            if attachment in entries:
                selected = attachment
            elif any(path.endswith("_" + LAUNCH_CONFIG) for path in entries):
                raise RuntimeError(
                    "selected checkpoint predates per-checkpoint provenance; pin its task revision explicitly"
                )
            else:
                selected = LAUNCH_CONFIG
            with TemporaryDirectory(prefix="dex-scale-provenance-") as directory:
                local = artifact.get_entry(selected).download(root=directory)
                return (yaml.safe_load(Path(local).read_text()) or {}).get("resolved_dependencies")
        source = (artifact.metadata or {}).get("source_run")
        if not source:
            raise RuntimeError(
                f"artifact {name}:{version} carries no source_run metadata, so its training run is unknown; "
                "pin by hand with pin:REPO=REF"
            )
        return _launch_record(api.run(source))
    record = local_launch_record(checkpoint)
    return None if record is None else record.get("resolved_dependencies")


def local_launch_record(checkpoint: str) -> dict[str, Any] | None:
    """The launch record beside a local ``checkpoint``: its own attachment, else its run's; None without one."""
    import yaml
    from dex_rl.utils.checkpoint import checkpoint_attachment_path

    candidates = []
    if Path(checkpoint).suffix == ".pth":
        candidates.append(Path(checkpoint_attachment_path(checkpoint, "_" + LAUNCH_CONFIG)))
    candidates.extend(
        [
            Path(checkpoint).resolve().parent.parent / LAUNCH_CONFIG,
            Path(checkpoint).resolve().parent / LAUNCH_CONFIG,
        ]
    )
    found = [c for c in candidates if c.is_file()]
    return (yaml.safe_load(found[0].read_text()) or {}) if found else None


def replay_pins(
    deps: list[dict[str, Any]] | None, recorder_builds: dict[str, str | None]
) -> tuple[dict[str, str], list[str]]:
    """``({repo: commit}, warnings)`` for a replay, or a loud refusal.

    Task-code repos are pinned. Infrastructure the worker keeps loaded (dex_scale, dex-rl) cannot be
    swapped inside a worker, so a differing commit there is a warning, not a refusal: a workstation
    recorder rarely runs the pods' exact dex_scale/dex-rl, and a checkpoint the current dex-rl cannot
    load fails loudly at policy load. ``recorder_builds`` is the worker's cached ``loaded_builds()``.
    """
    if deps is None:
        raise RuntimeError(
            "the run has no launch record in W&B (its learner did not upload dex_scale_launch_config.yaml; "
            "runs warm-started from a wandb-artifact checkpoint lost it before the fix, see the run's output.log). "
            "Pin the task code by hand: add pin:dex=<commit or origin/branch> to Env overrides"
        )
    if not deps:
        raise RuntimeError(
            "the run's launch record lists no dependencies (launched before 2026-10-08, when the task "
            "checkouts started being recorded); pin by hand with pin:REPO=<commit or origin/branch>"
        )
    pins: dict[str, str] = {}
    warnings: list[str] = []
    for dep in deps:
        name = Path(dep["path"]).name
        commit = dep.get("resolved_commit") or dep.get("commit")
        if not commit:
            raise RuntimeError(f"dependency {name} has no recorded commit")
        if dep.get("dirty"):
            raise RuntimeError(f"the run was launched from a dirty {name} tree; its code is not reproducible")
        if name in REPLAYABLE:
            pins[name] = commit
        elif name in {"dextrah", "dextrah-unified"}:
            raise RuntimeError(
                f"the run recorded {name}, which was renamed to dex; "
                "replay it on a recorder started from the run's recorded workspace"
            )
        elif name == SEPARATE_ENGINE_REPO:
            raise RuntimeError(PRE_FOLD_ADVICE)
        elif name in INFRASTRUCTURE:
            build = (recorder_builds.get(INFRASTRUCTURE[name]) or "").partition("-")[0]
            if build != commit:
                warnings.append(
                    f"{name}: run used {commit[:12]}, recorder runs {build[:12] or 'unknown'} "
                    "(not pinnable inside a worker)"
                )
        else:
            raise RuntimeError(f"cannot replay dependency {name}; only {sorted(REPLAYABLE)} are pinnable")
    return pins, warnings


def parse_pin(token: str) -> tuple[str, str]:
    """``REPO=REF``: a commit, or any git ref the worker's checkout can fetch (``origin/branch``, tag)."""
    repo, sep, ref = token.partition("=")
    if not sep or repo not in REPLAYABLE or not re.fullmatch(r"[\w][\w./-]*", ref):
        raise ValueError(f"--pin expects REPO=REF with REPO in {sorted(REPLAYABLE)}, got {token!r}")
    return repo, ref


def _resolve_ref(repo_root: Path, ref: str) -> str:
    """Full commit for ``ref``; fetches it from origin when the checkout does not have it."""
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    probe = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        return probe.stdout.strip()
    remote_ref = ref.removeprefix("origin/")
    _git(repo_root, "fetch", "--quiet", "origin", remote_ref)
    return _git(repo_root, "rev-parse", "--verify", "FETCH_HEAD^{commit}")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def checkout_root(package: str) -> Path:
    """The root of the git checkout ``package`` currently resolves to."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.origin:
        raise RuntimeError(f"package {package!r} is not importable on this worker; nothing to pin against")
    package_dir = Path(spec.origin).resolve().parent
    for parent in package_dir.parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError(f"{package_dir} is not inside a git checkout")


def _worktree(repo_root: Path, repo: str, ref: str) -> Path:
    commit = _resolve_ref(repo_root, ref)
    dest = WORKTREE_ROOT / repo / commit[:12]
    if (dest / ".git").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    _git(repo_root, "worktree", "add", "--detach", str(dest), commit)
    return dest


def _import_root(worktree: Path, package: str) -> Path:
    """The directory that makes ``package`` importable from ``worktree`` at its pinned commit.

    That is the checkout root or its ``src/``, whichever the pinned tree uses: a pin can name a
    commit from before its package moved under ``src/``, so the pinned tree decides, not the
    shared checkout; without this a missing root would let the import fall through to the
    shared code."""
    root_init = worktree / package / "__init__.py"
    src_init = worktree / "src" / package / "__init__.py"
    roots = [init.parents[1] for init in (root_init, src_init) if init.is_file()]
    if not roots:
        raise RuntimeError(f"the pinned tree has neither {root_init} nor {src_init}")
    if len(roots) > 1:
        raise RuntimeError(f"the pinned tree has both {root_init} and {src_init}; it does not say which one to import")
    return roots[0]


def _purge(roots: list[Path], packages: list[str]) -> None:
    """Drop every loaded module of the pinned packages, by name and by location.

    Namespace subpackages (no ``__init__.py``) carry no ``__file__``, so the name rule is what
    removes them; left behind, their path lookup asks for the purged parent and fails."""
    for name, module in list(sys.modules.items()):
        top = name.partition(".")[0]
        file = getattr(module, "__file__", None)
        if top in packages or (file and any(Path(file).resolve().is_relative_to(root) for root in roots)):
            del sys.modules[name]
    importlib.invalidate_caches()


def _require_fabrics_tree_api(commit: str) -> None:
    """Refuse a pinned fabrics-sim older than the commit-pinned asset API dex-scale calls."""
    from dex_scale.utils.asset_trees import FABRICS_TREE_API, FABRICS_TREE_MODULE

    incompatible = RuntimeError(
        f"fabrics-sim at {commit} predates the commit-pinned asset API. "
        "Start the recorder from the run's recorded dex-scale workspace to replay this revision."
    )
    try:
        trees = importlib.import_module(FABRICS_TREE_MODULE)
    except ModuleNotFoundError as error:
        if error.name is None or not f"{FABRICS_TREE_MODULE}.".startswith(f"{error.name}."):
            raise  # a dependency the module imports, not the API's absence
        raise incompatible from error
    if not all(callable(getattr(trees, name, None)) for name in FABRICS_TREE_API):
        raise incompatible


@contextmanager
def pinned_imports(pins: dict[str, str], *, release_consumers: Callable[[], None]) -> Iterator[dict[str, Path]]:
    """Import pinned repos until the block and its consumers have finished.

    ``release_consumers`` retires the simulation before restoring imports. If it
    fails, retain the pinned modules needed by the live consumer
    and exit the process: another script must not run with those pinned imports.
    Hosts must let SystemExit terminate the worker; standalone callers terminate
    too. A failed retirement takes precedence over an error from the block.
    No pins, or a pin that cannot be resolved, means no swap or consumer teardown.
    """
    swapped = False
    inserted: list[str] = []
    roots: list[Path] = []
    paths: dict[str, Path] = {}
    packages = [package for repo in pins for package in (REPLAYABLE[repo], *CARRIED.get(repo, ()))]
    if "fabrics-sim" in pins:
        # Dextrah readers import asset functions directly; they must see the replacement
        # module even when only fabrics-sim's revision is pinned.
        packages.extend(package for package in ("dextrah", "dex_tensors") if package not in packages)
    try:
        for repo, commit in pins.items():
            repo_root = checkout_root(REPLAYABLE[repo])
            dest = _worktree(repo_root, repo, commit)
            entry = _import_root(dest, REPLAYABLE[repo])
            missing = [package for package in CARRIED.get(repo, ()) if not (entry / package / "__init__.py").is_file()]
            if missing:
                raise RuntimeError(f"{repo} at {commit} does not ship {', '.join(missing)}: {PRE_FOLD_ADVICE}")
            sys.path.insert(0, str(entry))
            inserted.append(str(entry))
            roots.extend([repo_root, dest])
            paths[repo] = dest
            print(f"[Replay] {repo} pinned to {commit} → {dest.name} ({entry})", flush=True)
        swapped = bool(pins)
        _purge(roots, packages)
        if "fabrics-sim" in pins:
            _require_fabrics_tree_api(pins["fabrics-sim"])
        yield paths
    finally:
        if swapped:
            try:
                release_consumers()
            except BaseException as error:
                # ScriptExecutor deliberately lets SystemExit bypass cleanup retry.
                # Even an interrupted retirement leaves consumer safety unknown.
                traceback.print_exc()
                raise SystemExit("Stage cleanup failed; worker process must be replaced") from error
        for entry in inserted:
            while entry in sys.path:
                sys.path.remove(entry)
        if swapped:
            _purge(roots, packages)

"""Update existing task sources on the selected idle worker, without import-path mutation."""

from __future__ import annotations

import fcntl
import importlib.util
import os
import runpy
import subprocess
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from dex_scale.cluster.config import DepsConfig
from dex_scale.utils.task_reload import validate_reload_modules, validate_task_checkout

DEPS_MARKER = "# __COLLECTOR_DEPS__ "


def load_deps_config(path: str) -> DepsConfig:
    """Read a Python file exporting only a deps config, not an experiment config."""
    config = runpy.run_path(path)["config"]
    if not isinstance(config, DepsConfig):
        raise ValueError("rollout replace --config must export config = DepsConfig(...)")
    return config


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if result.returncode:
        raise RuntimeError(f"Dependency update failed in {path}: {result.stderr.strip()}")
    return result.stdout.strip()


@contextmanager
def update_collector_deps(config: DepsConfig | None, modules: list[str]) -> Iterator[dict[str, str]]:
    """Pin requested revisions and hold checkout locks until explicit reload finishes.

    All checkouts are validated and fetched before the first checkout. Failures
    propagate without reload or script execution; earlier checkouts are not rolled back.
    Other workers retain their loaded modules but share the changed files.
    """
    if config is None:
        yield {}
        return
    validate_reload_modules(modules)
    if not modules:
        raise ValueError("Dependency updates require explicit reload_modules")
    sources = []
    for name in modules:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None or spec.submodule_search_locations is not None:
            raise ValueError(f"{name!r} must be an existing task source module")
        sources.append(Path(spec.origin).resolve())
    paths = [Path(config.deps_root, dep.path).resolve() for dep in config.deps]
    if len(set(paths)) != len(paths):
        raise ValueError("Replacement deps resolve to the same checkout")
    for path in paths:
        if not any(source.is_relative_to(path) for source in sources):
            raise ValueError(f"{path} contains none of the requested reload modules")
        if Path(_git(path, "rev-parse", "--show-toplevel")).resolve() != path:
            raise ValueError(f"{path} must be a git checkout root")
    with ExitStack() as stack:
        for path in sorted(paths):
            git_dir = Path(_git(path, "rev-parse", "--absolute-git-dir"))
            lock = stack.enter_context((git_dir / "dex-scale-collector-update.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another collector is updating {path}; retry after it finishes") from error
            if _git(path, "status", "--porcelain", "--untracked-files=no"):
                raise ValueError(f"{path} has tracked edits; commit or stash them before replacement")
        revisions = {}
        for path, dep in zip(paths, config.deps, strict=True):
            ref = dep.commit or f"refs/heads/{dep.branch}"
            _git(path, "fetch", "--no-tags", "origin", ref)
            revisions[str(path)] = _git(path, "rev-parse", "--verify", "FETCH_HEAD^{commit}")
        for path in paths:
            # Without renames, a file moved out of a package lists its old path too.
            changed = _git(path, "diff", "--name-only", "--no-renames", "-z", "HEAD", revisions[str(path)])
            validate_task_checkout(path, [entry for entry in changed.split("\0") if entry])
        for path in paths:
            before = _git(path, "rev-parse", "HEAD")
            revision = revisions[str(path)]
            _git(path, "checkout", "--detach", revision)
            print(f"[ScriptExecutor] Task checkout {path}: {before} -> {revision}")
        yield revisions

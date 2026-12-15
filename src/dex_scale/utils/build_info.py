"""Which build each process runs, so a stale persistent worker is refused.

A dex_worker keeps the learner and rollout modules it first imported across
rollout scripts, while every learner is a fresh process on the checked-out
code. The rollout publishes the build it loaded with its env info; the
learner compares it with its own and refuses a mismatch instead of training
against a writer on older code. ``loaded_builds()`` takes the fingerprint once
per process. The worker primes it at boot and preserves this module across scripts.
"""
from __future__ import annotations

import functools
import hashlib
import pathlib
import subprocess
import sys

import dex_scale

REPOS = ("dex_scale", "dex_rl")


@functools.cache
def loaded_builds() -> dict[str, str | None]:
    """Fingerprint the implementations loaded by this process on first use."""
    return build_hashes()


def repo_sha(package_file: str, *, timeout: float = 60) -> str | None:
    """Fingerprint of the checkout containing ``package_file``: HEAD, plus a
    digest of ``git diff-index -p HEAD`` when tracked files are modified, so one HEAD
    with different edits is a different build (untracked files are not
    covered). None when the package is not run from a checkout (a wheel
    install has no revision) or git cannot read it (a worktree whose main
    repository is gone) — such a side is not checked rather than refused."""
    for parent in pathlib.Path(package_file).resolve().parents:
        if not (parent / ".git").exists():
            continue
        head = _git(parent, "rev-parse", "HEAD", timeout=timeout)
        diff = _git(parent, "diff-index", "-p", "--no-color", "--no-ext-diff", "HEAD", timeout=timeout)
        if head is None or diff is None:
            return None
        sha = head.decode().strip()
        return f"{sha}-{hashlib.sha1(diff).hexdigest()[:12]}" if diff else sha
    return None


def _git(repo: pathlib.Path, *args: str, timeout: float = 60) -> bytes | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def build_hashes() -> dict[str, str | None]:
    """Current checkout revision and runtime digest, per imported core package.

    ``loaded_builds`` caches this at worker boot. The revision remains provenance;
    the runtime digest decides compatibility. Packages outside a readable Git
    checkout retain the existing unknown-build behavior.
    """
    hashes: dict[str, str | None] = {"dex_scale": _package_build(dex_scale.__file__)}
    dex_rl = sys.modules.get("dex_rl")
    hashes["dex_rl"] = (
        _package_build(dex_rl.__file__, extra_roots=("configs", "src/neural_blocks"))
        if dex_rl is not None else None
    )
    return hashes


def _package_build(package_file: str, *, extra_roots: tuple[str, ...] = ()) -> str | None:
    revision = repo_sha(package_file)
    if revision is None:
        return None
    package = pathlib.Path(package_file).resolve().parent
    root = next(parent for parent in (package, *package.parents) if (parent / ".git").exists())
    paths: list[pathlib.Path] = []
    for source in (package, *(root / name for name in extra_roots)):
        if source.is_symlink():
            raise ValueError(f"Cannot fingerprint symlinked package directory: {source}")
        for path in source.rglob("*"):
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo", ".md"}:
                continue
            if path.is_symlink() and path.is_dir():
                raise ValueError(f"Cannot fingerprint symlinked package directory: {path}")
            if path.is_file():
                paths.append(path)
    # Dependency/build declarations also affect the installed runtime. Experiment
    # configs, docs and launch scripts outside the package are intentionally absent.
    paths.extend(root / name for name in ("pyproject.toml", "setup.cfg", "setup.py") if (root / name).is_file())
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        content = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(chunk)
        digest.update(content.digest())
    return f"{revision}-runtime-{digest.hexdigest()}"


def _short(fingerprint: str) -> str:
    """12-char HEAD, keeping the dirty-tree digest so two fingerprints on one
    HEAD still read as different."""
    revision, _, runtime = fingerprint.partition("-runtime-")
    head, sep, dirty = revision.partition("-")
    return head[:12] + sep + dirty + (f" (runtime {runtime[:12]})" if runtime else "")


def check_builds_match(rollout: dict[str, str | None], learner: dict[str, str | None]) -> None:
    """Raise when the rollout published a build the learner does not run.

    Compared only where both sides know their build; a side without one
    (wheel install, unreadable checkout, or a rollout from before this field
    existed) cannot be checked and is let through.
    """
    skew = {
        repo: (rollout[repo], learner[repo]) for repo in REPOS
        if rollout.get(repo) and learner.get(repo)
        and rollout[repo].rpartition("-runtime-")[2] != learner[repo].rpartition("-runtime-")[2]
    }
    if not skew:
        return
    lines = [f"  {repo}: rollout runs {_short(r)}, learner runs {_short(mine)}" for repo, (r, mine) in skew.items()]
    raise RuntimeError(
        "rollout and learner run different builds — the persistent worker still holds the code it "
        "first imported:\n" + "\n".join(lines) +
        "\nRestart the pool so the workers pick up the checkout (dex_scale pool restart), then relaunch.")


def describe_builds(rollout: dict[str, str | None], learner: dict[str, str | None]) -> str:
    """One log line saying what the learner runs and which repos the rollout
    was checked on — so a launch log shows the guard ran."""
    mine = ", ".join(f"{repo} {_short(learner[repo]) if learner.get(repo) else 'no revision'}" for repo in REPOS)
    checked = [repo for repo in REPOS if rollout.get(repo) and learner.get(repo)]
    if not checked:
        return (f"builds: learner {mine}; rollout build not checked — no revision on one side "
                "(wheel install, unreadable checkout, or a worker predating the guard)")
    return f"builds: learner {mine}; rollout build matches on {', '.join(checked)}"

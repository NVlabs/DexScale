"""Carry the launcher's resolved node configuration to the learner's run record."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import yaml
from pydantic import JsonValue, TypeAdapter

from dex_scale.cluster.config import ExperimentConfig, NodeConfig

_ENV_KEY = "DEX_SCALE_LAUNCH_METADATA"


def launch_metadata_env(config: ExperimentConfig, servers: list[str]) -> dict[str, str]:
    """Snapshot every selected node after CLI overrides, without credentials."""
    from dex_scale.lifecycle.modification import experiment_snapshot
    metadata = {
        "experiment": experiment_snapshot(config),
        "servers": servers,
        "dependencies": [
            {"path": config.resolve_dep_path(dep), "branch": dep.branch, "commit": dep.commit}
            for dep in config.deps
        ],
        # The task code this host imported to build the config: recipe values and asset roots come from it.
        "launch_host_dependencies": [{"path": path, **_launch_host_revision(path)} for path in discovered_task_checkouts()],
        "per_node": {
            str(rank): TypeAdapter(NodeConfig).dump_python(config.get_per_node(rank), mode="json")
            for rank in range(len(servers))
        },
    }
    return {_ENV_KEY: json.dumps(metadata)}


def _launch_host_revision(path: str) -> dict[str, JsonValue]:
    """A launch-host checkout's revision; a git failure records it unknown instead of failing the launch."""
    try:
        return dependency_revision(path)
    except (subprocess.SubprocessError, OSError) as error:
        print(f"[launch-provenance] WARNING: cannot read the commit of {path} on the launch host: {error}")
        return {"resolved_commit": None, "dirty": None}


def discovered_task_checkouts() -> list[str]:
    """Git checkouts of the replayable task packages importable from this process, in path order."""
    from dex_scale.utils.revision_pins import REPLAYABLE, checkout_root

    roots: list[str] = []
    for package in REPLAYABLE.values():
        try:
            root = str(checkout_root(package))
        except RuntimeError:  # not importable here, or not run from a checkout: nothing to record
            continue
        if root not in roots:
            roots.append(root)
    return roots


def _git(path: str, *args: str) -> str:
    return subprocess.check_output(["git", "-C", path, *args], text=True, stderr=subprocess.PIPE, timeout=15).strip()


def dependency_revision(path: str) -> dict[str, JsonValue]:
    """The commit a dependency checkout runs and whether its tracked files differ from it.

    A dependency without .git (a deploy image ships its repos so) cannot say: both are recorded as
    unknown (None) with a warning, and replay refuses it for having no recorded commit
    (utils/revision_pins.py).
    """
    if not (Path(path) / ".git").exists():
        print(f"[launch-provenance] WARNING: {path} is not a git checkout; its commit is not recorded")
        return {"resolved_commit": None, "dirty": None}
    return {
        "resolved_commit": _git(path, "rev-parse", "HEAD"),
        "dirty": bool(_git(path, "status", "--porcelain", "--untracked-files=no")),
    }


def write_launch_config(logdir: str | Path, run_name: str, args: dict[str, JsonValue]) -> Path:
    """Keep flat orchestrator args and append cohort metadata when launched via CLI."""
    config = dict(args)
    if _ENV_KEY in os.environ:
        config.update(json.loads(os.environ[_ENV_KEY]))

    config["resolved_dependencies"] = []
    for dep in config.get("dependencies", []):
        config["resolved_dependencies"].append({**dep, **dependency_revision(dep["path"])})
    # Task-code repos the learner imports are recorded even when the experiment declares no
    # deps (fleet pods sync their checkouts with git, not through ``deps``); a replay of this
    # run on its recorded revision pins exactly these.
    covered = {str(Path(d["path"]).resolve()) for d in config["resolved_dependencies"]}
    for path in discovered_task_checkouts():
        if path in covered:
            continue
        config["resolved_dependencies"].append({
            "path": path, "branch": _git(path, "rev-parse", "--abbrev-ref", "HEAD"), "commit": None,
            "resolved_commit": _git(path, "rev-parse", "HEAD"),
            "dirty": bool(_git(path, "status", "--porcelain", "--untracked-files=no")), "discovered": True,
        })
    # Recipe values and asset roots came from the launch host's task code; say so when it differs from this host's.
    here = {Path(dep["path"]).name: dep.get("resolved_commit") for dep in config["resolved_dependencies"]}
    for dep in config.get("launch_host_dependencies", []):
        name, commit = Path(dep["path"]).name, dep.get("resolved_commit")
        if commit and here.get(name) and here[name] != commit:
            print(f"[launch-provenance] WARNING: the launch host built this config with {name} {commit[:12]}, "
                  f"but this host runs {here[name][:12]}: recipe values and asset roots follow the launch host")
    path = Path(logdir) / run_name / "dex_scale_launch_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=True))
    return path



def record_playback_presets(logdir: str | Path, run_name: str, presets: dict[str, str | None]) -> None:
    """Add the collectors' shared physics and renderer to this node's launch record.

    ``presets`` maps a selector to the name every collector of this node runs, or to None
    when they differ. Another node resolves its own worker slots, so a multi-node cohort
    keeps a selection only when every collecting node authored the same one without a
    per-slot map. Embedded orchestrators have no launch record and record nothing.
    """
    path = Path(logdir) / run_name / "dex_scale_launch_config.yaml"
    if not path.exists():
        return
    record = yaml.safe_load(path.read_text()) or {}
    nodes = [node for node in (record.get("per_node") or {}).values() if node.get("rollout_gpus")]
    presets = dict(presets)
    for selector, field in (("physics", "physics"), ("renderer", "camera_renderer")):
        authored = {json.dumps([node.get(field), node.get("tasks")], sort_keys=True) for node in nodes}
        if len(nodes) > 1 and (len(authored) > 1 or any(isinstance(node.get(field), dict) for node in nodes)):
            presets[selector] = None
        if selector in presets and presets[selector] is None:
            print(f"[launch-provenance] WARNING: collectors use mixed {selector} selections; "
                  f"select {selector} explicitly for playback. See {path}")
    record["playback"] = presets
    path.write_text(yaml.safe_dump(record, sort_keys=True))


def record_asset_trees(logdir: str | Path, run_name: str, trees: dict[str, str]) -> bool:
    """Replace the launch record's ``asset_trees`` with the run's grown tree set.

    The learner reads this field at checkpoint save and evaluation reads it for the run, so a
    tree a ``rollout add`` brought is recorded with the checkpoints that trained on it. The
    record is replaced atomically: a learner saving concurrently reads the old or new one.
    Embedded orchestrators have no launch record; False reports that nothing was recorded.
    """
    path = Path(logdir) / run_name / "dex_scale_launch_config.yaml"
    if not path.exists():
        print(f"[launch-provenance] WARNING: no launch record at {path}; checkpoints record only "
              f"the learner's asset trees, not the added {sorted(trees)}")
        return False
    record = yaml.safe_load(path.read_text()) or {}
    record["asset_trees"] = json.dumps(trees)
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staging.write_text(yaml.safe_dump(record, sort_keys=True))
    os.replace(staging, path)
    return True


def playback_task_overrides(run_dir: Path, task_overrides: list[str]) -> list[str]:
    """Apply the orchestrator's recorded collector selections to the saved playback config.

    A mixed selection removes the learner's own token rather than naming one collector's.
    """
    from dex_rl.utils.dex_rl_cfg import merge_task_overrides

    path = run_dir / "dex_scale_launch_config.yaml"
    result = list(task_overrides)
    if not path.exists():  # Embedded learners need not have a CLI launch record.
        return result
    for selector, name in ((yaml.safe_load(path.read_text()) or {}).get("playback") or {}).items():
        if name is None:
            result = [token for token in result if not token.startswith(f"{selector}=")]
        else:
            result = merge_task_overrides(result, [f"{selector}={name}"])
    return result

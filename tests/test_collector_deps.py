"""Real checkout updates preserve loaded code until the selected worker reloads it."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from dex_scale.cluster.config import Dep, DepsConfig
from dex_scale.utils.collector_deps import load_deps_config, update_collector_deps
from dex_scale.utils.task_reload import reload_task_modules


def git(path: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True).stdout.strip()


def _origin_and_clone(tmp_path: Path, files: dict[str, str]) -> tuple[Path, Path, str]:
    """An origin repo whose first commit holds ``files``, its clone at ``task``, and that commit."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-b", "main")
    git(origin, "config", "user.name", "Test")
    git(origin, "config", "user.email", "test@example.com")
    for name, text in files.items():
        (origin / name).parent.mkdir(parents=True, exist_ok=True)
        (origin / name).write_text(text)
    git(origin, "add", ".")
    git(origin, "commit", "-m", "initial")
    local = tmp_path / "task"
    git(tmp_path, "clone", str(origin), str(local))
    return origin, local, git(origin, "rev-parse", "HEAD")


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    origin, local, old = _origin_and_clone(tmp_path, {"reward_for_deps.py": "def reward():\n    return 5\n"})
    source = origin / "reward_for_deps.py"
    source.write_text("def reward():\n    return 7.5\n")
    git(origin, "add", ".")
    git(origin, "commit", "-m", "reward edit")
    new = git(origin, "rev-parse", "HEAD")
    monkeypatch.syspath_prepend(str(local))
    module = importlib.import_module("reward_for_deps")
    config = DepsConfig(deps_root=str(tmp_path), deps=[Dep(path="task")])
    yield config, local, module, old, new
    sys.modules.pop("reward_for_deps", None)


def test_update_pins_branch_then_reloads_only_selected_process(checkout) -> None:
    config, local, module, old, new = checkout
    assert git(local, "rev-parse", "HEAD") == old
    with update_collector_deps(config, [module.__name__]) as revisions:
        assert revisions == {str(local): new}
        assert module.reward() == 5  # Updating files never flushes loaded modules.
        hashes = reload_task_modules([module.__name__])
        assert module.reward() == 7.5 and len(hashes[module.__name__]) == 64
        assert git(local, "rev-parse", "HEAD") == new
    assert git(local, "status", "--porcelain", "--untracked-files=no") == ""


def test_immutable_commit_is_authoritative(checkout) -> None:
    config, local, module, old, _ = checkout
    config.deps[0].commit = old
    config.deps[0].branch = "missing"
    with update_collector_deps(config, [module.__name__]) as revisions:
        assert revisions[str(local)] == old


def test_failed_fetch_does_not_checkout_or_reload(checkout) -> None:
    config, local, module, old, _ = checkout
    config.deps[0].branch = "missing"
    with pytest.raises(RuntimeError, match="Dependency update failed"):
        with update_collector_deps(config, [module.__name__]):
            pytest.fail("must not reload after failed fetch")
    assert git(local, "rev-parse", "HEAD") == old and module.reward() == 5


def test_dirty_checkout_refused(checkout) -> None:
    config, local, module, old, _ = checkout
    (local / "reward_for_deps.py").write_text("# local edits\n")
    with pytest.raises(ValueError, match="tracked edits"):
        with update_collector_deps(config, [module.__name__]):
            pytest.fail("must not overwrite edits")
    assert git(local, "rev-parse", "HEAD") == old


def test_checkout_lock_held_through_reload(checkout) -> None:
    config, _, module, _, _ = checkout
    with update_collector_deps(config, [module.__name__]):
        with pytest.raises(RuntimeError, match="Another collector"):
            with update_collector_deps(config, [module.__name__]):
                pytest.fail("concurrent update accepted")


def _load_infrastructure_from(local: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """dex_tensors as if the worker imported it from ``local`` (a dex checkout carries it)."""
    module = type(sys)("dex_tensors")
    module.__file__ = str(local / "src" / "dex_tensors" / "__init__.py")
    module.__path__ = [str(local / "src" / "dex_tensors")]
    monkeypatch.setitem(sys.modules, "dex_tensors", module)


def test_update_leaving_loaded_infrastructure_alone_is_accepted(checkout, monkeypatch: pytest.MonkeyPatch) -> None:
    config, local, module, _, new = checkout
    (local / "src" / "dex_tensors").mkdir(parents=True)
    _load_infrastructure_from(local, monkeypatch)
    with update_collector_deps(config, [module.__name__]) as revisions:
        assert revisions == {str(local): new}


def test_update_changing_loaded_infrastructure_is_refused(checkout, monkeypatch: pytest.MonkeyPatch) -> None:
    config, local, module, old, _ = checkout
    origin = local.parent / "origin"
    (origin / "src" / "dex_tensors").mkdir(parents=True)
    (origin / "src" / "dex_tensors" / "__init__.py").write_text("ENGINE = 2\n")
    git(origin, "add", ".")
    git(origin, "commit", "-m", "engine edit")
    (local / "src" / "dex_tensors").mkdir(parents=True)
    _load_infrastructure_from(local, monkeypatch)
    with pytest.raises(ValueError, match="changes retained infrastructure 'dex_tensors'"):
        with update_collector_deps(config, [module.__name__]):
            pytest.fail("infrastructure update accepted")
    assert git(local, "rev-parse", "HEAD") == old


@pytest.mark.parametrize("extra", [{"task_args": {}}, {"env": {}}, {"per_node": {}}])
def test_deps_only_config_rejects_training_settings(extra) -> None:
    with pytest.raises(ValueError):
        DepsConfig(deps=[Dep(path="task")], **extra)


def test_nested_unknown_settings_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown dependency fields"):
        DepsConfig.model_validate({"deps": [{"path": "task", "task_args": {}}]})


def test_python_config_loader_is_strict(tmp_path: Path) -> None:
    source = tmp_path / "deps.py"
    source.write_text(
        'from dex_scale.cluster.config import Dep, DepsConfig\nconfig = DepsConfig(deps=[Dep(path="task")])\n'
    )
    assert load_deps_config(str(source)).deps[0].path == "task"
    source.write_text('config = {"deps": []}\n')
    with pytest.raises(ValueError, match="DepsConfig"):
        load_deps_config(str(source))


def test_other_process_keeps_loaded_reward(checkout) -> None:
    config, local, module, _, _ = checkout
    script = (
        "import reward_for_deps as reward\n"
        "print(reward.reward(), flush=True)\n"
        "input()\n"
        "print(reward.reward(), flush=True)\n"
    )
    with subprocess.Popen(
        [sys.executable, "-u", "-c", script],
        cwd=local,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as other:
        assert other.stdout.readline().strip() == "5"
        with update_collector_deps(config, [module.__name__]):
            reload_task_modules([module.__name__])
            assert module.reward() == 7.5
        stdout, stderr = other.communicate("continue\n", timeout=10)
        assert other.returncode == 0, stderr
        assert stdout.strip() == "5"


@pytest.mark.parametrize("change", ["edit", "delete", "move"])
def test_a_real_update_touching_a_tracked_loaded_package_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    # The package is tracked from the start; --no-renames makes a move list its old path too.
    origin, local, old = _origin_and_clone(
        tmp_path,
        {
            "reward_for_moves.py": "def reward():\n    return 5\n",
            "src/dex_tensors/__init__.py": "",
            "src/dex_tensors/ops.py": "ENGINE = 1\n",
        },
    )
    if change == "edit":
        (origin / "src" / "dex_tensors" / "ops.py").write_text("ENGINE = 2\n")
    elif change == "delete":
        git(origin, "rm", "-q", "src/dex_tensors/ops.py")
    else:
        git(origin, "mv", "src/dex_tensors/ops.py", "ops.py")
    git(origin, "add", "-A")
    git(origin, "commit", "-m", change)
    monkeypatch.syspath_prepend(str(local))
    module = importlib.import_module("reward_for_moves")
    _load_infrastructure_from(local, monkeypatch)
    config = DepsConfig(deps_root=str(tmp_path), deps=[Dep(path="task")])
    try:
        with pytest.raises(ValueError, match="changes retained infrastructure 'dex_tensors'"):
            with update_collector_deps(config, [module.__name__]):
                pytest.fail("infrastructure update accepted")
        assert git(local, "rev-parse", "HEAD") == old
    finally:
        sys.modules.pop("reward_for_moves", None)

"""Branch rollout uses a fetched commit and never overwrites local work."""

import subprocess
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands.server import run_restart
from dex_scale.server.restart import ServerRestart


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-b", "develop")
    git(origin, "config", "user.name", "Test")
    git(origin, "config", "user.email", "test@example.com")
    (origin / "module.py").write_text("old = True\n")
    git(origin, "add", ".")
    git(origin, "commit", "-m", "initial")
    clone = tmp_path / "clone"
    git(tmp_path, "clone", str(origin), str(clone))
    git(origin, "switch", "-c", "feature/updated")
    (origin / "module.py").write_text("updated = True\n")
    git(origin, "commit", "-am", "updated")
    target = git(origin, "rev-parse", "HEAD")
    monkeypatch.setattr("dex_scale.__file__", str(clone / "module.py"))
    server = Mock(assert_restart_idle=Mock())
    server.shutdown_requested.is_set.return_value = False
    controller = ServerRestart(server, ["python", "serve"])
    controller.ready = True
    return controller, clone, origin, target


def test_fetch_pins_commit_and_checkout_follows_worker_exit(checkout, monkeypatch):
    controller, clone, origin, target = checkout
    old = git(clone, "rev-parse", "HEAD")
    operation = str(uuid4())
    assert controller.request(operation, None, "feature/updated") == target
    assert git(clone, "rev-parse", "HEAD") == old
    # Advancing origin after acceptance must not change this operation's target.
    (origin / "module.py").write_text("newer = True\n")
    git(origin, "commit", "-am", "advance")
    assert controller.request(operation, None, "feature/updated") == target
    controller.server.stop_worker_pool.side_effect = lambda **_: (
        None if git(clone, "rev-parse", "HEAD") == old else pytest.fail("checkout preceded drain")
    )
    execute = Mock()
    monkeypatch.setattr("os.execve", execute)
    controller.replace()
    assert git(clone, "rev-parse", "HEAD") == target
    assert git(clone, "rev-parse", "develop") == old
    assert execute.call_args.args[2]["DEX_SCALE_RESTART_REVISION"] == target
    assert execute.call_args.args[2]["DEX_SCALE_RESTART_BRANCH"] == "feature/updated"


@pytest.mark.parametrize("problem", ["dirty", "untracked", "missing", "invalid", "pin"])
def test_prepare_failure_keeps_owner_and_checkout(checkout, problem):
    controller, clone, _, _ = checkout
    old = git(clone, "rev-parse", "HEAD")
    branch = "feature/updated"
    revision = None
    if problem == "dirty":
        (clone / "module.py").write_text("local edit\n")
    elif problem == "untracked":
        (clone / "notes.txt").write_text("keep me\n")
    elif problem == "missing":
        branch = "missing"
    elif problem == "invalid":
        branch = "../bad"
    elif problem == "pin":
        revision = old
    with pytest.raises(ValueError):
        controller.request(str(uuid4()), revision, branch)
    assert controller.pending is None
    assert git(clone, "rev-parse", "HEAD") == old
    controller.server.stop_worker_pool.assert_not_called()


def test_checkout_change_after_acceptance_aborts_replacement(checkout, monkeypatch):
    controller, clone, _, _ = checkout
    controller.request(str(uuid4()), None, "feature/updated")
    (clone / "module.py").write_text("local edit after acceptance\n")
    execute = Mock()
    monkeypatch.setattr("os.execve", execute)
    with pytest.raises(RuntimeError, match="changed after"):
        controller.replace()
    execute.assert_not_called()
    assert (clone / "module.py").read_text() == "local edit after acceptance\n"


@pytest.mark.parametrize("lost_reply", [False, True])
def test_cli_verifies_resolved_branch_commit(lost_reply, monkeypatch):
    client = Mock(server="localhost:8000")
    operation = str(uuid4())
    monkeypatch.setattr("dex_scale.cluster.commands.server.uuid4", lambda: operation)
    client.server_lifecycle.side_effect = [
        {"instance": "old", "restart_supported": True, "disk_revision": "old"},
        {
            "instance": "new",
            "operation_id": operation,
            "revision": "target",
            "target_revision": "target",
            "ready": True,
        },
    ]
    client.server_restart.return_value = {"target_revision": "target"}
    if lost_reply:
        client.server_restart.side_effect = DexScaleClientError("lost reply", client.server)
    assert run_restart(client, 2, None, "feature/updated") == 0
    client.server_restart.assert_called_once_with(operation, None, branch="feature/updated")

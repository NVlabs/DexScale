# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale policy clear`` deletes library entries, whole or per task."""

import pytest

from dex_scale.cluster.commands import policy


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "policy_library"
    for task, name in [("TaskA", "a1"), ("TaskA", "a2"), ("TaskB", "b1")]:
        (root / task).mkdir(parents=True, exist_ok=True)
        (root / task / f"{name}.yaml").write_text(f"name: {name}\ntask: {task}\n")
    monkeypatch.setattr(policy, "library_root", lambda: root)
    return root


def test_clear_one_task(library):
    assert policy.run_policy_clear(task="TaskA", force=True) == 0
    assert not (library / "TaskA").exists()
    assert (library / "TaskB" / "b1.yaml").exists()


def test_clear_everything(library):
    assert policy.run_policy_clear(force=True) == 0
    assert list(library.rglob("*.yaml")) == []


def test_clear_empty_is_a_noop(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(policy, "library_root", lambda: tmp_path / "missing")
    assert policy.run_policy_clear(force=True) == 0
    assert "nothing to clear" in capsys.readouterr().out


def test_clear_refuses_without_confirmation_when_not_interactive(library, monkeypatch):
    monkeypatch.setattr(policy.sys.stdin, "isatty", lambda: False)
    assert policy.run_policy_clear() == 1
    assert (library / "TaskA" / "a1.yaml").exists()

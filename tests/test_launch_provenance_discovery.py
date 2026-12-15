# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""The launch record names the task-code checkouts the process imports, declared deps or not."""

import subprocess
import sys

import yaml

from dex_scale.cluster import launch_provenance as lp
from dex_scale.utils import revision_pins as rp


def _repo(tmp_path, name, package):
    repo = tmp_path / name
    (repo / package).mkdir(parents=True)
    (repo / package / "__init__.py").write_text("X = 1\n")
    for args in (
        ("init", "-q"),
        ("config", "user.email", "t@t"),
        ("config", "user.name", "t"),
        ("add", "-A"),
        ("commit", "-q", "-m", "one"),
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return repo


def test_write_launch_config_discovers_imported_task_checkouts(tmp_path, monkeypatch):
    repo = _repo(tmp_path, "fake-repo", "fakepkg_prov")
    monkeypatch.syspath_prepend(str(repo))
    monkeypatch.setattr(rp, "REPLAYABLE", {"fake-repo": "fakepkg_prov"})
    monkeypatch.delenv("DEX_SCALE_LAUNCH_METADATA", raising=False)
    sys.modules.pop("fakepkg_prov", None)
    path = lp.write_launch_config(tmp_path / "logs", "run", {"task": "T"})
    deps = yaml.safe_load(path.read_text())["resolved_dependencies"]
    assert len(deps) == 1 and deps[0]["discovered"] is True and deps[0]["path"] == str(repo.resolve())
    assert deps[0]["dirty"] is False and len(deps[0]["resolved_commit"]) == 40
    # A declared dep on the same checkout is not recorded twice.
    (repo / "fakepkg_prov" / "__init__.py").write_text("X = 2\n")
    monkeypatch.setenv(
        "DEX_SCALE_LAUNCH_METADATA",
        f'{{"dependencies": [{{"path": "{repo.resolve()}", "branch": "main", "commit": null}}]}}',
    )
    deps = yaml.safe_load(lp.write_launch_config(tmp_path / "logs", "run2", {}).read_text())["resolved_dependencies"]
    assert len(deps) == 1 and "discovered" not in deps[0] and deps[0]["dirty"] is True

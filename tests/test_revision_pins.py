# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Replay on the recorded revision: pin selection rules and per-commit worktree imports."""

import importlib
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests
import yaml

from dex_scale.runners import eval_policy
from dex_scale.server import recorder_control as rc
from dex_scale.utils import revision_pins as rp

DEPS = [
    {"path": "/dex_ws/dex", "resolved_commit": "a" * 40, "dirty": False},
    {"path": "/dex_ws/fabrics-sim", "resolved_commit": "b" * 40, "dirty": False},
    {"path": "/dex_ws/dex-rl", "resolved_commit": "c" * 40, "dirty": False},
]
BUILDS = {"dex_scale": "d" * 40, "dex_rl": "c" * 40}


def test_replay_pins_task_repos_and_warns_on_infrastructure():
    pins = {"dex": "a" * 40, "fabrics-sim": "b" * 40}
    assert rp.replay_pins(DEPS, BUILDS) == (pins, [])
    assert rp.replay_pins(DEPS, {**BUILDS, "dex_rl": "c" * 40 + "-deadbeef"}) == (pins, [])
    _, warnings = rp.replay_pins(DEPS, {**BUILDS, "dex_rl": "e" * 40})
    assert warnings == ["dex-rl: run used cccccccccccc, recorder runs eeeeeeeeeeee (not pinnable inside a worker)"]
    _, warnings = rp.replay_pins(DEPS, {"dex_scale": "d" * 40})
    assert "recorder runs unknown" in warnings[0]


@pytest.mark.parametrize(
    "deps, builds, match",
    [
        (None, BUILDS, "no launch record in W&B"),
        ([], BUILDS, "lists no dependencies"),
        ([{**DEPS[0], "dirty": True}], BUILDS, "dirty dex tree"),
        ([{"path": "/dex_ws/isaaclab", "resolved_commit": "f" * 40}], BUILDS, "only .* are pinnable"),
    ],
)
def test_replay_pins_refusals(deps, builds, match):
    with pytest.raises(RuntimeError, match=match):
        rp.replay_pins(deps, builds)


@pytest.mark.parametrize("name", ["dextrah", "dextrah-unified"])
def test_replay_pins_refuses_the_renamed_task_repository(name):
    deps = [{**DEPS[0], "path": f"/dex_ws/{name}"}]
    with pytest.raises(RuntimeError, match=f"{name}.*renamed to dex.*recorded workspace"):
        rp.replay_pins(deps, BUILDS)


def test_recorded_dependencies_reads_the_local_run_record(tmp_path):
    run = tmp_path / "run"
    (run / "nn").mkdir(parents=True)
    (run / rp.LAUNCH_CONFIG).write_text(yaml.safe_dump({"resolved_dependencies": DEPS}))
    assert rp.recorded_dependencies(str(run / "nn" / "last_x.pth")) == DEPS
    assert rp.recorded_dependencies(str(tmp_path / "elsewhere.pth")) is None


def test_play_request_carries_pins_and_parse_pin_validates():
    play = rc.PlayRequest(checkpoint="c", task="T", replay_revision=True, pins={"fabrics-sim": "b" * 40})
    args = play.script_args("cuda:0")
    assert args[args.index("--pin") + 1] == "fabrics-sim=" + "b" * 40
    assert rp.parse_pin("dex=" + "a" * 12) == ("dex", "a" * 12)
    assert rp.parse_pin("dex=origin/my/new-feature") == (
        "dex",
        "origin/my/new-feature",
    )
    for bad in ("dex-rl=" + "a" * 12, "dex", "dex=", "dex=;rm"):
        with pytest.raises(ValueError):
            rp.parse_pin(bad)
    parsed, _ = eval_policy._parse_args(["--checkpoint", "c", "--task", "T", "--pin", "dex=" + "a" * 12])
    assert parsed.pin == ["dex=" + "a" * 12]


def test_direct_play_pins_from_the_run_record_and_forces_a_fresh_stage():
    recorder = {"pid": 7, "device": "cuda:0", "viewer_url": None, "is_busy": False}
    posted = {}

    def fake_post(url, json, timeout, headers):
        assert headers == {"X-Dex-Submission-Generation": "generation-1"}
        posted.update(json)

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return {"status": "success"}

        return R()

    class Info:
        def raise_for_status(self):
            pass

        def json(self):
            return {"builds": BUILDS, "submission_generation": "generation-1"}

    play = rc.PlayRequest(checkpoint="wandb:e/p/r", task="T", replay_revision=True)
    with (
        patch.object(rc, "direct_recorder", return_value=recorder),
        patch.object(rp, "recorded_dependencies", return_value=DEPS),
        patch.object(rc.requests, "get", return_value=Info()),
        patch.object(rc.requests, "post", side_effect=fake_post),
    ):
        result = rc.direct_play("node:1", play)
    assert result["pins"] == {"dex": "a" * 40, "fabrics-sim": "b" * 40} and result["warnings"] == []
    assert posted["reuse_sim"] is False and posted["create_new_stage"] is True
    assert posted["args"].count("--pin") == 2


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


UTILS = {"__init__.py": "", "utils/__init__.py": ""}
COMPATIBLE_TREES = (
    "def robot_tree_pins(): return {}\ndef parse_pin(root): return root\ndef tree_dir(root): return root\n"
)
PREDATES = (RuntimeError, "fabrics-sim.*predates.*recorded dex-scale workspace")


@pytest.mark.parametrize(
    ("files", "refusal"),
    [
        ({"__init__.py": ""}, PREDATES),  # no utils package
        (UTILS, PREDATES),  # before fabrics-sim had a robot_trees module
        ({**UTILS, "utils/robot_trees.py": "def robot_tree_pins(): return {}\n"}, PREDATES),
        (
            {**UTILS, "utils/robot_trees.py": "import dex_scale_test_absent_dependency\n" + COMPATIBLE_TREES},
            (ModuleNotFoundError, "absent_dependency"),
        ),
        ({**UTILS, "utils/robot_trees.py": COMPATIBLE_TREES}, None),
    ],
    ids=["no-utils", "no-module", "incompatible", "broken-dependency", "compatible"],
)
def test_fabrics_replay_checks_asset_api_before_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    refusal: tuple[type[Exception], str] | None,
) -> None:
    for relative, content in files.items():
        path = tmp_path / "fabrics_sim" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    monkeypatch.setattr(rp, "checkout_root", lambda package: tmp_path)
    monkeypatch.setattr(rp, "_worktree", lambda *args: tmp_path)
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name.split(".")[0] in {"fabrics_sim", "dextrah", "dex_tensors"}
    }
    before = list(sys.path)
    retired = []
    try:
        if refusal is None:
            with rp.pinned_imports({"fabrics-sim": "a" * 40}, release_consumers=lambda: retired.append(True)):
                trees = importlib.import_module("fabrics_sim.utils.robot_trees")
                assert trees.tree_dir("root") == "root"
        else:
            with pytest.raises(refusal[0], match=refusal[1]):
                with rp.pinned_imports({"fabrics-sim": "a" * 40}, release_consumers=lambda: retired.append(True)):
                    pytest.fail("incompatible replay reached evaluation")
        assert retired == [True]
        assert sys.path == before
    finally:
        sys.modules.update(saved)


def test_pinned_imports_swaps_a_repo_for_one_play_and_restores_it(tmp_path, monkeypatch):
    repo = tmp_path / "fake-repo"
    (repo / "fakepkg").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "fakepkg" / "__init__.py").write_text("VERSION = 'old'\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "old")
    old = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "fakepkg" / "__init__.py").write_text("VERSION = 'new'\n")
    _git(repo, "commit", "-q", "-am", "new")

    monkeypatch.syspath_prepend(str(repo))
    monkeypatch.setattr(rp, "REPLAYABLE", {"fake-repo": "fakepkg"})
    monkeypatch.setattr(rp, "WORKTREE_ROOT", tmp_path / "worktrees")
    sys.modules.pop("fakepkg", None)
    assert importlib.import_module("fakepkg").VERSION == "new"
    # A namespace subpackage has no __file__; it must go by name or its path lookup breaks later.
    stale = types.ModuleType("fakepkg.utils")
    stale.__path__ = []
    sys.modules["fakepkg.utils"] = stale
    try:
        with rp.pinned_imports({"fake-repo": old}, release_consumers=lambda: None) as paths:
            assert paths["fake-repo"] == tmp_path / "worktrees" / "fake-repo" / old[:12]
            assert "fakepkg" not in sys.modules and "fakepkg.utils" not in sys.modules  # shared modules dropped
            assert importlib.import_module("fakepkg").VERSION == "old"
        assert "fakepkg" not in sys.modules
        assert importlib.import_module("fakepkg").VERSION == "new"  # back on the shared checkout
        with rp.pinned_imports(
            {"fake-repo": old}, release_consumers=lambda: None
        ):  # the worktree is reused, not recreated
            assert importlib.import_module("fakepkg").VERSION == "old"
    finally:
        sys.modules.pop("fakepkg", None)


def test_manual_pin_tokens_in_the_overrides_field_become_pins():
    play = rc.PlayRequest(
        checkpoint="c",
        task="T",
        env_overrides=["env.assist_cfg.initial_scale=0", "pin:dex=origin/my/feature"],
    )
    assert play.pins == {"dex": "origin/my/feature"} and play.reuse_sim is False
    assert play.env_overrides == ["env.assist_cfg.initial_scale=0"]
    args = play.script_args("cuda:0")
    assert args[args.index("--pin") + 1] == "dex=origin/my/feature"
    with pytest.raises(ValueError, match="pin:REPO=REF"):
        rc.PlayRequest(checkpoint="c", task="T", env_overrides=["assist=0"])


def test_pinned_imports_resolves_a_branch_ref(tmp_path, monkeypatch):
    repo = tmp_path / "fake-repo"
    (repo / "fakepkg2").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "fakepkg2" / "__init__.py").write_text("VERSION = 'main'\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "main")
    _git(repo, "branch", "feature")
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "feature"], check=True, capture_output=True, text=True
    ).stdout.strip()
    assert rp._resolve_ref(repo, "feature") == sha and rp._resolve_ref(repo, sha) == sha
    monkeypatch.setattr(rp, "WORKTREE_ROOT", tmp_path / "wt")
    assert rp._worktree(repo, "fake-repo", "feature") == tmp_path / "wt" / "fake-repo" / sha[:12]


@pytest.mark.parametrize(("pinned", "shared"), [("", "src"), ("src", "")])
def test_pinned_imports_takes_the_import_root_from_the_pinned_commit(tmp_path, monkeypatch, pinned, shared):
    """A pin can cross a move of the package into (or out of) ``src/``: the pinned tree's own
    layout decides what goes on the import path, never the shared checkout's."""
    repo = tmp_path / "fake-repo"
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    pinned_pkg, shared_pkg = repo / pinned / "fakepkg3", repo / shared / "fakepkg3"
    pinned_pkg.mkdir(parents=True)
    (pinned_pkg / "__init__.py").write_text("VERSION = 'pinned'\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "pinned")
    old = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    shared_pkg.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "mv", str(pinned_pkg), str(shared_pkg))
    (shared_pkg / "__init__.py").write_text("VERSION = 'shared'\n")
    _git(repo, "commit", "-q", "-am", "moved")

    monkeypatch.syspath_prepend(str(shared_pkg.parent))
    monkeypatch.setattr(rp, "REPLAYABLE", {"fake-repo": "fakepkg3"})
    monkeypatch.setattr(rp, "WORKTREE_ROOT", tmp_path / "worktrees")
    sys.modules.pop("fakepkg3", None)
    try:
        assert importlib.import_module("fakepkg3").VERSION == "shared"
        with rp.pinned_imports({"fake-repo": old}, release_consumers=lambda: None):
            assert importlib.import_module("fakepkg3").VERSION == "pinned"
    finally:
        sys.modules.pop("fakepkg3", None)


@pytest.mark.parametrize(
    ("packages", "message"),
    [
        ((), "the pinned tree has neither {root} nor {src}"),
        (
            ("fakepkg4", "src/fakepkg4"),
            "the pinned tree has both {root} and {src}; it does not say which one to import",
        ),
    ],
)
def test_pinned_imports_refuses_a_tree_without_exactly_one_package(tmp_path, packages, message):
    for package in packages:
        (tmp_path / package).mkdir(parents=True)
        (tmp_path / package / "__init__.py").write_text("")
    with pytest.raises(RuntimeError) as refusal:
        rp._import_root(tmp_path, "fakepkg4")
    assert str(refusal.value) == message.format(
        root=tmp_path / "fakepkg4/__init__.py", src=tmp_path / "src/fakepkg4/__init__.py"
    )


def test_an_unresolvable_pin_keeps_the_stage_and_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing was swapped, so the retained stage and loaded modules stay."""
    retire = Mock()
    robot_trees = types.ModuleType("fabrics_sim.utils.robot_trees")
    monkeypatch.setitem(sys.modules, "fabrics_sim.utils.robot_trees", robot_trees)
    monkeypatch.setattr(sys, "path", list(sys.path))
    loaded = dict(sys.modules)

    def refused(package: str) -> None:
        raise RuntimeError("no checkout")

    monkeypatch.setattr(rp, "checkout_root", refused)
    with pytest.raises(RuntimeError, match="no checkout"):
        with rp.pinned_imports({"fabrics-sim": "abc"}, release_consumers=retire):
            pytest.fail("the block must not run")
    retire.assert_not_called()
    assert dict(sys.modules) == loaded


def test_artifact_checkpoints_follow_source_run_metadata(monkeypatch):
    import types

    seen = {}

    class _Run:
        def files(self):
            return []

    class _Api:
        def __init__(self, timeout=None):
            pass

        def artifact(self, ref):
            seen["artifact"] = ref
            return types.SimpleNamespace(
                metadata={"source_run": "example-entity/lift_runs/example-run"}, manifest=SimpleNamespace(entries={})
            )

        def run(self, path):
            seen["run"] = path
            return _Run()

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=_Api))
    ref = "wandb-artifact://example-entity/lift_runs/example-policy:v0/nn/latest_x.pth"
    assert rp.recorded_dependencies(ref) is None  # the source run has no record → None, not an exception
    assert seen == {
        "artifact": "example-entity/lift_runs/example-policy:v0",
        "run": "example-entity/lift_runs/example-run",
    }

    class _NoSource(_Api):
        def artifact(self, ref):
            return types.SimpleNamespace(metadata={}, manifest=SimpleNamespace(entries={}))

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=_NoSource))
    with pytest.raises(RuntimeError, match="no source_run metadata"):
        rp.recorded_dependencies(ref)


def test_artifact_provenance_reads_source_run_launch_record(monkeypatch):
    url = "https://example.invalid/launch-config"
    run = Mock()
    run.files.return_value = [
        types.SimpleNamespace(name="unrelated.yaml", direct_url="unused"),
        types.SimpleNamespace(name=rp.LAUNCH_CONFIG, direct_url=url),
    ]
    api = Mock()
    api.artifact.return_value.metadata = {"source_run": "example-entity/training/source-run"}
    api.artifact.return_value.manifest.entries = {}
    api.run.return_value = run
    api_factory = Mock(return_value=api)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=api_factory))
    get = Mock(return_value=Mock(text=yaml.safe_dump({"resolved_dependencies": DEPS})))
    monkeypatch.setattr(requests, "get", get)

    result = rp.recorded_dependencies("wandb-artifact://example-entity/library/policy:v2/nn/latest.pth")

    assert result == DEPS
    api_factory.assert_called_once_with(timeout=120)
    api.artifact.assert_called_once_with("example-entity/library/policy:v2")
    api.run.assert_called_once_with("example-entity/training/source-run")
    run.files.assert_called_once_with()
    get.assert_called_once_with(url, timeout=120)


def test_a_run_that_recorded_a_separate_dex_tensors_checkout_is_refused():
    deps = [*DEPS, {"path": "/ws/dex-tensors", "resolved_commit": "e" * 40, "dirty": False}]
    with pytest.raises(RuntimeError, match="recorded workspace"):
        rp.replay_pins(deps, BUILDS)
    with pytest.raises(ValueError, match="REPO=REF"):
        rp.parse_pin("dex-tensors=main")


@pytest.mark.parametrize("ships_engine", [True, False])
def test_a_pinned_tree_supplies_the_package_it_carries(tmp_path, monkeypatch, ships_engine):
    # The host repo ships its own package and the engine beside it under src/, as dex does.
    repo = tmp_path / "host-repo"
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "src" / "hostpkg").mkdir(parents=True)
    (repo / "src" / "hostpkg" / "__init__.py").write_text("")
    if ships_engine:
        (repo / "src" / "enginepkg").mkdir()
        (repo / "src" / "enginepkg" / "__init__.py").write_text("VERSION = 'old'\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "old")
    old = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "src" / "enginepkg").mkdir(exist_ok=True)
    (repo / "src" / "enginepkg" / "__init__.py").write_text("VERSION = 'new'\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "new")

    monkeypatch.syspath_prepend(str(repo / "src"))
    monkeypatch.setattr(rp, "REPLAYABLE", {"host-repo": "hostpkg"})
    monkeypatch.setattr(rp, "CARRIED", {"host-repo": ("enginepkg",)})
    monkeypatch.setattr(rp, "WORKTREE_ROOT", tmp_path / "worktrees")
    for name in ("hostpkg", "enginepkg"):
        sys.modules.pop(name, None)
    assert importlib.import_module("enginepkg").VERSION == "new"
    try:
        if not ships_engine:
            with pytest.raises(RuntimeError, match="does not ship enginepkg"):
                with rp.pinned_imports({"host-repo": old}, release_consumers=lambda: None):
                    pytest.fail("a tree without the engine was pinned")
            assert importlib.import_module("enginepkg").VERSION == "new"
            return
        with rp.pinned_imports({"host-repo": old}, release_consumers=lambda: None):
            assert importlib.import_module("enginepkg").VERSION == "old"
        assert importlib.import_module("enginepkg").VERSION == "new"
    finally:
        for name in ("hostpkg", "enginepkg"):
            sys.modules.pop(name, None)


@pytest.mark.parametrize("selector,commit", [("", "latest"), ("#best", "best"), ("#best:adr8", "best_adr8")])
def test_remote_run_downloads_only_selected_provenance(monkeypatch, selector, commit):
    import requests

    names = [f"nn/{name}_stable.pth" for name in ["latest", "best", "best_adr8"]]
    names += [name[:-4] + "_" + rp.LAUNCH_CONFIG for name in names]
    run = SimpleNamespace(files=lambda: [SimpleNamespace(name=n, direct_url=n) for n in names])
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda **_: SimpleNamespace(run=lambda _: run)))
    response = Mock(text=yaml.safe_dump({"resolved_dependencies": [{"commit": commit}]}))
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    assert rp.recorded_dependencies("wandb:e/p/stable" + selector) == [{"commit": commit}]
    get.assert_called_once_with(f"nn/{commit}_stable_" + rp.LAUNCH_CONFIG, timeout=120)
    response.raise_for_status.assert_called_once()


def test_frozen_artifact_downloads_only_its_provenance(tmp_path, monkeypatch):
    sidecar = tmp_path / rp.LAUNCH_CONFIG
    sidecar.write_text(yaml.safe_dump({"resolved_dependencies": DEPS}))
    entry = Mock()
    entry.download.return_value = str(sidecar)
    artifact = SimpleNamespace(
        manifest=SimpleNamespace(entries={rp.LAUNCH_CONFIG: entry}), get_entry=Mock(return_value=entry)
    )
    api = SimpleNamespace(artifact=lambda _: artifact)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda **_: api))
    assert rp.recorded_dependencies("wandb-artifact://e/p/a:v0/nn/latest.pth") == DEPS
    artifact.get_entry.assert_called_once_with(rp.LAUNCH_CONFIG)
    entry.download.assert_called_once()


def test_local_non_checkpoint_path_has_no_provenance(tmp_path):
    assert rp.recorded_dependencies(str(tmp_path / "not-a-checkpoint.txt")) is None


def test_remote_legacy_checkpoint_cannot_borrow_newer_provenance(monkeypatch):
    run = SimpleNamespace(
        files=lambda: [
            SimpleNamespace(name=n)
            for n in ["nn/latest_stable.pth", "nn/best_stable_" + rp.LAUNCH_CONFIG, rp.LAUNCH_CONFIG]
        ]
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda **_: SimpleNamespace(run=lambda _: run)))
    with pytest.raises(RuntimeError, match="predates per-checkpoint provenance"):
        rp.recorded_dependencies("wandb:e/p/stable")


@pytest.mark.parametrize("ref", ["wandb-artifact://e/p/a:v0", "wandb-artifact://e/p/a:v0/"])
def test_artifact_provenance_requires_file_path(ref, monkeypatch):
    api = Mock()
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=api))
    with pytest.raises(ValueError, match="file"):
        rp.recorded_dependencies(ref)
    api.assert_not_called()


def test_non_pth_checkpoint_can_read_run_level_provenance(tmp_path):
    (tmp_path / rp.LAUNCH_CONFIG).write_text(yaml.safe_dump({"resolved_dependencies": DEPS}))
    assert rp.recorded_dependencies(str(tmp_path / "nn" / "checkpoint.bin")) == DEPS

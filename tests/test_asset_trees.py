"""Pinned trees resolve only in assembly; checkpoint identity and replay retirement stay explicit."""

import ast
import dataclasses
import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import create_autospec

import httpx
import pytest
from fabrics_sim.utils import robot_trees
from huggingface_hub.errors import HfHubHTTPError

from dex_scale.cluster.launch_provenance import write_launch_config
from dex_scale.integrations.dex.asset_inputs import configure_asset_trees
from dex_scale.sim_worker.script_executor import ScriptExecutor
from dex_scale.utils import asset_trees
from dex_scale.utils.asset_trees import (
    FABRICS_TREE_API,
    FABRICS_TREE_MODULE,
    prepare_asset_trees,
    resolve_tree_references,
    run_asset_trees,
    split_tree_reference,
    with_tree_paths,
)

FILES = {"voc_resized/shard_0/a.jpg": b"\xff\xd8 jpeg", "urdf/robot.urdf": b"<robot name='r'/>\n"}


@pytest.fixture(autouse=True)
def isolated_trees(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    robot_trees.clear_fetched_trees()
    monkeypatch.setattr(robot_trees, "robot_tree_pins", lambda: {})
    yield
    robot_trees.clear_fetched_trees()


@pytest.fixture
def dex_trees(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    trees = pytest.importorskip("dextrah.assets.trees")
    monkeypatch.setattr(trees, "robot_tree_pins", lambda: {})
    trees.bind_trees({}, pinned_by="test setup")
    yield
    trees.bind_trees({}, pinned_by="test cleanup")


@pytest.fixture
def fetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    root = "hf://datasets/test/assets@" + "a" * 40 + "/textures/backgrounds"
    snapshot = tmp_path / "snapshot"
    files = snapshot / "textures/backgrounds"
    for relative, content in FILES.items():
        path = files / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def download(repo_id: str, *, repo_type: str, revision: str, allow_patterns: str) -> str:
        assert repo_id == "test/assets" and repo_type == "dataset"
        assert revision == "a" * 40 and allow_patterns == "textures/backgrounds/*"
        return str(snapshot)

    monkeypatch.setattr(robot_trees, "snapshot_download", download)
    return root, files


def test_a_run_fetches_its_trees_and_resolves_references(fetched: tuple[str, Path]) -> None:
    root, files = fetched
    pins = prepare_asset_trees({"backgrounds": root}, pinned_by="run r")
    assert pins == {"backgrounds": root}
    value = {"dir": "asset-tree://backgrounds/voc_resized", "keys": ["asset-tree://backgrounds/urdf/robot.urdf", 3]}
    assert resolve_tree_references(value, pins) == {
        "dir": str(files / "voc_resized"),
        "keys": [str(files / "urdf/robot.urdf"), 3],
    }
    assert value["dir"] == "asset-tree://backgrounds/voc_resized"
    assert (files / "urdf/robot.urdf").read_bytes() == FILES["urdf/robot.urdf"]


@pytest.mark.parametrize(
    "error",
    [
        OSError("disk full"),
        ValueError("empty snapshot"),
        httpx.ConnectError("offline"),
        httpx.ReadTimeout("read timed out"),
    ],
)
def test_a_tree_this_host_cannot_fetch_names_the_run_and_credential(
    fetched: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def unavailable(repo_id: str, *, repo_type: str, revision: str, allow_patterns: str) -> NoReturn:
        raise error

    monkeypatch.setattr(robot_trees, "snapshot_download", unavailable)
    with pytest.raises(RuntimeError, match=r"asset tree 'backgrounds'.*run r.*Hugging Face token") as raised:
        prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run r")
    assert f"{type(error).__name__}: {error}" in str(raised.value)
    assert raised.value.__cause__ is error


def test_a_hub_http_failure_keeps_signed_urls_out_of_the_error_text(
    fetched: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    signed = "https://cas-bridge.xethub.hf.co/xet-bridge-us/file?X-Amz-Signature=SECRET"
    response = httpx.Response(503, headers={"x-request-id": "req-1"}, request=httpx.Request("GET", signed))
    error = HfHubHTTPError(f"503 Server Error for url: {signed}", response=response)

    def unavailable(repo_id: str, *, repo_type: str, revision: str, allow_patterns: str) -> NoReturn:
        raise error

    monkeypatch.setattr(robot_trees, "snapshot_download", unavailable)
    with pytest.raises(RuntimeError, match=r"HfHubHTTPError: HTTP 503 \(request id req-1\)") as raised:
        prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run r")
    assert "SECRET" not in str(raised.value)
    assert raised.value.__cause__ is error


@pytest.mark.parametrize(
    ("error", "kept"),
    [
        (ValueError("Unknown scheme for proxy URL URL('socks4://SECRET@proxy:1080')"), "socks4://<redacted>@proxy"),
        (OSError("cannot read https://user:SECRET@host/file?sig=SECRET"), "https://<redacted>@host/file?<redacted>"),
    ],
)
def test_other_fetch_failures_keep_their_text_without_url_credentials(
    fetched: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, error: Exception, kept: str
) -> None:
    def unavailable(repo_id: str, *, repo_type: str, revision: str, allow_patterns: str) -> NoReturn:
        raise error

    monkeypatch.setattr(robot_trees, "snapshot_download", unavailable)
    with pytest.raises(RuntimeError) as raised:
        prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run r")
    assert kept in str(raised.value)
    assert "SECRET" not in str(raised.value)
    assert raised.value.__cause__ is error


def test_the_replay_api_names_every_fabrics_reader_this_module_imports() -> None:
    tree = ast.parse(Path(asset_trees.__file__).read_text())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == FABRICS_TREE_MODULE
        for alias in node.names
    }
    assert imported and imported <= set(FABRICS_TREE_API)


def test_a_later_run_refetches_an_evicted_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = "hf://datasets/test/assets@" + "a" * 40 + "/textures"
    snapshot = tmp_path / "snapshot"
    files = snapshot / "textures"

    def download(repo_id: str, *, repo_type: str, revision: str, allow_patterns: str) -> str:
        files.mkdir(parents=True)
        (files / "image.jpg").write_bytes(b"image")
        return str(snapshot)

    monkeypatch.setattr(robot_trees, "snapshot_download", download)
    prepare_asset_trees({"backgrounds": root}, pinned_by="first run")
    shutil.rmtree(snapshot)
    pins = prepare_asset_trees({"backgrounds": root}, pinned_by="second run")
    assert files.is_dir()
    resolved = resolve_tree_references("asset-tree://backgrounds/image.jpg", pins)
    assert Path(resolved).read_bytes() == b"image"


@pytest.mark.parametrize(
    "reference",
    [
        "asset-tree://backgrounds/voc_resized",
        "asset-tree://backgrounds/a/b.jpg",
        "asset-tree://backgrounds",
        "asset-tree://backgrounds/",
        "asset-tree:///voc",
        "asset-tree://backgrounds/../escape",
        "asset-tree://backgrounds/a//b",
        "asset-tree://backgrounds/./a",
        "asset-tree://backgrounds/a?b",
        "asset-tree://../a",
        "asset-tree:/backgrounds/a",
    ],
)
def test_tree_references_parse_exactly_as_dextrah_parses_them(reference):
    # Any value in the scheme is a reference, so a malformed one is refused rather than passed on as a path.
    if reference.startswith("asset-tree:") and not reference.startswith("asset-tree://"):
        with pytest.raises(ValueError, match="invalid asset tree reference"):
            resolve_tree_references({"dir": reference}, {})
    tree_paths = pytest.importorskip("dextrah.assets.tree_paths")
    try:
        expected = tree_paths.split_tree_reference(reference)
    except ValueError:
        with pytest.raises(ValueError, match="invalid asset tree reference"):
            split_tree_reference(reference)
    else:
        assert split_tree_reference(reference) == expected


def test_explicit_mappings_do_not_inherit_an_earlier_runs_trees(fetched: tuple[str, Path]) -> None:
    pins = prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run a")
    assert prepare_asset_trees({}, pinned_by="run b") == {}
    with pytest.raises(ValueError, match=r"asset tree 'backgrounds', which this run does not pin; it pins \[\]"):
        resolve_tree_references("asset-tree://backgrounds/urdf/robot.urdf", {})
    assert resolve_tree_references("asset-tree://backgrounds/urdf/robot.urdf", pins) == str(
        fetched[1] / "urdf/robot.urdf"
    )


def test_fabrics_pin_mismatch_refuses_before_fetch(fetched: tuple[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(robot_trees, "robot_tree_pins", lambda: {"backgrounds": fetched[0] + "/other"})
    monkeypatch.setattr(
        robot_trees, "snapshot_download", lambda *args, **kwargs: pytest.fail("download before validation")
    )
    with pytest.raises(ValueError, match="resume on a checkout of its training commit"):
        prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run r")


def test_nonempty_trees_require_dex_before_fetch(fetched: tuple[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "dextrah" else find_spec(name))
    monkeypatch.setattr(
        robot_trees, "snapshot_download", lambda *args, **kwargs: pytest.fail("download before validation")
    )
    with pytest.raises(RuntimeError, match=r"run r.*asset_trees.*Dex.*dextrah"):
        prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run r")


@pytest.mark.parametrize("tree", ["background textures", "../backgrounds", ""])
def test_invalid_tree_name_refuses_before_fetch(
    fetched: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, tree: str
) -> None:
    monkeypatch.setattr(
        robot_trees, "snapshot_download", lambda *args, **kwargs: pytest.fail("download before validation")
    )
    with pytest.raises(ValueError, match=r"run r.*invalid asset tree name"):
        prepare_asset_trees({tree: fetched[0]}, pinned_by="run r")


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.usefixtures("dex_trees")
def test_playback_without_a_launch_record_reads_checkpoint_pins(
    fetched: tuple[str, Path], tmp_path: Path, historical: bool
) -> None:
    import torch

    from dex_scale.utils.asset_trees import checkpoint_asset_trees

    root, _ = fetched
    entry = {"root": root, "manifest_sha256": "b" * 64} if historical else root
    checkpoint = tmp_path / "teacher.pth"
    torch.save({"extra_state": {"asset_pins": {"backgrounds": entry}}}, checkpoint)
    assert checkpoint_asset_trees(str(checkpoint)) == {"backgrounds": root}


@pytest.mark.parametrize("explicit_empty_pins", [False, True])
def test_tree_free_evaluation_checkpoint_does_not_import_dextrah(tmp_path: Path, explicit_empty_pins: bool) -> None:
    import torch

    checkpoint = tmp_path / "legacy.pth"
    state = {"extra_state": {"asset_pins": {}}} if explicit_empty_pins else {"update": 1}
    torch.save(state, checkpoint)
    code = """
import importlib.abc
import sys

class NoDextrah(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'dextrah' or fullname.startswith('dextrah.'):
            raise ModuleNotFoundError('dextrah is not installed')

sys.meta_path.insert(0, NoDextrah())
from dex_scale.utils.asset_trees import checkpoint_asset_trees

assert checkpoint_asset_trees(sys.argv[1]) == {}
assert not any(name == 'dextrah' or name.startswith('dextrah.') for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(checkpoint)], check=True)


@pytest.mark.parametrize("state", [None, [], ""])
def test_empty_nonmapping_checkpoint_pins_are_not_tree_free(state: object) -> None:
    from dex_scale.integrations.dex.asset_inputs import checkpoint_pins

    with pytest.raises(ValueError, match="asset_pins must be a mapping"):
        checkpoint_pins({"asset_pins": state}, source="checkpoint")


@pytest.mark.usefixtures("dex_trees")
def test_evaluation_uses_the_launch_records_trees_for_a_checkpoint_without_pins(fetched, tmp_path, monkeypatch):
    import torch

    import dex_scale.cluster.launch_provenance as provenance
    from dex_scale.utils.asset_trees import checkpoint_asset_trees

    monkeypatch.setattr(provenance, "discovered_task_checkouts", lambda: [])
    declared = {"backgrounds": fetched[0]}
    write_launch_config(tmp_path, "run", {"asset_trees": json.dumps(declared)})
    (tmp_path / "run" / "nn").mkdir()
    checkpoint = tmp_path / "run" / "nn" / "legacy.pth"
    torch.save({"update": 1}, checkpoint)
    assert checkpoint_asset_trees(str(checkpoint)) == declared


@pytest.mark.parametrize("saved", ["fetched", "empty"])
@pytest.mark.usefixtures("dex_trees")
def test_evaluation_uses_the_checkpoints_recorded_pins_over_its_launch_record(
    fetched: tuple[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, saved: str
) -> None:
    """A run whose assets were swapped after launch saved other pins: those are what the policy trained on."""
    import torch

    import dex_scale.cluster.launch_provenance as provenance
    from dex_scale.utils.asset_trees import checkpoint_asset_trees

    monkeypatch.setattr(provenance, "discovered_task_checkouts", lambda: [])
    pins = {"backgrounds": fetched[0]} if saved == "fetched" else {}
    # The launch record's root is not cached here: fetching it would fail the test.
    launched = {"backgrounds": "hf://datasets/test/assets@" + "a" * 40 + "/other"}
    write_launch_config(tmp_path, "run", {"asset_trees": json.dumps(launched)})
    checkpoint = tmp_path / "run/nn/last.pth"
    checkpoint.parent.mkdir()
    torch.save({"extra_state": {"asset_pins": pins}}, checkpoint)
    download = robot_trees.snapshot_download
    requested = []

    def recording(*args, **kwargs):
        requested.append(repr((args, kwargs)))
        return download(*args, **kwargs)

    monkeypatch.setattr(robot_trees, "snapshot_download", recording)
    assert checkpoint_asset_trees(str(checkpoint)) == pins
    assert not any("/other" in call or "'other'" in call for call in requested)
    assert "differ from its launch record" in capsys.readouterr().out


@pytest.mark.usefixtures("dex_trees")
def test_malformed_checkpoint_pin_fails_before_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from dex_scale.utils.asset_trees import checkpoint_asset_trees

    checkpoint = tmp_path / "invalid.pth"
    torch.save(
        {"extra_state": {"asset_pins": {"backgrounds": "hf://datasets/test/assets@main/textures/a"}}}, checkpoint
    )
    monkeypatch.setattr(
        robot_trees, "snapshot_download", lambda *args, **kwargs: pytest.fail("download before validation")
    )
    with pytest.raises(ValueError):
        checkpoint_asset_trees(str(checkpoint))


def test_a_process_without_trees_never_imports_fabrics_sim():
    code = (
        "import sys; from dex_scale.utils.asset_trees import prepare_asset_trees; "
        "prepare_asset_trees({}, pinned_by='run'); assert 'fabrics_sim' not in sys.modules, sorted(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@dataclasses.dataclass
class _Run:
    embedding: dict
    algo_cfg: dict


def test_assembly_reads_bound_files_while_the_recorded_config_keeps_its_references(fetched):
    prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run r")
    recorded = _Run(
        embedding={"augmentation": {"background": {"dir": "asset-tree://backgrounds/voc_resized"}}},
        algo_cfg={"lr": 1e-3},
    )
    assembly = with_tree_paths(recorded, {"backgrounds": fetched[0]})
    assert assembly.embedding["augmentation"]["background"]["dir"] == str(fetched[1] / "voc_resized")
    assert recorded.embedding["augmentation"]["background"]["dir"] == "asset-tree://backgrounds/voc_resized"
    assert assembly.algo_cfg is recorded.algo_cfg
    plain = _Run(embedding={}, algo_cfg={})
    assert with_tree_paths(plain, {}) is plain


@pytest.mark.usefixtures("dex_trees")
def test_a_repinned_tree_changes_the_rollout_and_player_reuse_fingerprints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dex_scale.rollouts.dex_rl import DexRLRollout
    from dex_scale.runners import eval_policy
    from dex_scale.utils import sim_lifecycle
    from dex_scale.utils.env_reuse import EnvReuseRefused, assert_env_reusable

    def download(repo_id: str, *, repo_type: str, revision: str, allow_patterns: str) -> str:
        snapshot = tmp_path / revision
        (snapshot / "textures/backgrounds/urdf").mkdir(parents=True, exist_ok=True)
        (snapshot / "textures/backgrounds/urdf/robot.urdf").write_bytes(FILES["urdf/robot.urdf"])
        return str(snapshot)

    monkeypatch.setattr(robot_trees, "snapshot_download", download)
    rollout = DexRLRollout.__new__(DexRLRollout)
    rollout.task = "Test"
    rollout.device = "cpu"
    rollout.worker_id = 0
    monkeypatch.setattr(rollout, "_load_task_config", lambda: {})
    monkeypatch.setattr(rollout, "_resolve_task_overrides", lambda config: [])
    args = SimpleNamespace(task="Test", device="cpu", num_envs=1, seed=42)
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=True), simulation_app=None)
    monkeypatch.setattr(sim_lifecycle, "create_or_adopt_env", lambda **kwargs: kwargs["reuse_build"])

    def builds(commit: str) -> tuple:
        trees = {"backgrounds": f"hf://datasets/test/assets@{commit}/textures/backgrounds"}
        rollout.config = {"asset_trees": trees, "envs_per_rollout": 1, "seed": 42}
        player = eval_policy._build_env(args, [], {}, worker=worker, asset_trees=trees)
        return rollout._reuse_build(), player

    before, after = builds("a" * 40), builds("b" * 40)
    for old, new in zip(before, after, strict=True):
        with pytest.raises(EnvReuseRefused, match="asset_trees"):
            assert_env_reusable(old, new)


def test_a_checkpoint_finds_its_runs_trees_in_the_launch_record(tmp_path, monkeypatch):
    import dex_scale.cluster.launch_provenance as provenance

    monkeypatch.setattr(provenance, "discovered_task_checkouts", lambda: [])
    trees = {
        "backgrounds": "hf://datasets/test/assets@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/textures/backgrounds/v1"
    }
    write_launch_config(tmp_path, "run", {"asset_trees": json.dumps(trees)})
    (tmp_path / "run" / "nn").mkdir()
    assert run_asset_trees(str(tmp_path / "run" / "nn" / "last.pth")) == trees
    write_launch_config(tmp_path, "plain", {"asset_trees": None})
    assert run_asset_trees(str(tmp_path / "plain" / "nn" / "last.pth")) == {}
    assert run_asset_trees(str(tmp_path / "unrecorded" / "nn" / "last.pth")) == {}


@pytest.mark.parametrize("task_slots", [None, {"asset-test": 0}])
@pytest.mark.parametrize("resume_mode", ["checkpoint", "resume_own_run"])
@pytest.mark.usefixtures("dex_trees")
def test_learner_checkpoint_rebinds_declared_trees(
    fetched: tuple[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_slots: dict[str, int] | None,
    resume_mode: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from unittest.mock import Mock

    import gymnasium as gym
    import torch
    from dex_rl.config_data import config_root
    from dex_rl.utils.recovery import RecoveredBundle
    from dextrah.assets.tree_paths import tree_root
    from dextrah.assets.trees import ASSET_LINEAGE_KEY, ASSET_PINS_KEY, TreeUse, checkpoint_assets
    from dextrah.deployment.artifacts import bind_checkpoint_trees

    from dex_scale.learners import dex_rl as learners
    from dex_scale.learners.dex_rl import DexRLLearner

    # The learner writes the keys dextrah's checkpoint readers take.
    assert (learners._ASSET_PINS_KEY, learners._ASSET_LINEAGE_KEY) == (ASSET_PINS_KEY, ASSET_LINEAGE_KEY)

    root, files = fetched
    task = "DexScale-CheckpointAssets-Test-v0"
    monkeypatch.setitem(
        gym.envs.registry,
        task,
        gym.envs.registration.EnvSpec(task, kwargs={"asset_trees": {"backgrounds": TreeUse(robot=False)}}),
    )
    learner = DexRLLearner(
        {
            "task": task,
            "config": str(config_root() / "ant" / "dex_rl_ppo_cfg.yaml"),
            "algorithm": "ppo",
            "envs_per_rollout": 2,
            "policy_device": "cpu",
            "seed": 0,
            "run_name": "asset-test",
            "logdir": str(tmp_path),
            "asset_trees": {"backgrounds": root},
            "task_index_map": task_slots,
        }
    )
    learner.algorithm_config = learner.load_algorithm_config()
    learner.create_policy(
        {
            "obs_shape": (36,),
            "action_shape": (8,),
            "obs_groups": {"obs": ["policy"], "states": []},
            "obs_space_shapes": {"policy": (36,)},
            "obs_shape_metadata": {"is_dict": False},
        }
    )
    learner.run_name = "asset-test"
    learner._setup_checkpointing()
    checkpoint = learner._checkpoint_manager.save_final(1, learner.algo)
    recorded = checkpoint_assets(checkpoint)
    assert recorded is not None
    assert recorded.pins["backgrounds"] == root
    assert recorded.lineage == {}
    extra = torch.load(checkpoint, weights_only=True)["extra_state"]
    pins_state = extra["asset_pins"]
    if task_slots is not None:
        assert extra["task_slots"] == task_slots
    else:
        assert "task_slots" not in extra
    configure_asset_trees({}, source="next process")
    with pytest.raises(ValueError, match="backgrounds.*not bound"):
        tree_root("backgrounds")
    bind_checkpoint_trees(task, {}, checkpoint, robot=False)
    assert tree_root("backgrounds") == files

    # A resume compares the recorded pins with the run's trees.
    learner._check_asset_pins(extra)
    learner._check_asset_pins({})  # a checkpoint written before runs recorded pins
    # Other tree versions are reported, not refused: runs swap assets.
    moved = {"backgrounds": root + "/other"}
    learner._check_asset_pins({"asset_pins": moved})
    assert "asset_pins differ from this run's asset_trees for ['backgrounds']" in capsys.readouterr().out

    # Input checkpoints are resolved once and recorded with the asset record they carried.
    import hashlib

    from dex_rl.algos.registry import get_config_class
    from dex_rl.utils.distributed import DistributedContext

    from dex_scale.utils.asset_trees import record_input_checkpoints

    student_exp = get_config_class("dagger").from_dex_rl_cfg(
        {**learner.algorithm_config, "algorithm": "dagger"},
        task_id=task,
        algorithm="dagger",
        num_envs=2,
        device="cpu",
        teacher_ckpt=checkpoint,
    )
    runtime, lineage = record_input_checkpoints(student_exp, DistributedContext(device="cpu"))
    assert runtime.teacher_ckpt == checkpoint and student_exp.teacher_ckpt == checkpoint
    assert lineage == {
        "teacher": {
            "checkpoint": {
                "ref": checkpoint,
                "file": Path(checkpoint).name,
                "sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            },
            "asset_pins": pins_state,
            "asset_lineage": {},
        }
    }
    # dextrah's readers accept the recorded entry.
    from dextrah.assets.trees import check_lineage

    check_lineage(lineage, source="student", key=ASSET_LINEAGE_KEY)

    # An algorithm that consumes no teacher records none; an unreadable input is skipped, not fatal.
    init_exp = get_config_class("ppo").from_dex_rl_cfg(
        learner.algorithm_config,
        task_id=task,
        algorithm="ppo",
        num_envs=2,
        device="cpu",
        teacher_ckpt=checkpoint,
        init_policy_ckpt=str(tmp_path / "missing.pth"),
    )
    _, init_lineage = record_input_checkpoints(init_exp, DistributedContext(device="cpu"))
    assert init_lineage == {}

    # A teacher lookup that fails (an unreachable wandb run on restart) is not recorded and
    # assembly keeps the original reference.
    def unreachable(ref, dist_ctx=None):
        raise RuntimeError("wandb unreachable")

    import copy

    remote = copy.copy(student_exp)
    remote.teacher_ckpt = "wandb:e/p/teacher"
    with monkeypatch.context() as offline:
        offline.setattr("dex_rl.utils.checkpoint.resolve_checkpoint", unreachable)
        assembly, remote_lineage = record_input_checkpoints(remote, DistributedContext(device="cpu"))
    assert remote_lineage == {} and assembly.teacher_ckpt == "wandb:e/p/teacher"

    # Continuing the teacher preserves its empty lineage through the real resume/save protocol.
    with monkeypatch.context() as recovery:
        recovery.setitem(learner.config, resume_mode, checkpoint if resume_mode == "checkpoint" else True)
        if resume_mode == "resume_own_run":
            for key, value in {"wandb_entity": "e", "wandb_project": "p", "wandb_run_id": "teacher"}.items():
                recovery.setitem(learner.config, key, value)
            lookup = Mock(return_value=RecoveredBundle(checkpoint, 1, "a" * 64))
            recovery.setattr("dex_scale.learners.base.own_run_checkpoint", lookup)
        resolved = learner._resume_spec()
        assert resolved == checkpoint
        if resume_mode == "resume_own_run":
            lookup.assert_called_once_with("e", "p", "teacher", seed=0)
        learner.load_checkpoint(resolved)
    recovered = learner._checkpoint_manager.save_final(2, learner.algo)
    assert checkpoint_assets(recovered).lineage == {}
    configure_asset_trees({}, source="after recovery")
    with pytest.raises(ValueError, match="backgrounds.*not bound"):
        tree_root("backgrounds")
    bind_checkpoint_trees(task, {}, recovered, robot=False)
    assert tree_root("backgrounds") == files

    learner._checkpoint_manager = None
    learner._asset_lineage = lineage
    learner._setup_checkpointing()
    student = learner._checkpoint_manager.save_final(3, learner.algo)
    extra = torch.load(student, weights_only=True)["extra_state"]
    assert extra["asset_pins"] == pins_state and extra["asset_lineage"] == lineage
    assert checkpoint_assets(student).lineage == lineage
    learner._check_extra_state(extra)

    # A resume with a different teacher records the one this launch consumed; nothing refuses it.
    changed = {
        "teacher": {**lineage["teacher"], "checkpoint": {**lineage["teacher"]["checkpoint"], "sha256": "0" * 64}}
    }
    learner._asset_lineage = changed
    learner._check_extra_state(extra)
    assert learner._checkpoint_extra_state["asset_lineage"] == changed


def test_nested_dataclass_paths_resolve_without_changing_the_recorded_config(fetched: tuple[str, Path]) -> None:
    @dataclasses.dataclass(frozen=True)
    class Augmentation:
        directory: str

    prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run")
    recorded = _Run(embedding={"augmentation": Augmentation("asset-tree://backgrounds/voc_resized")}, algo_cfg={})
    assembly = with_tree_paths(recorded, {"backgrounds": fetched[0]})
    assert assembly.embedding["augmentation"].directory == str(fetched[1] / "voc_resized")
    assert recorded.embedding["augmentation"].directory == "asset-tree://backgrounds/voc_resized"


@pytest.mark.usefixtures("dex_trees")
def test_native_evaluation_reads_asset_metadata_once(
    fetched: tuple[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from dex_rl.utils import checkpoint as checkpoints
    from dextrah.assets.tree_paths import tree_root

    from dex_scale.rollouts import task_identity
    from dex_scale.runners import eval_policy

    pins = prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="native")
    checkpoint = str(tmp_path / "native.pth")
    recorded = dict(pins)
    torch.save({"extra_state": {"asset_pins": recorded, "asset_lineage": {}}}, checkpoint)
    load = torch.load
    reads = []

    def load_once(path, **kwargs):
        reads.append(path)
        return load(path, **kwargs)

    def built(*args, **kwargs):
        assert kwargs["asset_trees"] == {"backgrounds": fetched[0]}
        assert tree_root("backgrounds") == fetched[1]
        raise RuntimeError("environment reached")

    monkeypatch.setattr(torch, "load", load_once)
    monkeypatch.setattr(checkpoints, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(checkpoints, "load_run_config", lambda path: {})
    monkeypatch.setattr(task_identity, "evaluation_task_config", lambda *args: {})
    monkeypatch.setattr(eval_policy, "_build_env", built)
    args, overrides = eval_policy._parse_args(["--checkpoint", checkpoint, "--task", "Test", "--device", "cpu"])
    with pytest.raises(RuntimeError, match="environment reached"):
        eval_policy._evaluate(args, overrides, checkpoint, 0, "test", {}, worker=None)
    assert reads == [checkpoint]


@pytest.mark.parametrize("pinned,persistent", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("segment_error", [None, RuntimeError, KeyboardInterrupt])
@pytest.mark.usefixtures("dex_trees")
def test_playback_stage_retires_before_code_restore(
    fetched: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    pinned: bool,
    persistent: bool,
    segment_error: type[BaseException] | None,
) -> None:
    from dex_scale.runners import eval_policy
    from dex_scale.utils import revision_pins

    root = revision_pins.checkout_root("fabrics_sim")
    monkeypatch.setattr(revision_pins, "_worktree", lambda *args: root)
    monkeypatch.setattr(revision_pins, "_purge", lambda *args: None)
    stage = {"alive": False}

    def retire(**kwargs):
        # Teardown can still read the immutable snapshot payload.
        assert stage["alive"]
        assert (fetched[1] / "urdf/robot.urdf").read_bytes() == FILES["urdf/robot.urdf"]
        if persistent:
            assert kwargs == {"reuse_sim": False, "create_new_stage": True}
        stage["alive"] = False

    def segment(*args, **kwargs):
        configure_asset_trees({"backgrounds": fetched[0]}, source="play")
        stage["alive"] = True
        if segment_error is not None:
            raise segment_error("segment failed")

    app = SimpleNamespace(close=retire)
    worker = create_autospec(ScriptExecutor, instance=True, spec_set=True) if persistent else None
    if worker is not None:
        worker.prepare_simulation.side_effect = retire
    monkeypatch.setattr(eval_policy, "_simulation", lambda _: (app, worker))
    monkeypatch.setattr(eval_policy, "_report_task_code", lambda _: None)
    monkeypatch.setattr(eval_policy, "_main_segment", segment)
    argv = ["--checkpoint", "native.pth", "--task", "Test"]
    if pinned:
        argv += ["--pin", "fabrics-sim=test"]
    if segment_error is not None:
        with pytest.raises(segment_error, match="segment failed"):
            eval_policy.main(argv)
    else:
        eval_policy.main(argv)
    assert stage["alive"] is (not pinned)


def test_standalone_app_closes_when_pin_context_cannot_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.runners import eval_policy
    from dex_scale.utils import revision_pins

    closed = []
    app = SimpleNamespace(close=lambda: closed.append(True))

    def refused(package: str) -> NoReturn:
        raise ValueError("pin setup refused")

    monkeypatch.setattr(eval_policy, "_simulation", lambda _: (app, None))
    monkeypatch.setattr(revision_pins, "checkout_root", refused)
    # Keep this test process attached to its original module instances.
    monkeypatch.setattr(revision_pins, "_purge", lambda *args: None)
    with pytest.raises(ValueError, match="pin setup refused"):
        eval_policy.main(["--checkpoint", "native.pth", "--task", "Test", "--pin", "fabrics-sim=test"])
    assert closed == [True]


@pytest.mark.usefixtures("dex_trees")
def test_failed_pinned_stage_teardown_keeps_mapping_and_imports(
    fetched: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dextrah.assets.tree_paths import tree_root

    from dex_scale.runners import eval_policy
    from dex_scale.utils import revision_pins

    root = revision_pins.checkout_root("fabrics_sim")
    monkeypatch.setattr(revision_pins, "_worktree", lambda *args: root)
    purged = []
    monkeypatch.setattr(revision_pins, "_purge", lambda *args: purged.append(args))
    monkeypatch.setattr(sys, "path", list(sys.path))

    def retire(**kwargs):
        raise RuntimeError("stage teardown failed")

    def segment(*args, **kwargs):
        configure_asset_trees({"backgrounds": fetched[0]}, source="play")

    worker = create_autospec(ScriptExecutor, instance=True, spec_set=True)
    worker.prepare_simulation.side_effect = retire
    monkeypatch.setattr(eval_policy, "_simulation", lambda _: (None, worker))
    monkeypatch.setattr(eval_policy, "_report_task_code", lambda _: None)
    monkeypatch.setattr(eval_policy, "_main_segment", segment)
    with pytest.raises(SystemExit, match="worker process must be replaced") as failure:
        eval_policy.main(["--checkpoint", "native.pth", "--task", "Test", "--pin", "fabrics-sim=test"])
    assert isinstance(failure.value.__cause__, RuntimeError)
    assert str(failure.value.__cause__) == "stage teardown failed"
    assert "RuntimeError: stage teardown failed" in capsys.readouterr().err
    assert len(purged) == 1  # Entry purge only; the live consumer still needs its pinned modules.
    assert sys.path[0] == str(root / "src")
    assert tree_root("backgrounds") == fetched[1]


@pytest.mark.usefixtures("dex_trees")
def test_resume_mismatch_reports_both_pin_values(fetched: tuple[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    from dex_scale.learners.dex_rl import DexRLLearner

    learner = DexRLLearner.__new__(DexRLLearner)
    learner._asset_pins = prepare_asset_trees({"backgrounds": fetched[0]}, pinned_by="run")
    current = learner._asset_pins["backgrounds"]
    learner._check_asset_pins({"asset_pins": {"backgrounds": fetched[0] + "/other"}})  # reported, not refused
    message = capsys.readouterr().out
    assert "backgrounds" in message and fetched[0] in message
    assert fetched[0] + "/other" in message and current in message


def test_native_vision_student_background_config_resolves_before_assembly(fetched) -> None:
    pytest.importorskip("dextrah.training.launch")
    from dex_rl.algos.registry import get_config_class
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
    from dex_rl.utils.image_augmentation import parse_image_augmentation_cfg
    from dextrah.training.launch import REPO_ROOT

    cfg = load_dex_rl_cfg(
        config_path=str(REPO_ROOT / "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_cfg.yaml"),
        algorithm="dagger",
    )
    exp = get_config_class("dagger").from_dex_rl_cfg(
        cfg,
        task_id="Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
        algorithm="dagger",
        num_envs=2,
        device="cpu",
        teacher_ckpt="teacher.pth",
    )
    with pytest.raises(ValueError, match="absolute path or pkg"):
        parse_image_augmentation_cfg(exp.embedding)
    pins = prepare_asset_trees({"distillation_backgrounds": fetched[0]}, pinned_by="student")
    assembly = with_tree_paths(exp, pins)
    parsed = parse_image_augmentation_cfg(assembly.embedding)
    assert parsed["background"]["dir"] == str(fetched[1] / "voc_resized")
    assert exp.embedding["augmentation"]["background"]["dir"].startswith("asset-tree://")


@pytest.mark.usefixtures("dex_trees")
def test_checkpoints_record_the_trees_collectors_added_after_launch(tmp_path, monkeypatch, capsys) -> None:
    """The orchestrator grows the launch record; the learner reads it at save without rebinding its own trees."""
    import dex_scale.cluster.launch_provenance as provenance
    from dex_scale.learners.dex_rl import DexRLLearner

    monkeypatch.setattr(provenance, "discovered_task_checkouts", lambda: [])
    robot = "hf://datasets/test/assets@" + "a" * 40 + "/robots/arm/v1"
    box = "hf://datasets/test/assets@" + "b" * 40 + "/objects/box/v1"
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.config, learner.run_name = {"logdir": str(tmp_path), "run_name": "run"}, "run"
    learner._asset_pins, learner._asset_lineage, learner._checkpoint_extra_state = {"robot": robot}, {}, {}
    assert learner._saved_extra_state()["asset_pins"] == {"robot": robot}  # no launch record: the learner's own
    write_launch_config(tmp_path, "run", {"asset_trees": json.dumps({"robot": robot})})
    assert provenance.record_asset_trees(tmp_path, "run", {"robot": robot, "box": box})
    assert run_asset_trees(str(tmp_path / "run" / "nn" / "last.pth")) == {"robot": robot, "box": box}
    saved = learner._saved_extra_state()
    assert saved["asset_pins"] == {"box": box, "robot": robot} and saved["asset_lineage"] == {}
    assert learner._asset_pins == {"robot": robot}
    # A resume of this run's own checkpoint is not reported as a tree change.
    learner._check_asset_pins(saved)
    assert "differ" not in capsys.readouterr().out
    # The learner's bound root wins over a stale record.
    provenance.record_asset_trees(tmp_path, "run", {"robot": box})
    assert learner._saved_extra_state()["asset_pins"] == {"robot": robot}
    assert "recording the learner's" in capsys.readouterr().out
    # An embedded orchestrator has no launch record to grow.
    assert not provenance.record_asset_trees(tmp_path, "embedded", {"box": box})

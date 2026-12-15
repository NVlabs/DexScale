"""Checkpoint specs: local paths pass through, W&B artifact files are downloaded per rank."""

import pathlib
import sys
import types

import pytest

from dex_scale.cluster.commands.setup import _build_git_setup_script
from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig
from dex_scale.utils.checkpoint_spec import is_remote_checkpoint_spec, resolve_checkpoint_spec


def test_local_path_is_returned_unchanged(tmp_path):
    assert resolve_checkpoint_spec("/models/last.pth", str(tmp_path)) == "/models/last.pth"


@pytest.mark.parametrize(
    "spec",
    [
        "wandb-artifact://example-entity/proj/ckpts:v0",  # no file inside the artifact
        "wandb-artifact://example-entity/proj/ckpts/run/last.pth",  # no alias
        "wandb-artifact://example-entity/ckpts:v0/last.pth",  # no project
    ],
)
def test_malformed_artifact_spec_raises(spec, tmp_path):
    with pytest.raises(ValueError, match="must look like"):
        resolve_checkpoint_spec(spec, str(tmp_path))


class _FakeEntry:
    def __init__(self, size):
        self.size = size


def _fake_wandb(monkeypatch, seen, payload=b"checkpoint-bytes", delay=0.0, version="v1"):
    """A W&B client whose artifact writes one file into the requested root and reports its manifest size."""
    import time

    class FakeArtifact:
        manifest = types.SimpleNamespace(entries={"teacher/nn/last.pth": _FakeEntry(len(payload))})

        def __init__(self):
            self.version = version

        def download(self, root):
            seen.setdefault("roots", []).append(root)
            time.sleep(delay)
            target = pathlib.Path(root) / "teacher" / "nn" / "last.pth"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            return root

    class FakeApi:
        def artifact(self, ref):
            seen["ref"] = ref
            return FakeArtifact()

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=FakeApi))


SPEC = "wandb-artifact://example-entity/lift_runs/lift-checkpoints:v0/teacher/nn/last.pth"


def test_artifact_file_is_downloaded_under_the_cache_root(tmp_path, monkeypatch):
    seen = {}
    _fake_wandb(monkeypatch, seen)
    path = resolve_checkpoint_spec(SPEC, str(tmp_path))
    target = tmp_path / "wandb_artifacts" / "by_identity" / "example-entity" / "lift_runs" / "lift-checkpoints" / "v1"
    assert seen["ref"] == "example-entity/lift_runs/lift-checkpoints:v0"
    # The download lands in a staging directory beside the version directory and is renamed into place.
    assert len(seen["roots"]) == 1 and seen["roots"][0].startswith(str(target.parent / "v1.partial-"))
    assert path == str(target / "teacher" / "nn" / "last.pth")
    assert pathlib.Path(path).read_bytes() == b"checkpoint-bytes"
    assert not list(tmp_path.rglob("*.partial-*"))


def test_a_published_version_is_reused_and_a_stale_staging_dir_does_not_block_it(tmp_path, monkeypatch):
    seen = {}
    _fake_wandb(monkeypatch, seen)
    stale = (
        tmp_path
        / "wandb_artifacts"
        / "by_identity" / "example-entity" / "lift_runs" / "lift-checkpoints"
        / f"v1.partial-{__import__('os').getpid()}"
    )
    stale.mkdir(parents=True)
    (stale / "junk").write_bytes(b"crashed rank")  # a staging directory a crashed rank left behind
    final = pathlib.Path(resolve_checkpoint_spec(SPEC, str(tmp_path)))
    resolve_checkpoint_spec(SPEC, str(tmp_path))
    assert len(seen["roots"]) == 1  # one download; the published directory is reused
    assert final.read_bytes() == b"checkpoint-bytes" and not (final.parent.parent.parent / "junk").exists()


def test_a_download_that_crashes_publishes_nothing_and_the_next_rank_downloads_again(tmp_path, monkeypatch):
    """A rank that dies mid-download leaves its truncated file only in its staging directory; the
    version directory appears by one rename after a whole download, so its presence is the
    completeness check and the next resolution downloads again instead of trusting the stub."""
    import os

    seen = {}
    _fake_wandb(monkeypatch, seen)
    artifact_cls = type(sys.modules["wandb"].Api().artifact("probe"))
    whole_download = artifact_cls.download

    def crashing_download(self, root):
        whole_download(self, root)
        (pathlib.Path(root) / "teacher" / "nn" / "last.pth").write_bytes(b"check")  # truncated
        raise OSError("connection reset mid-download")

    root = tmp_path / "wandb_artifacts" / "by_identity" / "example-entity" / "lift_runs" / "lift-checkpoints"
    monkeypatch.setattr(artifact_cls, "download", crashing_download)
    with pytest.raises(OSError, match="connection reset mid-download"):
        resolve_checkpoint_spec(SPEC, str(tmp_path))
    assert not (root / "v1").exists()  # nothing published, so nothing can be reused
    assert (root / f"v1.partial-{os.getpid()}" / "teacher" / "nn" / "last.pth").read_bytes() == b"check"
    monkeypatch.setattr(artifact_cls, "download", whole_download)
    final = pathlib.Path(resolve_checkpoint_spec(SPEC, str(tmp_path)))
    assert len(seen["roots"]) == 2 and final.read_bytes() == b"checkpoint-bytes"
    assert not list(root.glob("*.partial-*"))


def test_a_moving_alias_resolves_to_a_new_directory_and_keeps_the_old_one(tmp_path, monkeypatch):
    spec = "wandb-artifact://example-entity/lift_runs/teacher:latest/teacher/nn/last.pth"
    seen = {}
    _fake_wandb(monkeypatch, seen, payload=b"version-one", version="v1")
    first = pathlib.Path(resolve_checkpoint_spec(spec, str(tmp_path)))
    _fake_wandb(monkeypatch, seen, payload=b"version-two", version="v2")  # the alias moved
    second = pathlib.Path(resolve_checkpoint_spec(spec, str(tmp_path)))
    assert first != second and len(seen["roots"]) == 2
    assert first.read_bytes() == b"version-one"  # a job still reading v1 is not disturbed
    assert second.read_bytes() == b"version-two"


def test_the_same_artifact_name_in_two_projects_never_shares_a_directory(tmp_path, monkeypatch):
    seen = {}
    _fake_wandb(monkeypatch, seen, payload=b"project-a")
    a = pathlib.Path(
        resolve_checkpoint_spec("wandb-artifact://example-entity/lift_runs/bank:latest/teacher/nn/last.pth", str(tmp_path))
    )
    _fake_wandb(monkeypatch, seen, payload=b"project-b")  # same name, alias and version, another project
    b = pathlib.Path(
        resolve_checkpoint_spec("wandb-artifact://example-entity/other_runs/bank:latest/teacher/nn/last.pth", str(tmp_path))
    )
    assert a != b and a.read_bytes() == b"project-a" and b.read_bytes() == b"project-b"


def test_concurrent_ranks_download_once_and_never_read_a_partial_file(tmp_path, monkeypatch):
    import threading

    seen = {}
    _fake_wandb(monkeypatch, seen, delay=0.2)
    results = []

    def rank():
        p = resolve_checkpoint_spec(SPEC, str(tmp_path))
        results.append(pathlib.Path(p).read_bytes())

    threads = [threading.Thread(target=rank) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(seen["roots"]) == 1  # one download under the lock, seven reuses
    assert results == [b"checkpoint-bytes"] * 8


def test_git_setup_pulls_lfs_objects_after_every_checkout(tmp_path):
    cfg = ExperimentConfig(
        name="probe",
        tasks=["Task"],
        deps_root=str(tmp_path),
        deps=[Dep(path="repo_a", branch="develop"), Dep(path="repo_b", branch="main")],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    lines = _build_git_setup_script(cfg).splitlines()
    checkouts = [i for i, line in enumerate(lines) if line.startswith("git checkout -q -B")]
    assert len(checkouts) == 2
    for i in checkouts:
        assert lines[i + 1] == "git lfs pull"


def test_remote_specs_are_recognized_and_local_paths_are_not():
    assert is_remote_checkpoint_spec("wandb-artifact://example-entity/proj/ckpts:v0/nn/last.pth")
    assert not is_remote_checkpoint_spec("/models/last.pth")


@pytest.mark.parametrize('left,right', [
    ('example-entity/a_b/c', 'example-entity/a/b_c'),
    ('team_a/b/c', 'team/a_b/c'),
])
def test_artifact_identity_components_cannot_collide(tmp_path, monkeypatch, left, right):
    seen = {}
    _fake_wandb(monkeypatch, seen, payload=b'left!')
    first = pathlib.Path(resolve_checkpoint_spec(
        f'wandb-artifact://{left}:latest/teacher/nn/last.pth', str(tmp_path)))
    _fake_wandb(monkeypatch, seen, payload=b'right')
    second = pathlib.Path(resolve_checkpoint_spec(
        f'wandb-artifact://{right}:latest/teacher/nn/last.pth', str(tmp_path)))
    assert first != second
    assert first.read_bytes() == b'left!'
    assert second.read_bytes() == b'right'

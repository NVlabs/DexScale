# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale policy add`` records a checkpoint URI that dex-rl's
``resolve_checkpoint`` accepts, defaulting to the trained-out policy."""

from pathlib import Path

import pytest
import yaml

from dex_scale.cluster.commands import policy

_META = {
    "task": "Dextrah-KukaAllegro-Pose-Lift-Program",
    "metrics": {"Info/in_success_region": 0.53, "update": 29999},
    "at_iter": 29999,
    # Bucket scores peak at low difficulty; the top score must never pick the alias.
    "bests": {"adr13": 0.78, "adr50": 0.61},
}


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "policy_library"
    monkeypatch.setattr(policy, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(policy, "library_root", lambda: root)
    monkeypatch.setattr(policy, "_git_branch_commit", lambda: ("b", "c"))
    monkeypatch.setattr(policy, "_fetch_wandb_metadata", lambda *_: dict(_META))
    return root


def _entry(root):
    return yaml.safe_load((root / _META["task"] / "p.yaml").read_text())


def test_add_defaults_to_trained_out_checkpoint(library):
    assert policy.run_policy_add(name="p", wandb_run="https://wandb.ai/example-entity/dex_rl_async/runs/abc123") == 0
    entry = _entry(library)
    assert entry["checkpoint"] == "wandb:example-entity/dex_rl_async/abc123"
    assert entry["best"] == {"scores": _META["bests"]}


def test_add_best_group_selects_that_bucket(library):
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/dex_rl_async/abc123", best_group="adr50") == 0
    entry = _entry(library)
    assert entry["checkpoint"] == "wandb:example-entity/dex_rl_async/abc123#best:adr50"
    assert entry["best"]["picked"] == "adr50"


def test_add_rejects_unknown_best_group(library, capsys):
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/dex_rl_async/abc123", best_group="adr99") == 1
    assert "adr99" in capsys.readouterr().err
    assert not (library / _META["task"]).exists()


def test_add_rejects_alias_suffix_in_run_ref(library):
    with pytest.raises(ValueError, match="best_group"):
        policy.run_policy_add(name="p", wandb_run="wandb:example-entity/dex_rl_async/abc123:best_adr13")


def test_library_root_defaults_to_the_shared_cache_and_honours_the_env_var(monkeypatch, tmp_path):
    monkeypatch.delenv(policy.POLICY_LIBRARY_ENV, raising=False)
    assert policy.library_root() == Path("~/.cache/dex_scale/policy_library").expanduser()
    monkeypatch.setenv(policy.POLICY_LIBRARY_ENV, str(tmp_path / "lib"))
    assert policy.library_root() == tmp_path / "lib"


# --- ``--snapshot``: freeze the checkpoint as an immutable artifact named after the entry ----------------

import base64  # noqa: E402
import hashlib  # noqa: E402

import requests  # noqa: E402


class _RunFile:
    """The slice of a ``wandb.File`` the snapshot path reads: name, direct_url, size and base64 md5."""

    def __init__(self, name, data: bytes, *, md5=None, size=None):
        self.name, self.data = name, data
        self.direct_url = f"https://files.test/{name}"
        self.md5 = base64.b64encode(hashlib.md5(data).digest()).decode() if md5 is None else md5
        self.size = len(data) if size is None else size


def _fake_download(f, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(f.data)
    return {"md5": hashlib.md5(f.data).hexdigest(), "size": len(f.data)}


def test_hex_md5_accepts_wandb_base64_and_bare_hex():
    raw = hashlib.md5(b"x").digest()
    assert policy._hex_md5(base64.b64encode(raw).decode()) == raw.hex()
    assert policy._hex_md5(raw.hex()) == raw.hex()
    assert policy._hex_md5(None) is None


def test_pick_checkpoint_file_latest_by_default_and_bucket_on_request():
    names = ["nn/best_adr13_x.pth", "nn/latest_x.pth", "nn/best_adr50_x.pth", "configs/dex_rl_exp.yaml"]
    assert policy._pick_checkpoint_file(names, None) == "nn/latest_x.pth"
    assert policy._pick_checkpoint_file(names, "adr50") == "nn/best_adr50_x.pth"
    with pytest.raises(FileNotFoundError, match="best_adr99_"):
        policy._pick_checkpoint_file(names, "adr99")


def test_pick_exact_checkpoint_without_alias_or_prefix_matching():
    names = ["nn/latest_x.pth", "nn/best_adr50.pth", "archive/best_adr50.pth"]
    assert policy._pick_checkpoint_file(names, None, checkpoint_file="nn/best_adr50.pth") == "nn/best_adr50.pth"
    assert policy._pick_checkpoint_file(names[:2], None, checkpoint_file="best_adr50.pth") == "nn/best_adr50.pth"
    with pytest.raises(ValueError, match="ambiguous"):
        policy._pick_checkpoint_file(names, None, checkpoint_file="best_adr50.pth")
    with pytest.raises(FileNotFoundError, match="missing.pth"):
        policy._pick_checkpoint_file(names, None, checkpoint_file="missing.pth")
    with pytest.raises(ValueError, match="best_group"):
        policy._pick_checkpoint_file(names, "adr50", checkpoint_file="nn/best_adr50.pth")


@pytest.mark.parametrize("filename", ["../x.pth", "/nn/x.pth", "nn/../x.pth", "configs/dex_rl_exp.yaml"])
def test_pick_exact_checkpoint_rejects_invalid_paths(filename):
    with pytest.raises(ValueError, match="relative.*pth"):
        policy._pick_checkpoint_file([filename], None, checkpoint_file=filename)


def test_exact_file_requires_snapshot_before_wandb_lookup(library, monkeypatch, capsys):
    monkeypatch.setattr(policy, "_fetch_wandb_metadata", lambda *_: pytest.fail("contacted W&B"))
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/p/r", checkpoint_file="best_adr50.pth") == 1
    assert "--snapshot" in capsys.readouterr().err


def test_policy_cli_forwards_exact_file_and_refuses_conflicting_selector(monkeypatch):
    from dex_scale.cli import main

    calls = []
    monkeypatch.setattr(policy, "run_policy_add", lambda **kwargs: calls.append(kwargs) or 0)
    args = ["policy", "add", "p", "--wandb_run", "wandb:example-entity/p/r", "--snapshot", "--file", "best_adr50.pth"]
    with pytest.raises(SystemExit) as result:
        main(args)
    assert result.value.code == 0
    assert calls[0]["checkpoint_file"] == "best_adr50.pth"
    with pytest.raises(SystemExit) as result:
        main([*args, "--best_group", "adr50"])
    assert result.value.code == 2
    assert len(calls) == 1


def test_stage_exact_checkpoint_keeps_sidecars_with_frozen_bytes(tmp_path):
    names = ("checkpoints/best_adr50.pth", "nn/latest_x.pth", "configs/dex_rl_exp.yaml", "dex_scale_launch_config.yaml")
    files = {name: _RunFile(name, name.encode()) for name in names}
    rel, staged, _, source = policy._stage_snapshot(
        files, tmp_path, None, checkpoint_file="checkpoints/best_adr50.pth", download=_fake_download
    )
    assert source == "checkpoints/best_adr50.pth"
    assert rel == "nn/best_adr50.pth"
    assert staged[rel].read_bytes() == b"checkpoints/best_adr50.pth"
    assert set(staged) == {rel, "configs/dex_rl_exp.yaml", "dex_scale_launch_config.yaml"}


class _Response:
    def __init__(self, data):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for i in range(0, len(self._data), chunk_size):
            yield self._data[i : i + chunk_size]


def test_download_run_file_streams_and_verifies_size_and_md5(monkeypatch, tmp_path):
    data = b"weights" * 1000
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Response(data))
    f = _RunFile("nn/latest_x.pth", data)
    assert policy._download_run_file(f, tmp_path / "nn" / "latest_x.pth") == {
        "md5": hashlib.md5(data).hexdigest(),
        "size": len(data),
    }
    assert (tmp_path / "nn" / "latest_x.pth").read_bytes() == data
    # W&B reports more bytes than arrived: the truncated download the plain client once returned silently.
    with pytest.raises(RuntimeError, match="bytes"):
        policy._download_run_file(_RunFile("nn/latest_x.pth", data, size=len(data) + 1), tmp_path / "t.pth")
    other = base64.b64encode(hashlib.md5(b"other").digest()).decode()
    with pytest.raises(RuntimeError, match="md5"):
        policy._download_run_file(_RunFile("nn/latest_x.pth", data, md5=other), tmp_path / "c.pth")


def test_stage_snapshot_mirrors_a_run_directory(tmp_path):
    names = (
        "nn/latest_x.pth",
        "nn/best_adr13_x.pth",
        "configs/dex_rl_exp.yaml",
        "dex_scale_launch_config.yaml",
        "media/a.mp4",
    )
    files = {n: _RunFile(n, n.encode()) for n in names}
    rel, staged, checks, source = policy._stage_snapshot(files, tmp_path, None, download=_fake_download)
    assert source == "nn/latest_x.pth"
    assert rel == "nn/latest_x.pth"
    assert set(staged) == {"nn/latest_x.pth", "configs/dex_rl_exp.yaml", "dex_scale_launch_config.yaml"}
    assert all(p.is_file() and p == tmp_path / k for k, p in staged.items())
    assert checks == {"md5": hashlib.md5(b"nn/latest_x.pth").hexdigest(), "size": len(b"nn/latest_x.pth")}


def test_stage_snapshot_without_sidecars_freezes_the_checkpoint_alone(tmp_path):
    files = {"nn/best_adr50_x.pth": _RunFile("nn/best_adr50_x.pth", b"w")}
    rel, staged, _, source = policy._stage_snapshot(files, tmp_path, "adr50", download=_fake_download)
    assert source == rel == "nn/best_adr50_x.pth" and list(staged) == [rel]


def test_add_snapshot_points_the_entry_at_the_frozen_artifact(library, monkeypatch):
    calls = {}

    def fake_snapshot(entity, project, run_id, *, name, best_group, checkpoint_file=None, workdir=None):
        calls.update(entity=entity, project=project, run_id=run_id, name=name, best_group=best_group)
        rec = {
            "artifact": f"{entity}/{project}/{name}:v3",
            "file": "nn/best_adr50_x.pth",
            "md5": "ab" * 16,
            "size": 7,
            "update": 29950,
            "sidecars": ["configs/dex_rl_exp.yaml"],
        }
        return f"wandb-artifact://{entity}/{project}/{name}:v3/nn/best_adr50_x.pth", rec

    monkeypatch.setattr(policy, "snapshot_checkpoint", fake_snapshot)
    assert (
        policy.run_policy_add(name="p", wandb_run="wandb:example-entity/dex_rl_async/abc123", best_group="adr50", snapshot=True)
        == 0
    )
    entry = _entry(library)
    assert calls == {
        "entity": "example-entity",
        "project": "dex_rl_async",
        "run_id": "abc123",
        "name": "p",
        "best_group": "adr50",
    }
    assert entry["checkpoint"] == "wandb-artifact://example-entity/dex_rl_async/p:v3/nn/best_adr50_x.pth"
    assert entry["source_run"] == "wandb:example-entity/dex_rl_async/abc123#best:adr50"
    assert entry["snapshot"]["md5"] == "ab" * 16 and entry["snapshot"]["artifact"] == "example-entity/dex_rl_async/p:v3"
    assert entry["at_iter"] == 29950  # the frozen file's own counter, not the summary row
    assert entry["best"]["picked"] == "adr50"
    assert entry["metrics"] == {"Best/adr50": 0.61}
    assert entry["config"] == "wandb-artifact://example-entity/dex_rl_async/p:v3/configs/dex_rl_exp.yaml"


@pytest.mark.parametrize("update", [12, None])
def test_add_exact_snapshot_uses_the_selected_file(library, monkeypatch, update):
    def snapshot(*args, checkpoint_file, **kwargs):
        assert checkpoint_file == "nn/best_adr50.pth"
        return "wandb-artifact://example-entity/p/frozen:v1/nn/best_adr50.pth", {
            "artifact": "example-entity/p/frozen:v1",
            "file": "nn/best_adr50.pth",
            "md5": "ab" * 16,
            "size": 42,
            "update": update,
            "sidecars": [],
        }

    monkeypatch.setattr(policy, "snapshot_checkpoint", snapshot)
    assert (
        policy.run_policy_add(
            name="p", wandb_run="wandb:example-entity/p/r", snapshot=True, checkpoint_file="nn/best_adr50.pth"
        )
        == 0
    )
    entry = _entry(library)
    assert entry["checkpoint"].endswith(":v1/nn/best_adr50.pth")
    assert entry["at_iter"] == update
    assert entry["metrics"] == {}
    assert "best" not in entry
    assert "config" not in entry  # Never point a frozen checkpoint at a changing run config.


def test_add_snapshot_runs_after_the_exists_check(library, monkeypatch):
    (library / _META["task"]).mkdir(parents=True)
    (library / _META["task"] / "p.yaml").write_text("name: p\n")
    monkeypatch.setattr(
        policy, "snapshot_checkpoint", lambda *a, **k: pytest.fail("froze a checkpoint for a refused entry")
    )
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/dex_rl_async/abc123", snapshot=True) == 1


def test_add_without_snapshot_records_no_snapshot_fields(library):
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/dex_rl_async/abc123") == 0
    entry = _entry(library)
    assert "snapshot" not in entry and "source_run" not in entry


def test_checkpoint_update_uses_safe_loading(tmp_path, monkeypatch):
    import torch

    calls = []

    def load(path, **kwargs):
        calls.append(kwargs)
        return {"update": 42}

    monkeypatch.setattr(torch, "load", load)
    assert policy._checkpoint_update(tmp_path / "checkpoint.pth") == 42
    assert calls == [{"map_location": "cpu", "weights_only": True}]


@pytest.mark.parametrize("failure", [None, "stage", "publish"])
@pytest.mark.parametrize("owned", [True, False])
def test_snapshot_cleans_owned_staging_directory(tmp_path, monkeypatch, failure, owned):
    from types import SimpleNamespace

    import wandb

    paths = []
    workdir = None if owned else tmp_path / "caller-staging"
    if workdir is not None:
        workdir.mkdir()
    monkeypatch.setattr(policy.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        wandb, "Api", lambda: SimpleNamespace(run=lambda _: SimpleNamespace(name="run", files=lambda: []))
    )

    def stage(files, workdir, best_group, *, checkpoint_file=None):
        paths.append(workdir)
        (workdir / "checkpoint.pth").write_bytes(b"checkpoint")
        if failure == "stage":
            raise RuntimeError("stage failed")
        return (
            "checkpoint.pth",
            {"checkpoint.pth": workdir / "checkpoint.pth"},
            {"md5": "digest", "size": 10},
            "archive/checkpoint.pth",
        )

    def publish(*args):
        assert paths[0].exists()
        if failure == "publish":
            raise RuntimeError("publish failed")
        return "v0"

    monkeypatch.setattr(policy, "_stage_snapshot", stage)
    monkeypatch.setattr(policy, "_checkpoint_update", lambda _: 42)
    monkeypatch.setattr(policy, "_publish_snapshot", publish)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            policy.snapshot_checkpoint("entity", "project", "run", name="bank", best_group=None, workdir=workdir)
    else:
        spec, record = policy.snapshot_checkpoint(
            "entity", "project", "run", name="bank", best_group=None, workdir=workdir
        )
        assert record["update"] == 42
    assert paths and paths[0].exists() is not owned


def test_snapshot_preserves_original_archive_source_and_selected_file(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import wandb

    name = "archive/selected.pth"
    file = _RunFile(name, b"weights")
    monkeypatch.setattr(
        wandb, "Api", lambda: SimpleNamespace(run=lambda _: SimpleNamespace(name="run", files=lambda: [file]))
    )
    monkeypatch.setattr(requests, "get", lambda url, **kw: _Response(b"weights"))
    monkeypatch.setattr(policy, "_checkpoint_update", lambda _: 42)
    metadata = []
    monkeypatch.setattr(policy, "_publish_snapshot", lambda e, p, n, staged, info: metadata.append(info) or "v1")
    spec, record = policy.snapshot_checkpoint(
        "e", "p", "r", name="bank", best_group=None, checkpoint_file=name, workdir=tmp_path
    )
    assert spec.endswith("/nn/selected.pth")
    assert metadata[0]["source_file"] == record["source_file"] == name


@pytest.mark.parametrize(("group", "score"), [("adr13", 0.78), ("adr50", 0.61)])
def test_best_group_records_selected_score_without_loading_weights(library, monkeypatch, capsys, group, score):
    import wandb

    monkeypatch.setattr(wandb, "Api", lambda: pytest.fail("extra W&B lookup to download checkpoint"))
    monkeypatch.setattr(policy, "_download_run_file", lambda *_: pytest.fail("downloaded weights for metadata"))
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/p/r", best_group=group) == 0
    assert "iter unknown" in capsys.readouterr().out
    entry = _entry(library)
    assert entry["at_iter"] is None  # stable best filenames carry no update counter
    assert entry["metrics"] == {f"Best/{group}": score}
    assert entry["run_summary"] == _META["metrics"]
    assert policy.run_policy_list() == 0
    headline = capsys.readouterr().out
    assert f"{group}={score}" in headline
    assert "None" not in headline
    assert "CAP" not in headline
    assert "0.53" not in headline


def test_missing_run_is_a_short_cli_error(library, monkeypatch, capsys):
    from wandb.errors import CommError

    def missing(*args):
        raise CommError("Could not find run example-entity/p/missing")

    monkeypatch.setattr(policy, "_fetch_wandb_metadata", missing)
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/p/missing") == 1
    output = capsys.readouterr()
    assert "Could not find run" in output.err
    assert "example-entity/p/missing" in output.err
    assert "Traceback" not in output.err
    assert not library.exists()


@pytest.mark.parametrize("missing", [False, True])
def test_policy_add_supports_sdk_without_run_not_found_class(
    library: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], missing: bool
) -> None:
    import wandb.apis.public.runs as runs

    monkeypatch.delattr(runs, "RunNotFoundError", raising=False)
    if missing:

        def lookup(*args: str) -> None:
            raise ValueError("Could not find run example-entity/p/missing")

        monkeypatch.setattr(policy, "_fetch_wandb_metadata", lookup)
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/p/missing") == int(missing)
    output = capsys.readouterr()
    if missing:
        assert "Could not find run example-entity/p/missing" in output.err
        assert not library.exists()
    else:
        assert _entry(library)["at_iter"] == _META["at_iter"]


def test_sdk_run_not_found_is_a_short_cli_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    import wandb
    from wandb.apis.public.runs import Run

    # Exercise the installed SDK's actual missing-run response, not a CommError fake.
    client = SimpleNamespace(
        execute=lambda *args, **kwargs: {"project": None, "RunType": {"fields": []}},
        app_url="https://wandb.ai",
    )
    if hasattr(Run, "_exec"):
        monkeypatch.setattr(Run, "_exec", client.execute)
    monkeypatch.setattr(wandb, "Api", lambda: SimpleNamespace(run=lambda _: Run(client, "example-entity", "p", "missing")))
    root = tmp_path / "library"
    monkeypatch.setattr(policy, "library_root", lambda: root)
    assert policy.run_policy_add(name="p", wandb_run="wandb:example-entity/p/missing") == 1
    output = capsys.readouterr()
    assert "Could not read W&B run example-entity/p/missing" in output.err
    assert "Could not find run" in output.err
    assert "Traceback" not in output.err
    assert not root.exists()


def test_unrelated_value_error_is_not_hidden(library, monkeypatch):
    def invalid_metadata(*args):
        raise ValueError("invalid summary metadata")

    monkeypatch.setattr(policy, "_fetch_wandb_metadata", invalid_metadata)
    with pytest.raises(ValueError, match="invalid summary metadata"):
        policy.run_policy_add(name="p", wandb_run="wandb:example-entity/p/r")

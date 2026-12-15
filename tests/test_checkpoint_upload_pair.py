from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from dex_scale.utils import wandb_utils


def test_latest_upload_keeps_matching_metadata(tmp_path, monkeypatch):
    nn = tmp_path / "run" / "nn"
    nn.mkdir(parents=True)
    (nn / "last_run.pth").write_bytes(b"weights")
    (nn / "last_run_meta.pkl").write_bytes(b"metadata")
    remote = tmp_path / "wandb"
    uploaded = {}

    def save(path, **kwargs):
        uploaded[Path(path).name] = Path(path).read_bytes()

    monkeypatch.setattr(wandb_utils, "wandb", SimpleNamespace(run=SimpleNamespace(dir=str(remote)), save=save))
    wandb_utils.upload_checkpoint(str(tmp_path), "run")
    assert uploaded == {"latest.pth": b"weights", "latest_meta.pkl": b"metadata"}


def test_missing_metadata_never_pairs_new_weights_with_old_sidecar(tmp_path, monkeypatch):
    nn = tmp_path / "run" / "nn"
    nn.mkdir(parents=True)
    (nn / "last_run.pth").write_bytes(b"new weights")
    remote = tmp_path / "wandb" / "checkpoints"
    remote.mkdir(parents=True)
    (remote / "latest.pth").write_bytes(b"old weights")
    (remote / "latest_meta.pkl").write_bytes(b"old metadata")
    save = Mock()
    monkeypatch.setattr(wandb_utils, "wandb", SimpleNamespace(run=SimpleNamespace(dir=str(remote.parent)), save=save))
    wandb_utils.upload_checkpoint(str(tmp_path), "run")
    save.assert_not_called()
    assert (remote / "latest.pth").read_bytes() == b"old weights"

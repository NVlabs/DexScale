"""Frozen policies retain the provenance of the selected checkpoint."""

from types import SimpleNamespace

from dex_scale.cluster.commands import policy


def test_snapshot_keeps_selected_checkpoint_launch_attachment(tmp_path):
    names = ("nn/latest_x.pth", "nn/latest_x_dex_scale_launch_config.yaml", "dex_scale_launch_config.yaml")
    files = {name: SimpleNamespace(name=name) for name in names}

    def download(source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(source.name)
        return {"size": len(source.name), "md5": "test"}

    staged = policy._stage_snapshot(files, tmp_path, None, download=download)[1]
    assert staged[names[1]].read_text() == names[1]


def test_snapshot_refuses_old_checkpoint_with_only_newer_provenance(tmp_path):
    import pytest

    from dex_scale.cluster.commands.policy import _stage_snapshot
    from dex_scale.utils.revision_pins import LAUNCH_CONFIG

    files = {name: object() for name in ["nn/latest_old.pth", "nn/best_new_" + LAUNCH_CONFIG, LAUNCH_CONFIG]}
    with pytest.raises(RuntimeError, match="predates per-checkpoint provenance"):
        _stage_snapshot(files, tmp_path, None, download=lambda *_: {})

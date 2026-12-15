"""Environment cache sweeps must leave simulator-owned camera outputs alive."""

from dex_scale.utils import isaaclab_cleanup
from dex_scale.utils.sim_lifecycle import clear_process_caches


def test_live_runtime_cleanup_never_sweeps_asset_storage(monkeypatch):
    def asset_sweep():
        raise AssertionError("a global sweep would invalidate retained simulation resources")

    for name in ("_purge_camera_buffers", "_purge_isaaclab_singletons",
                 "_purge_replicator_annotator_cache", "_teardown_fabrics_sim"):
        monkeypatch.setattr(isaaclab_cleanup, name, asset_sweep)
    monkeypatch.setattr(isaaclab_cleanup, "purge_omni_stat_cache", lambda: None)
    clear_process_caches()


def test_camera_sweep_preserves_owned_sensor_and_data(monkeypatch):
    camera_type = type("Camera", (), {"__module__": "isaaclab.sensors.camera.camera"})
    data_type = type("CameraData", (), {"__module__": "isaaclab.sensors.camera.camera_data"})
    owned, released = camera_type(), camera_type()
    owned._data, released._data = data_type(), data_type()
    owned._data.output = {"rgb": object()}
    released._data.output = {"rgb": object()}
    objects = [owned, owned._data, released, released._data]
    monkeypatch.setattr(isaaclab_cleanup.gc, "get_objects", lambda: objects)

    assert isaaclab_cleanup._purge_camera_buffers(exclude_ids={id(owned), id(owned._data)}) == 1
    assert owned._data.output and released._data.output == {}
    assert isaaclab_cleanup._purge_camera_buffers() == 1
    assert owned._data.output == {}

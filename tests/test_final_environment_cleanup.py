"""A normally completed learner drains before the orchestrator sends final stop."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.utils import EnvInfoSharing


@pytest.mark.parametrize("drained", [True, False])
def test_final_stop_cleans_only_the_already_drained_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drained: bool,
) -> None:
    session = LearnerSession("finished", directory=tmp_path)
    generation = session.begin(launch_id="launch")
    session.publish_ready(generation)
    if drained:
        session.invalidate(generation)
        session.finish(generation)
    info = tmp_path / "finished_env_info.json"
    info.write_text("{}")
    info.with_suffix(".writers.json").write_text("{}")
    info.with_suffix(".writers.lock").touch()
    monkeypatch.setattr(EnvInfoSharing, "_get_info_path", lambda name: info)
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", lambda name: session)
    manager = LearnerManager.__new__(LearnerManager)
    manager.buffer_name = "finished"
    manager.process = SimpleNamespace(pid=100)
    manager._launch_id = "launch"
    try:
        assert manager.request_experiment_stop()
        assert session.read().state == "stopped"
        assert info.exists() is not drained
        assert info.with_suffix(".writers.json").exists() is not drained
        assert info.with_suffix(".writers.lock").exists()
    finally:
        session.release_owner()


def test_metadata_cleanup_failure_does_not_prevent_final_stop(tmp_path, monkeypatch, capsys):
    session = LearnerSession("finished", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation)
    session.invalidate(generation)
    session.finish(generation)

    def fail_cleanup(name):
        raise OSError("metadata directory unavailable")

    monkeypatch.setattr(EnvInfoSharing, "cleanup", fail_cleanup)
    try:
        assert session.stop(expected_generation=generation, env_info_name="finished")
        assert session.read().state == "stopped"
        assert "metadata directory unavailable" in capsys.readouterr().out
    finally:
        session.release_owner()

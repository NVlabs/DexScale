"""Launch acceptance is distinct from the first completed learner update."""

from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import launch
from dex_scale.lifecycle.learner_session import LearnerSession


def test_startup_progress_requires_every_shard_and_does_not_survive_replacement(tmp_path):
    session = LearnerSession('job', directory=tmp_path)
    generation = session.begin(owner_count=2)
    try:
        session.publish_ready(generation)
        session.mark_training_started(generation, shard=1, launch_id="launch")
        assert session.read().trained_shards == {1: "launch"}
        session.mark_training_started(generation, shard=0, launch_id="launch")
        assert session.read().trained_shards == {0: "launch", 1: "launch"}
        original = session.path.read_bytes()
        session.mark_training_started(generation, shard=0, launch_id="launch")
        assert session.path.read_bytes() == original
        with pytest.raises(RuntimeError, match='generation'):
            session.mark_training_started('stale', shard=0, launch_id="launch")
        session.invalidate(generation)
        session.finish(generation, rank=0)
        session.finish(generation, rank=1)
        session.release_owner()
        session.begin()
        assert session.read().trained_shards == {}
    finally:
        session.release_owner()


def test_started_requires_progress_not_just_a_ready_buffer(monkeypatch):
    client = Mock()
    client.startup_status.side_effect = [
        {'state': 'starting'}, {'state': 'starting'}, {'state': 'training'},
    ]
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *args, **kwargs: client)
    assert launch._wait_for_startup([('pod', 'job')], timeout=10, poll_interval=0) == 0
    assert client.startup_status.call_count == 3


def test_failed_first_update_returns_failure_and_original_error(monkeypatch, capsys):
    client = Mock()
    client.startup_status.return_value = {'state': 'failed', 'error': 'unknown env token'}
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *args, **kwargs: client)
    assert launch._wait_for_startup([('pod', 'job')], timeout=10, poll_interval=0) == 1
    assert 'unknown env token' in capsys.readouterr().out


def test_transient_startup_transport_error_does_not_resubmit(monkeypatch):
    client = Mock()
    client.startup_status.side_effect = [DexScaleClientError('gateway', 'pod', 503), {'state': 'training'}]
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *args, **kwargs: client)
    assert launch._wait_for_startup([('pod', 'job')], timeout=10, poll_interval=0) == 0
    client.run_script.assert_not_called()


def test_startup_timeout_does_not_stop_an_unknown_job(monkeypatch, capsys):
    client = Mock()
    client.startup_status.return_value = {'state': 'starting'}
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *args, **kwargs: client)
    assert launch._wait_for_startup([('pod', 'job')], timeout=0, poll_interval=0) == launch.STARTUP_UNCONFIRMED
    client.stop_script.assert_not_called()
    assert 'not cancelled' in capsys.readouterr().out


def test_every_node_must_complete_its_first_update(monkeypatch):
    clients = {'a': Mock(), 'b': Mock()}
    clients['a'].startup_status.return_value = {'state': 'training'}
    clients['b'].startup_status.side_effect = [{'state': 'starting'}, {'state': 'training'}]
    monkeypatch.setattr(launch, 'DexScaleClient', lambda server, **kwargs: clients[server])
    assert launch._wait_for_startup([('a', 'job_rank0'), ('b', 'job_rank1')], 10, poll_interval=0) == 0
    assert clients['a'].startup_status.call_count == 1
    assert clients['b'].startup_status.call_count == 2


def test_update_confirmation_writes_once_without_a_collective():
    from dex_scale.learners.base import Learner

    learner = Mock()
    learner.mark_training_started = lambda: Learner.mark_training_started(learner)
    learner._training_start_reported = False
    learner._session = Mock()
    learner._connection_generation = 'allocation'
    learner.config = {'shard_layout': {'index': 7}, 'learner_launch_id': 'launch'}
    learner.local_rank = 0
    learner.mark_training_started()
    learner.mark_training_started()
    learner._session.mark_training_started.assert_called_once_with('allocation', shard=7, launch_id='launch')


def test_short_job_peer_can_acknowledge_during_owner_drain(tmp_path):
    session = LearnerSession('short', directory=tmp_path)
    generation = session.begin(owner_count=2)
    try:
        session.publish_ready(generation)
        session.mark_training_started(generation, shard=0, launch_id="launch")
        session.invalidate(generation)
        session.finish(generation, rank=0)
        session.mark_training_started(generation, shard=1, launch_id="launch")
        session.finish(generation, rank=1)
        assert session.read().trained_shards == {0: "launch", 1: "launch"}
        assert session.read().state == 'waiting'
    finally:
        session.release_owner()


@pytest.mark.parametrize('submit_only,wait', [(False, False), (True, False), (False, True)])
def test_classic_launch_confirms_before_success_or_waiting_for_completion(monkeypatch, submit_only, wait):
    from dex_scale.cluster.config import ExperimentConfig, NodeConfig

    config = ExperimentConfig(name='test', tasks=['Ant'], learner='dex_rl', rollout='dex_rl',
                              per_node=NodeConfig(rollout_gpus=['cuda:0'], learner_gpus=['cuda:1'],
                                                  envs_per_rollout=16, replay_buffer={'capacity_slots': 16}))
    client = Mock()
    client.run_script.return_value = {'name': 'accepted'}
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *a, **kw: client)
    monkeypatch.setattr(launch, '_validate_gpus', lambda *a: True)
    calls = []
    monkeypatch.setattr(launch, '_wait_for_startup', lambda *a: calls.append('startup') or 0)
    monkeypatch.setattr(launch, '_wait_for_scripts', lambda *a: calls.append('completion') or 0)
    assert launch.run_launch(config, ['pod'], skip_setup=True, submit_only=submit_only, wait=wait) == 0
    assert calls == ([] if submit_only else ['startup']) + (['completion'] if wait else [])


def test_submit_only_conflicts_with_full_run_wait_before_submission():
    with pytest.raises(ValueError, match='mutually exclusive'):
        launch.run_launch(None, [], submit_only=True, wait=True)


def test_node_status_probes_run_concurrently(monkeypatch):
    import threading

    rendezvous = threading.Barrier(3, timeout=3)

    def status(name):
        rendezvous.wait()
        return {'state': 'training'}

    client = Mock()
    client.startup_status.side_effect = status
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *a, **kw: client)
    assert launch._wait_for_startup([(f'pod-{i}', 'job') for i in range(3)], 10, 0) == 0


@pytest.mark.parametrize("server_launch", [False, True])
@pytest.mark.parametrize("state", ["starting", "failed", "unavailable", "invalid"])
@pytest.mark.parametrize("wait", [False, True])
def test_launch_wait_shutdown_preserves_unconfirmed_jobs(monkeypatch, server_launch, state, wait):
    from dex_scale.cluster.commands import server_launch as server_command
    from dex_scale.cluster.config import ExperimentConfig, NodeConfig

    config = ExperimentConfig(
        name="test", tasks=["Ant"], learner="dex_rl", rollout="dex_rl", startup_timeout=0.01,
        per_node=NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                            envs_per_rollout=16, replay_buffer={"capacity_slots": 16}),
    )
    client = Mock()
    client.run_script.return_value = {"name": "accepted"}
    client.launch_experiment.side_effect = lambda payload, **kw: {
        "state": "submitted", "process": {"name": payload["script_name"]}, "timings_s": {},
    }
    client.startup_status.return_value = {"state": state, "error": "startup failed"}
    if state == "unavailable":
        client.startup_status.side_effect = DexScaleClientError("not found", "pod", 404)
    monkeypatch.setattr(launch, "DexScaleClient", lambda *a, **kw: client)
    monkeypatch.setattr(server_command, "DexScaleClient", lambda *a, **kw: client)
    monkeypatch.setattr(launch, "_validate_gpus", lambda *a: True)
    shutdown = Mock()
    def finish(launched):
        shutdown.assert_not_called()
        assert len(launched) == 1
        return 0

    completion = Mock(side_effect=finish)
    for module in (launch, server_command):
        monkeypatch.setattr(module, "_shutdown_pools", shutdown)
        monkeypatch.setattr(module, "_wait_for_scripts", completion)
    code = launch.run_launch(config, ["pod"], skip_setup=True, wait=wait,
                             shutdown_on_exit=True, server_launch=server_launch)
    if state == "failed":
        assert code == 1
        completion.assert_not_called()
    elif wait:
        assert code == 0
        completion.assert_called_once()
    else:
        assert code == launch.STARTUP_UNCONFIRMED
        completion.assert_not_called()
    if wait:
        shutdown.assert_called_once_with(["pod"])
    else:
        shutdown.assert_not_called()
    client.kill_script.assert_not_called()

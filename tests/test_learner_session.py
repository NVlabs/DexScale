"""A learner allocation can be replaced without stopping its rollout scripts."""

import threading

import pytest

from dex_scale.lifecycle.learner_session import ExperimentStopped, LearnerSession


def test_new_allocation_has_new_identity_and_old_cleanup_cannot_hide_it(tmp_path):
    session = LearnerSession("run", directory=tmp_path)
    first = session.begin()
    session.publish_ready(first)
    with session.attach() as endpoint:
        assert endpoint.generation == first
    session.invalidate(first)
    with session.attach() as endpoint:
        assert endpoint is None
    session.finish(first)
    session.release_owner()
    second = session.begin()
    assert second != first
    session.publish_ready(second)
    session.invalidate(first)
    assert session.read().generation == second
    assert session.read().state == "ready"
    with session.attach(after=second) as endpoint:
        assert endpoint is None
    session.invalidate(second)
    session.finish(second)
    session.release_owner()


def test_shutdown_waits_for_attachment_registration(tmp_path):
    owner = LearnerSession("run", directory=tmp_path)
    client = LearnerSession("run", directory=tmp_path)
    generation = owner.begin()
    owner.publish_ready(generation)
    started, finished = threading.Event(), threading.Event()

    def shutdown():
        started.set()
        owner.invalidate(generation)
        finished.set()

    with client.attach() as endpoint:
        assert endpoint.generation == generation
        thread = threading.Thread(target=shutdown)
        thread.start()
        assert started.wait(1)
        assert not finished.wait(0.05), "owner must not drain before attach registers its clients"
    thread.join(2)
    assert finished.is_set()
    assert owner.read().state == "draining"
    owner.finish(generation)
    owner.release_owner()


def test_final_stop_is_sticky_and_wakes_disconnected_rollouts(tmp_path):
    session = LearnerSession("run", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation)
    session.stop()
    session.invalidate(generation)
    session.finish(generation)
    assert session.read().state == "stopped"
    with pytest.raises(ExperimentStopped):
        with session.attach():
            pass
    session.release_owner()
    session.reset()
    assert session.read() is None


def test_second_owner_and_reset_are_refused_before_any_storage_cleanup(tmp_path):
    owner = LearnerSession("run", directory=tmp_path)
    contender = LearnerSession("run", directory=tmp_path)
    generation = owner.begin()
    try:
        with pytest.raises(RuntimeError, match="live learner"):
            contender.begin()
        with pytest.raises(RuntimeError, match="live learner"):
            contender.reset()
        assert owner.read().generation == generation
    finally:
        owner.release_owner()


@pytest.mark.parametrize("state", ["starting", "ready", "draining"])
def test_missing_owner_does_not_prove_its_clients_released_ipc(tmp_path, state):
    owner = LearnerSession("run", directory=tmp_path)
    generation = owner.begin()
    if state != "starting":
        owner.publish_ready(generation)
    if state == "draining":
        owner.invalidate(generation)
    owner.release_owner()  # Simulate process exit without a successful drain.
    replacement = LearnerSession("run", directory=tmp_path)
    with pytest.raises(RuntimeError, match="drain"):
        replacement.begin()
    assert replacement.read().generation == generation
    replacement.reset()  # A separate experiment explicitly resets discovery.
    replacement.begin()
    replacement.release_owner()


@pytest.mark.parametrize("finish_order", [(0, 1), (1, 0)])
def test_multirank_session_waits_for_every_local_owner(tmp_path, finish_order):
    owner = LearnerSession("run", directory=tmp_path)
    secondary = LearnerSession("run", directory=tmp_path)
    generation = owner.begin(owner_count=2)
    owner.publish_ready(generation)
    owner.invalidate(generation)
    secondary.finish(generation, rank=finish_order[0])
    owner.release_owner()
    assert owner.read().state == "draining"
    assert owner.read().drained_ranks == (finish_order[0],)
    with pytest.raises(RuntimeError, match="drain"):
        LearnerSession("run", directory=tmp_path).begin(owner_count=2)
    secondary.finish(generation, rank=finish_order[1])
    assert owner.read().state == "waiting"
    assert owner.read().drained_ranks == (0, 1)
    secondary.finish(generation, rank=finish_order[1])  # Repeated acknowledgements are harmless.
    assert owner.read().state == "waiting"


def test_concurrent_local_owner_acknowledgements_are_not_lost(tmp_path):
    owner = LearnerSession("run", directory=tmp_path)
    generation = owner.begin(owner_count=4)
    owner.invalidate(generation)
    threads = [
        threading.Thread(target=LearnerSession("run", directory=tmp_path).finish,
                         args=(generation,), kwargs={"rank": rank})
        for rank in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()
    assert owner.read().state == "waiting"
    assert owner.read().drained_ranks == (0, 1, 2, 3)
    owner.release_owner()


def test_invalid_owner_count_or_rank_is_rejected(tmp_path):
    owner = LearnerSession("run", directory=tmp_path)
    with pytest.raises(ValueError, match="owner_count"):
        owner.begin(owner_count=0)
    generation = owner.begin(owner_count=2)
    owner.invalidate(generation)
    with pytest.raises(ValueError, match="rank"):
        owner.finish(generation, rank=2)
    assert owner.read().state == "draining"
    assert owner.read().drained_ranks == ()
    owner.release_owner()


def test_iteration_stop_request_is_generation_scoped_without_releasing_payload(tmp_path):
    owner = LearnerSession("run", directory=tmp_path)
    generation = owner.begin()
    owner.publish_ready(generation)
    assert not owner.request_stop(expected_generation="previous")
    assert not owner.read().stop_requested
    assert owner.request_stop(expected_generation=generation)
    assert owner.read().stop_requested
    assert owner.read().state == "ready"
    owner.invalidate(generation)
    owner.finish(generation)
    owner.release_owner()

"""Stop decisions agree across ranks before another training collective starts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.lifecycle.learner_stop import LearnerStop

pytestmark = pytest.mark.replay_buffer


def test_single_rank_stop_never_creates_a_collective(tmp_path, monkeypatch):
    group = Mock(side_effect=AssertionError("single rank must not create a group"))
    monkeypatch.setattr("dex_scale.lifecycle.learner_stop.dist.new_group", group)
    session = LearnerSession("stop", directory=tmp_path)
    generation = session.begin()
    stop = LearnerStop(session, generation, distributed=False)
    try:
        assert not stop.requested()
        session.request_stop(expected_generation=generation)
        assert stop.requested()
        assert stop.requested()  # A monotonic request cannot be lost between calls.
    finally:
        stop.close()
        session.release_owner()


def test_vote_stays_on_cpu_and_includes_remote_rank_request(tmp_path, monkeypatch):
    group = object()
    monkeypatch.setattr("dex_scale.lifecycle.learner_stop.dist.new_group", Mock(return_value=group))
    destroy = Mock()
    monkeypatch.setattr("dex_scale.lifecycle.learner_stop.dist.destroy_process_group", destroy)

    def vote(tensor, op, group):
        assert tensor.device.type == "cpu"
        tensor.fill_(2)  # Stop outranks modification (1) in the shared vote.

    monkeypatch.setattr("dex_scale.lifecycle.learner_stop.dist.all_reduce", vote)
    session = LearnerSession("stop", directory=tmp_path)
    generation = session.begin()
    stop = LearnerStop(session, generation, distributed=True)
    try:
        assert not session.read().stop_requested
        assert stop.requested()
        stop.close()
        stop.close()
        destroy.assert_called_once_with(group)
    finally:
        session.release_owner()


def test_requested_budget_stop_is_part_of_the_group_decision(tmp_path):
    session = LearnerSession("stop", directory=tmp_path)
    generation = session.begin()
    stop = LearnerStop(session, generation, distributed=False)
    try:
        assert stop.requested(local_stop=True)
    finally:
        stop.close()
        session.release_owner()


def test_resize_request_shares_the_existing_cpu_boundary_vote(tmp_path) -> None:
    session = LearnerSession("resize", directory=tmp_path)
    generation = session.begin()
    context = Mock()

    def vote(tensor, op) -> None:
        assert tensor.device.type == "cpu"
        assert tensor.tolist() == [0, 2, 0]
        tensor[1] = 3  # A peer received the coordinator's request first.

    context.all_reduce.side_effect = vote
    stop = LearnerStop(session, generation, distributed=True, context=context)
    stop.resize_request = lambda: 2
    try:
        assert not stop.requested()
        assert stop.resize_generation == 3
        context.all_reduce.assert_called_once()
    finally:
        stop.close()
        session.release_owner()


def test_failed_resize_listener_reaches_peers_in_the_boundary_vote(tmp_path) -> None:
    session = LearnerSession("failed_resize", directory=tmp_path)
    generation = session.begin()
    context = Mock()
    stop = LearnerStop(session, generation, distributed=True, context=context)
    stop.resize_request = lambda: -1
    try:
        with pytest.raises(RuntimeError, match="control listener"):
            stop.requested()
        context.all_reduce.assert_called_once()
    finally:
        stop.close()
        session.release_owner()


def test_dex_rl_startup_restore_runs_modifications_after_state_load(tmp_path):
    """Resume goes through dex-rl's coordinator: the algorithm state is restored, then the
    startup modifications run once, before the learner reads the resumed update."""
    from dex_rl.utils.checkpoint import CheckpointManager
    from dex_rl.utils.distributed import DistributedContext

    from dex_scale.learners import DexRLLearner

    learner = DexRLLearner.__new__(DexRLLearner)
    learner._session = None
    learner._asset_pins = {}
    learner.rank = 0
    learner.config = {"logdir": str(tmp_path)}
    learner.run_name = "run"
    learner._exp = SimpleNamespace(save_interval=1, save_interval_transitions=None)
    learner._dist_ctx = DistributedContext(device="cpu")
    learner._checkpoint_manager = learner._checkpoint_coordinator = None
    learner.algo = Mock(writes_rank_shards=False, device="cpu")
    learner.algo.global_transitions.return_value = None
    learner.algo.checkpoint_state.return_value = {"update_count": 7}
    path = CheckpointManager(str(tmp_path / "src"), "src").save_final(7, learner.algo)

    learner.load_checkpoint(path)

    restore_calls = [call[0] for call in learner.algo.mock_calls
                     if call[0] in ("restore_checkpoint", "apply_startup_modifications")]
    assert restore_calls == ["restore_checkpoint", "apply_startup_modifications"]
    assert learner.algo.restore_checkpoint.call_args.args[0]["update_count"] == 7
    assert learner.current_iteration == 7

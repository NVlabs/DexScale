"""The whole-horizon learner loop frees its slots only after the episode-metrics
all_reduce. The collective is the cross-rank fence: a fast rank cannot free its
shard while a peer is still training, so a colocated writer never finds its own
shard leased and a remote one free.
"""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

import dex_scale.learners.dex_rl as learner_module
import dex_scale.utils.hang_debug as hang_debug
from dex_scale.learners.dex_rl import DexRLLearner

pytestmark = [pytest.mark.replay_buffer]


class _RecordingDist:
    """torch.distributed stand-in that records the collectives in call order."""

    ReduceOp = SimpleNamespace(SUM="sum")

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def is_initialized(self) -> bool:
        return True

    def get_world_size(self) -> int:
        return 2

    def get_rank(self) -> int:
        return 0

    def all_gather_object(self, output, local) -> None:
        self.events.append("schema")
        output[:] = [local, local]

    def all_reduce(self, tensor, op) -> None:
        self.events.append("all_reduce")

    def barrier(self) -> None:
        self.events.append("barrier")


class _RecordingBuffer:
    """acquire() yields one batch; the exit is where the slots are freed."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    @contextmanager
    def acquire(self):
        report = SimpleNamespace(
            wait_seconds=0.0, complete_by_shard=[4], horizon=2, num_slots=4, contributions=1,
            inserted_transitions=8, trained_transitions=8, filling_slots=0, round_slots=4,
            slot_times_trained=np.ones(4), slot_versions=np.zeros(4, dtype=np.int64),
            oldest_resident_version=None, info={})
        yield SimpleNamespace(report=report)
        self.events.append("free")


def _learner(events: list[str]) -> DexRLLearner:
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.config = {}
    learner.device = "cpu"
    learner.distributed = True
    learner.rank = learner.local_rank = 0
    learner.world_size = 2
    learner.current_iteration = 0
    learner._training_start_reported = False
    learner._session = None
    learner._iteration_stop = None
    learner.max_iterations = 1
    learner._tput_train_start = learner._tput_win_start_t = None
    learner._tput_win_start_steps = 0
    learner._tput_windowed = 0.0
    learner._post_step_memory_logged = True
    learner._hooks = []
    learner._first_update_dispatched = False
    learner._exp = SimpleNamespace(algorithm="ppo", num_envs=4)
    learner.env_info = {}
    learner.algo = SimpleNamespace(
        consumer_granularity="slot", action_chunk_size=1, train_on=lambda batch: (events.append("train"), {})[1]
    )
    learner.policy_manager = SimpleNamespace(current_version=1, inference_policy="shared",
                                             publish=lambda: events.append("publish"))
    learner.storage = SimpleNamespace(detect_and_clear_stale_slots=lambda: None)
    learner.buffer = _RecordingBuffer(events)
    learner._setup_loggers = lambda: None
    learner._setup_checkpointing = lambda: None
    learner._log_metrics = lambda metrics, **_: dict(metrics)
    learner.on_shutdown = lambda: None
    return learner


def test_episode_metrics_all_reduce_runs_before_the_slots_are_freed(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(learner_module, "dist", _RecordingDist(events))
    monkeypatch.setattr(hang_debug, "install", lambda: None)
    _learner(events).run()
    assert events == ["schema", "train", "publish", "all_reduce", "free", "barrier"]

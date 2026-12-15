"""A dex-scale learner seeds its student from every collector's env extras, reconciled learner-wide.

The collectors publish through ``EnvInfoSharing`` as the rollouts do; the learner discovers them in
``_discover_env_info`` and the base ``Learner`` reconciles them in ``_seed_extras`` before ``create_policy``,
which hands them to dex-rl's ``EnvInfo`` (where the DAgger surgery reads them). The fake algorithm config
stops construction there, so these tests read exactly what the student would be seeded from.
"""

from pathlib import Path

import pytest
from dex_rl.utils.env import TASK_SLOTS, TEACHER_OBS_SLICES

from dex_scale.learners import base as base_learner
from dex_scale.learners import dex_rl as dex_rl_learner
from dex_scale.learners.base import Learner
from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.lifecycle.startup_phase import NullStartupPhase
from dex_scale.utils.env_info_sharing import EnvInfoSharing
from dex_scale.utils.surgery_metadata import WriterRecord

NAME = "skills"
LIFT, PLACE, PUSH, PEG = (f"Dextrah-KukaAllegro-{skill}-Distill" for skill in ("Lift", "Place", "Push", "PegStandInsert"))
GOAL = ["teacher", 392, 395]
# What dextrah reports per skill: its own task slot; the peg teacher has no goal_pos span.
SKILLS = ((LIFT, 0, GOAL), (PLACE, 5, GOAL), (PUSH, 9, GOAL), (PEG, 8, None))


class Seeded(Exception):
    """Raised where dex-rl would build the student, carrying the EnvInfo it was given."""


class _Experiment:
    rollout_horizon = 8

    def set_env_info(self, env_info):
        raise Seeded(env_info)


class _Config:
    @staticmethod
    def from_dex_rl_cfg(cfg, **kwargs):
        return _Experiment()


@pytest.fixture
def info_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "skills_env_info.json"
    monkeypatch.setattr(EnvInfoSharing, "_get_info_path", lambda _: path)
    monkeypatch.setattr(dex_rl_learner, "get_config_class", lambda algorithm: _Config)
    return path


def _extras(slot: int, goal) -> dict:
    return {TASK_SLOTS: [slot], TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46], "goal_pos": goal}}


def _publish(writer: str, task: str, slot: int, goal) -> None:
    EnvInfoSharing.save_env_info(NAME, (3,), (2,), "student.yaml", {}, writer=writer, task=task,
                                 extras=_extras(slot, goal))


def _learner(**config) -> DexRLLearner:
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.config = {"buffer_name": NAME, "startup_timeout": 5.0, "seed": 1, "envs_per_rollout": 4, **config}
    learner.algorithm_config = {"algorithm": "dagger"}
    learner.task = LIFT
    learner.device = "cpu"
    learner.rank = learner.local_rank = 0
    learner.world_size = learner.local_world_size = 1
    learner.distributed = False
    learner._startup = NullStartupPhase()
    learner._collector_metadata = None
    learner._owns_allocation = True
    return learner


def _seed(learner: DexRLLearner) -> dict:
    """The env extras ``learner`` would seed its student from."""
    env_info = Learner._discover_env_info(learner)
    learner._seed_extras(env_info)
    with pytest.raises(Seeded) as seeded:
        learner.create_policy(env_info)
    return seeded.value.args[0].extras


@pytest.mark.parametrize("choice, goal", [("teacher", GOAL), ("own", None)])
@pytest.mark.parametrize("order", [SKILLS, SKILLS[::-1]], ids=["lift-first", "peg-first"])
def test_four_co_trained_skills_seed_from_the_slot_union_and_the_declared_goal_choice(info_path, choice, goal, order):
    for index, (task, slot, span) in enumerate(order):
        _publish(f"{index}", task, slot, span)
    EnvInfoSharing.expect_tasks(NAME, [task for task, *_ in SKILLS], {"goal_pos": choice})

    seeded = _seed(_learner())

    expected = {TASK_SLOTS: [0, 5, 8, 9], TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46], "goal_pos": goal}}
    assert seeded == expected
    # Late collectors and elastic joiners read the same value, sealed with the writers it came from.
    assert EnvInfoSharing.try_load_env_info(NAME)[9] == expected
    seal = EnvInfoSharing.load_seal(NAME)
    assert seal.extras == expected and sorted(seal.sources.values()) == sorted(task for task, *_ in SKILLS)


def test_mixed_goal_slices_without_a_declaration_are_refused_at_construction(info_path):
    for index, (task, slot, span) in enumerate(SKILLS):
        _publish(f"{index}", task, slot, span)
    EnvInfoSharing.expect_tasks(NAME, [task for task, *_ in SKILLS], {})
    learner = _learner()
    env_info = Learner._discover_env_info(learner)

    with pytest.raises(ValueError, match=r"goal_pos.*0 \(.*Lift-Distill\).*3 \(.*PegStandInsert-Distill\)"):
        learner._seed_extras(env_info)        # raises before create_policy, so dex-rl sees no extras
    assert EnvInfoSharing.load_seal(NAME) is None


def test_a_single_collector_seeds_its_own_extras_and_its_publication_is_unchanged(info_path):
    _publish("0", LIFT, 0, GOAL)
    EnvInfoSharing.expect_tasks(NAME, [LIFT], {})
    published = info_path.read_bytes()

    seeded = _seed(_learner())

    assert seeded == _extras(0, GOAL)
    assert info_path.read_bytes() == published


def test_the_learner_waits_for_a_collector_of_every_submitted_task(info_path):
    _publish("0", LIFT, 0, GOAL)
    EnvInfoSharing.expect_tasks(NAME, [LIFT, PEG], {"goal_pos": "teacher"})
    with pytest.raises(TimeoutError, match="PegStandInsert"):
        Learner._discover_env_info(_learner(startup_timeout=0.2))


class _PluginLearner(Learner):
    """A learner registered outside dex-rl: it only reads the env_info the base class hands it."""

    def load_algorithm_config(self):
        return {}

    def create_policy(self, env_info):
        raise Seeded(env_info)

    def run(self):
        raise NotImplementedError

    def get_extra_buffer_tensors(self, env_info):
        return []


def test_every_learner_is_handed_the_learner_wide_extras(info_path):
    for index, (task, slot, span) in enumerate(SKILLS):
        _publish(f"{index}", task, slot, span)
    EnvInfoSharing.expect_tasks(NAME, [task for task, *_ in SKILLS], {"goal_pos": "teacher"})
    learner = _PluginLearner({"task": LIFT, "env_info_name": NAME, "startup_timeout": 5.0})

    with pytest.raises(Seeded) as seeded:
        learner.setup()

    expected = {TASK_SLOTS: [0, 5, 8, 9], TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46], "goal_pos": GOAL}}
    assert seeded.value.args[0]["extras"] == expected
    assert EnvInfoSharing.load_seal(NAME).extras == expected


def test_learners_on_several_nodes_reconcile_every_node_s_collectors(info_path):
    """A node with only the peg collector reconciles with the others' spans, not on its own."""
    _publish("0", PEG, 8, None)
    EnvInfoSharing.expect_tasks(NAME, [PEG], {"goal_pos": "teacher"})
    learner = _learner()
    Learner._discover_env_info(learner)
    learner.rank, learner.local_rank = 2, 0
    lift = {"0": WriterRecord("0", LIFT, _extras(0, GOAL))}       # rank 0's node only has the lift collector

    def gather(mine):
        return [(0, lift, {"goal_pos": "teacher"}), mine]

    extras = Learner._learner_wide_extras(learner, gather)
    assert extras[TASK_SLOTS] == [0, 8] and extras[TEACHER_OBS_SLICES]["goal_pos"] == GOAL
    assert set(EnvInfoSharing.load_seal(NAME).sources) == {"rank0/0", "rank2/0"}

    def disagreeing(mine):
        return [(0, lift, {"goal_pos": "own"}), mine]

    with pytest.raises(ValueError, match="different teacher_obs_stats"):
        Learner._learner_wide_extras(learner, disagreeing)


def test_only_the_allocation_owner_seals(info_path):
    _publish("0", LIFT, 0, GOAL)
    EnvInfoSharing.expect_tasks(NAME, [LIFT], {})
    learner = _learner()
    learner._owns_allocation = False
    assert _seed(learner)[TASK_SLOTS] == [0]
    assert EnvInfoSharing.load_seal(NAME) is None


def test_an_elastic_joiner_reads_the_sealed_extras_and_never_seeds_without_a_seal(info_path):
    joiner = {"elastic_connection": {"generation": 2}}
    _publish("0", LIFT, 0, GOAL)
    with pytest.raises(RuntimeError, match="before the cohort sealed"):
        Learner._discover_env_info(_learner(**joiner))

    EnvInfoSharing.expect_tasks(NAME, [LIFT], {})
    _seed(_learner())                                         # the first generation seals
    learner = _learner(**joiner)
    assert _seed(learner) == EnvInfoSharing.load_seal(NAME).extras
    assert learner._collector_metadata is None                # no wait for collectors, no reconciliation


def test_a_restarted_learner_and_an_elastic_joiner_are_built_from_the_seal_after_a_new_task_is_admitted(info_path):
    _publish("0", LIFT, 0, GOAL)
    EnvInfoSharing.expect_tasks(NAME, [LIFT], {"goal_pos": "teacher"})
    seeded = _seed(_learner())
    assert seeded[TASK_SLOTS] == [0]
    _publish("1", PLACE, 5, GOAL)       # rollout add of a new skill, its slot outside the seal
    sealed = EnvInfoSharing.load_seal(NAME)
    assert sealed.extras == seeded and sealed.task_extras[PLACE] == _extras(5, GOAL)
    assert sealed.admitted == {"1": PLACE}

    # The new task is not a seeding source: a restart builds the student its predecessor was built from.
    assert _seed(_learner()) == seeded
    assert EnvInfoSharing.load_seal(NAME) == sealed
    assert _seed(_learner(elastic_connection={"generation": 2})) == seeded


class _Group:
    """The default process group of a four-rank cohort, two ranks per node: rank 0's node has the lift collector."""

    def __init__(self, calls: list):
        self.calls = calls

    def get_world_size(self) -> int:
        return 4

    def all_gather_object(self, gathered: list, mine) -> None:
        self.calls.append("gather")
        assert "init" in self.calls, "the gather ran before the process group was initialized"
        lift = (0, {"0": WriterRecord("0", LIFT, _extras(0, GOAL))}, {"goal_pos": "teacher"})
        gathered[:] = [lift, lift, mine, mine]


def _spanning_learner(monkeypatch: pytest.MonkeyPatch, calls: list, stats: dict, **config) -> DexRLLearner:
    """Rank 2 of the cohort, first on the second node, whose only collector is the peg one."""
    _publish("0", PEG, 8, None)
    EnvInfoSharing.expect_tasks(NAME, [PEG], stats)
    monkeypatch.setattr(base_learner, "dist", _Group(calls))
    learner = _learner(**config)
    learner.distributed = True
    learner.rank, learner.local_rank, learner.world_size, learner.local_world_size = 2, 0, 4, 2
    learner._init_distributed = lambda: calls.append("init")
    return learner


def _seeded_extras(learner: DexRLLearner) -> dict:
    """The extras ``_seed_extras`` hands ``create_policy`` (which would initialize dex-rl's real group here)."""
    env_info = Learner._discover_env_info(learner)
    learner._seed_extras(env_info)
    return env_info["extras"]


def test_a_cohort_spanning_nodes_initializes_its_group_then_seeds_from_every_node_s_collectors(info_path, monkeypatch):
    calls: list = []
    learner = _spanning_learner(monkeypatch, calls, {"goal_pos": "teacher"})

    extras = _seeded_extras(learner)

    assert calls == ["init", "gather"]
    assert extras == {TASK_SLOTS: [0, 8], TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46], "goal_pos": GOAL}}
    assert set(EnvInfoSharing.load_seal(NAME).sources) == {"rank0/0", "rank2/0"}


@pytest.mark.parametrize("cohort", ["one-node", "elastic"])
def test_a_cohort_on_one_node_reconciles_its_own_collectors_without_a_collective(info_path, monkeypatch, cohort):
    calls: list = []
    if cohort == "elastic":     # the first generation spans nodes only after a resize, so it seeds node-locally
        learner = _spanning_learner(monkeypatch, calls, {}, elastic_connection={"generation": 1})
    else:
        learner = _spanning_learner(monkeypatch, calls, {})
        learner.local_world_size = learner.world_size

    # Only this node's peg collector: the lift node's teacher goal span never reaches the union.
    assert _seeded_extras(learner) == {TASK_SLOTS: [8],
                                       TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46], "goal_pos": None}}
    assert calls == []

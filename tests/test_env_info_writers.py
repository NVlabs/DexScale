"""Collector metadata publication must not silently choose the first writer."""

import json
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TextIO, TypeAlias
from unittest.mock import Mock
from uuid import uuid4

import pytest

from dex_scale.utils.env_info_sharing import EnvInfoSharing, MetadataConnection

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


@pytest.mark.parametrize("run_id", [None, ""])
def test_remote_publication_requires_a_job_identity(run_id: str | None) -> None:
    with pytest.raises(ValueError, match="run identity"):
        EnvInfoSharing.job_env_info_name("buffer", run_id)


@pytest.fixture
def info_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "test_env_info.json"
    monkeypatch.setattr(EnvInfoSharing, "_get_info_path", lambda name: tmp_path / f"{name}_env_info.json")
    return path


@pytest.fixture
def metadata_connection() -> Iterator[MetadataConnection]:
    from torch.distributed import TCPStore

    store = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=5))
    yield MetadataConnection("127.0.0.1", store.port, uuid4().hex, 5)


@pytest.fixture
def sealed_publications() -> Iterator[tuple[str, str]]:
    from dex_scale.utils.surgery_metadata import MetadataSeal

    names = (f"metadata_local_{uuid4().hex}", f"metadata_remote_{uuid4().hex}")
    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {"goal_pos": "own"}, {"seed": "seeded"}, {"seeded": extras}, {})
    try:
        for name in names:
            EnvInfoSharing.save_env_info(name, (3,), (2,), "student.yaml", {}, extras=extras, metadata_seal=seal)
        yield names
    finally:
        for name in names:
            EnvInfoSharing.cleanup(name)


def publish_on(name: str, writer: str, slots: list[int], connection: MetadataConnection,
               span: list[str | int] | None = None) -> bool:
    return EnvInfoSharing.save_env_info(
        name, (3,), (2,), "student.yaml", {}, writer=writer, task="late",
        extras={"task_slots": slots, "teacher_obs_slices": {"goal_pos": span}},
        metadata_connection=connection,
    )


@pytest.mark.parametrize(
    "later, field",
    [
        ({"task_slots": [5], "teacher_obs_slices": {"goal_pos": ["teacher", 392, 395]}}, "task_slots"),
        ({"task_slots": [0], "teacher_obs_slices": {"goal_pos": None}}, "teacher_obs_slices"),
    ],
)
def test_conflicting_surgery_metadata_is_not_silently_first_writer(
    info_path: Path,
    later: dict[str, JsonValue],
    field: str,
) -> None:
    first = {"task_slots": [0], "teacher_obs_slices": {"goal_pos": ["teacher", 392, 395]}}
    assert EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, extras=first)
    original = info_path.read_bytes()
    with pytest.raises(ValueError, match=field):
        EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, extras=later)
    assert info_path.read_bytes() == original


def publish(writer: str, task: str, slots: list[int], span: list[str | int] | None = None) -> bool:
    return EnvInfoSharing.save_env_info(
        "test",
        (3,),
        (2,),
        "student.yaml",
        {},
        writer=writer,
        task=task,
        extras={"task_slots": slots, "teacher_obs_slices": {"goal_pos": span}},
    )


@pytest.mark.parametrize("field", ["task_slots", "teacher_obs_slices"])
def test_same_task_disagreement_names_both_collectors_and_field(info_path: Path, field: str) -> None:
    publish("worker-0", "skill", [0], ["teacher", 392, 395])
    before = info_path.with_suffix(".writers.json").read_bytes()
    with pytest.raises(ValueError) as raised:
        publish("worker-1", "skill", [5] if field == "task_slots" else [0], None)
    assert all(name in str(raised.value) for name in ("worker-0", "worker-1", "skill", field))
    assert info_path.with_suffix(".writers.json").read_bytes() == before


def test_remote_late_task_matches_the_coordinator_s_accepted_collector(
    monkeypatch: pytest.MonkeyPatch,
    info_path: Path,
    metadata_connection: MetadataConnection,
) -> None:
    from dex_scale.orchestration.rollout_manager import RolloutManager
    from dex_scale.rollouts.dex_rl import DexRLRollout
    from dex_scale.utils.surgery_metadata import MetadataSeal

    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {}, {"initial": "seeded"}, {"seeded": extras}, {})
    EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, extras=extras, metadata_seal=seal)
    publish_on("test", "local-late", [0], metadata_connection)
    manager = RolloutManager(
        tasks=["seeded"],
        envs_per_rollout=4,
        buffer_name="test",
        elastic=True,
        run_name="job",
        metadata_connection=lambda: metadata_connection,
    )
    args = manager._script_args(
        task="late",
        worker={"host": "remote"},
        worker_id=2,
        device="cpu",
        envs_per_rollout=4,
        rollout_idx=1,
        seed=0,
        rollout="dex_rl",
        policy_sync_strategy="copy",
    )
    config = {
        "task": "late",
        "worker_id": 2,
        "device": "cpu",
        "buffer_name": "test",
        "config": "student.yaml",
        "env_info_name": args[args.index("--env_info_name") + 1],
        "metadata_seal": json.loads(args[args.index("--metadata_seal") + 1]),
        "elastic": True,
        "metadata_connection": json.loads(args[args.index("--metadata_connection") + 1]),
    }
    monkeypatch.setattr(
        DexRLRollout,
        "get_env_info",
        lambda self: {
            "obs_shape": [3],
            "action_shape": [2],
            "extras": {**extras, "task_slots": [5]},
        },
    )
    monkeypatch.setattr(DexRLRollout, "prepare_env_info", lambda self: setattr(self, "rollout_policy", SimpleNamespace(decision_horizon=1)))
    collector = DexRLRollout(config)
    with pytest.raises(ValueError, match="task_slots"):
        collector._share_env_info()


@pytest.mark.parametrize("remote_first", [False, True])
@pytest.mark.parametrize("field", ["task_slots", "teacher_obs_slices"])
def test_late_task_agreement_across_hosts_and_reconnect(
    sealed_publications: tuple[str, str],
    metadata_connection: MetadataConnection,
    remote_first: bool,
    field: str,
) -> None:
    first, second = sealed_publications[:: -1 if remote_first else 1]
    publish_on(first, "first-host", [0], metadata_connection)
    with pytest.raises(ValueError) as raised:
        publish_on(
            second,
            "second-host",
            [5] if field == "task_slots" else [0],
            metadata_connection,
            ["teacher", 1, 4] if field == "teacher_obs_slices" else None,
        )
    assert all(word in str(raised.value) for word in ("first-host", "second-host", "late", field))
    publish_on(second, "matching", [0], metadata_connection)
    before = EnvInfoSharing._get_info_path(second).with_suffix(".writers.json").read_bytes()
    publish_on(second, "matching", [0], metadata_connection)
    assert EnvInfoSharing._get_info_path(second).with_suffix(".writers.json").read_bytes() == before
    EnvInfoSharing.cleanup(second)
    # Regrowth loses local records but retains the job's baseline.
    with pytest.raises(ValueError, match=field):
        publish_on(
            second,
            "regrown",
            [5] if field == "task_slots" else [0],
            metadata_connection,
            ["teacher", 1, 4] if field == "teacher_obs_slices" else None,
        )


def test_simultaneous_hosts_cannot_establish_different_baselines(
    sealed_publications: tuple[str, str],
    metadata_connection: MetadataConnection,
) -> None:
    ready = threading.Barrier(2)

    def collect(index: int) -> str:
        ready.wait(timeout=5)
        try:
            publish_on(sealed_publications[index], f"host-{index}", [index * 5], metadata_connection)
        except ValueError as error:
            return str(error)
        return "accepted"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(collect, (0, 1)))
    assert results.count("accepted") == 1
    refusal = next(result for result in results if result != "accepted")
    assert all(word in refusal for word in ("host-0", "host-1", "task_slots"))


@pytest.mark.parametrize("rejection", ["agreement", "seeded", "schema"])
def test_local_validation_precedes_job_baseline(
    sealed_publications: tuple[str, str],
    metadata_connection: MetadataConnection,
    rejection: str,
) -> None:
    local, remote = sealed_publications
    task = "seeded" if rejection == "seeded" else "late"
    # A new task may bring its own task_slots, but must report every key the seal agreed on.
    rejected = {"task_slots": [9]} if rejection == "agreement" else {"task_slots": [0], "teacher_obs_slices": {"goal_pos": None}}
    with pytest.raises(ValueError):
        EnvInfoSharing.save_env_info(
            local,
            (99,) if rejection == "schema" else (3,),
            (2,),
            "student.yaml",
            {},
            writer="refused",
            task=task,
            extras=rejected,
            metadata_connection=metadata_connection,
        )
    EnvInfoSharing.save_env_info(
        remote,
        (3,),
        (2,),
        "student.yaml",
        {},
        writer="valid",
        task=task,
        extras={"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}},
        metadata_connection=metadata_connection,
    )


def test_job_identity_isolates_task_baselines(
    sealed_publications: tuple[str, str],
    metadata_connection: MetadataConnection,
) -> None:
    first, second = sealed_publications
    publish_on(first, "job-1", [0], metadata_connection)
    publish_on(second, "job-2", [5], replace(metadata_connection, run_id="other-job"))


def test_store_failure_refuses_publication_without_a_local_fallback(
    monkeypatch: pytest.MonkeyPatch,
    sealed_publications: tuple[str, str],
    metadata_connection: MetadataConnection,
) -> None:
    path = EnvInfoSharing._get_info_path(sealed_publications[0]).with_suffix(".writers.json")
    before = path.read_bytes()
    monkeypatch.setattr("torch.distributed.TCPStore", Mock(side_effect=RuntimeError("connection failed")))
    with pytest.raises(RuntimeError) as raised:
        publish_on(sealed_publications[0], "unreachable-writer", [0], metadata_connection)
    assert all(
        word in str(raised.value)
        for word in (
            "unreachable-writer",
            "late",
            "env extras",
            metadata_connection.run_id,
            f"127.0.0.1:{metadata_connection.port}",
            "timeout",
        )
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize("replacement_slots", [[5], [0]])
def test_reused_worker_publishes_a_new_collector_against_the_seal(
    monkeypatch: pytest.MonkeyPatch,
    info_path: Path,
    replacement_slots: list[int],
) -> None:
    from dex_scale.rollouts.dex_rl import DexRLRollout
    from dex_scale.utils.surgery_metadata import seal_records

    slots_by_task = {"first": [0], "second": [5]}

    def env_info(rollout: DexRLRollout) -> dict[str, JsonValue]:
        return {
            "obs_shape": [3],
            "action_shape": [2],
            "extras": {"task_slots": slots_by_task[rollout.task], "teacher_obs_slices": {"goal_pos": None}},
        }

    monkeypatch.setattr(DexRLRollout, "get_env_info", env_info)
    monkeypatch.setattr(DexRLRollout, "prepare_env_info", lambda self: setattr(self, "rollout_policy", SimpleNamespace(decision_horizon=1)))
    config = {"worker_id": 123, "device": "cpu", "buffer_name": "test", "config": "student.yaml"}
    first = DexRLRollout({**config, "task": "first"})
    first._share_env_info()
    publish("other-worker", "second", [5])
    EnvInfoSharing.expect_tasks("test", ["first", "second"], {})
    records, declared = EnvInfoSharing.wait_for_writers("test", timeout=1)
    seal = seal_records(records, declared)
    EnvInfoSharing.seal("test", seal)
    original = info_path.with_suffix(".writers.json").read_bytes()
    first._share_env_info()
    assert info_path.with_suffix(".writers.json").read_bytes() == original
    del first

    replacement = DexRLRollout({**config, "task": "second"})
    slots_by_task["second"] = replacement_slots
    if replacement_slots == [5]:
        replacement._share_env_info()
        updated, _ = EnvInfoSharing.wait_for_writers("test", timeout=1)
        assert len(updated) == 3
        assert sorted(record.task for record in updated.values()) == ["first", "second", "second"]
        assert EnvInfoSharing.load_seal("test") == seal
    else:
        with pytest.raises(ValueError, match="task_slots"):
            replacement._share_env_info()
        assert info_path.with_suffix(".writers.json").read_bytes() == original


def test_four_collectors_reconcile_and_seal_declared_goal_statistics(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import reconcile_extras, seal_records

    for slot in (0, 5, 9, 8):
        publish(f"worker-{slot}", f"skill-{slot}", [slot], None if slot == 8 else ["teacher", 392, 395])
    EnvInfoSharing.expect_tasks("test", [f"skill-{slot}" for slot in (0, 5, 9, 8)], {"goal_pos": "own"})
    records, declared = EnvInfoSharing.wait_for_writers("test", timeout=1)
    extras = reconcile_extras(records, declared)
    assert extras == {"task_slots": [0, 5, 8, 9], "teacher_obs_slices": {"goal_pos": None}}
    seal = seal_records(records, declared)
    EnvInfoSharing.seal("test", seal)
    assert EnvInfoSharing.load_seal("test") == seal
    assert EnvInfoSharing.try_load_env_info("test")[9] == extras
    assert publish("restart-8", "skill-8", [8]) is False
    assert publish("new-10", "skill-10", [10]) is False
    with pytest.raises(ValueError, match=r"new-10 and new-11 of task skill-10 .*task_slots"):
        publish("new-11", "skill-10", [11])
    with pytest.raises(ValueError, match="teacher_obs_slices"):    # an agreement key stays strict
        EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, writer="new-12", task="skill-12",
                                     extras={"task_slots": [12]})
    assert EnvInfoSharing.try_load_env_info("test")[9] == extras
    admitted = EnvInfoSharing.load_seal("test")
    assert (admitted.extras, admitted.sources) == (seal.extras, seal.sources)
    assert admitted.task_extras == {**seal.task_extras,
                                    "skill-10": {"task_slots": [10], "teacher_obs_slices": {"goal_pos": None}}}
    assert admitted.admitted == {"new-10": "skill-10"}
    # The admitted task's extras travel with the seal, so a host without its records still holds it to them.
    EnvInfoSharing.save_env_info("other", (3,), (2,), "student.yaml", {}, extras=extras, metadata_seal=admitted)
    with pytest.raises(ValueError, match=r"new-13 \(skill-10\).*new-10 \(skill-10\) was admitted after "
                                         r"seeding with \{'task_slots': \[10\]\}"):
        EnvInfoSharing.save_env_info("other", (3,), (2,), "student.yaml", {}, writer="new-13", task="skill-10",
                                     extras={"task_slots": [13], "teacher_obs_slices": {"goal_pos": None}})


def test_single_collector_publication_bytes_identical_and_reseal_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    info_path: Path,
) -> None:
    from dex_scale.utils import env_info_sharing as sharing
    from dex_scale.utils.surgery_metadata import MetadataSeal

    monkeypatch.setattr(sharing.time, "time", lambda: 123.0)
    extras = {"task_slots": [0], "teacher_obs_slices": {"goal_pos": None}}
    EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, extras=extras)
    original = info_path.read_bytes()
    EnvInfoSharing.cleanup("test")
    publish("worker-0", "skill", [0])
    assert info_path.read_bytes() == original
    seal = MetadataSeal(extras, {}, {"worker-0": "skill"}, {"skill": extras}, {})
    EnvInfoSharing.seal("test", seal)
    EnvInfoSharing.seal("test", seal)
    assert info_path.read_bytes() == original


def test_seal_rechecks_records_published_after_snapshot(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import seal_records

    publish("worker-0", "first", [0])
    EnvInfoSharing.expect_tasks("test", ["first"], {})
    snapshot, _ = EnvInfoSharing.wait_for_writers("test", timeout=1)
    publish("worker-5", "later", [5], ["teacher", 392, 395])
    original = info_path.read_bytes()
    with pytest.raises(ValueError, match="worker-5.*teacher_obs_slices"):
        EnvInfoSharing.seal("test", seal_records(snapshot, {}))
    assert EnvInfoSharing.load_seal("test") is None
    assert info_path.read_bytes() == original


def test_seal_admits_new_task_published_after_snapshot(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import seal_records

    publish("worker-0", "first", [0])
    EnvInfoSharing.expect_tasks("test", ["first"], {})
    snapshot, _ = EnvInfoSharing.wait_for_writers("test", timeout=1)
    publish("worker-5", "later", [5])
    seal = seal_records(snapshot, {})
    EnvInfoSharing.seal("test", seal)
    sealed = EnvInfoSharing.load_seal("test")
    assert (sealed.extras, sealed.sources) == (seal.extras, seal.sources)
    assert sealed.task_extras == {**seal.task_extras,
                                  "later": {"task_slots": [5], "teacher_obs_slices": {"goal_pos": None}}}
    assert sealed.admitted == {"worker-5": "later"}


def test_a_transported_seal_adds_its_admitted_tasks_to_the_stored_seal(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import WriterRecord, admit_records, seal_records

    publish("worker-0", "first", [0])
    EnvInfoSharing.expect_tasks("test", ["first"], {})
    seal = seal_records(EnvInfoSharing.wait_for_writers("test", timeout=1)[0], {})
    EnvInfoSharing.seal("test", seal)
    late = {"task_slots": [9], "teacher_obs_slices": {"goal_pos": None}}
    elsewhere = admit_records(seal, [WriterRecord("remote-9", "late", late)])
    EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, extras=seal.extras, metadata_seal=elsewhere)
    assert EnvInfoSharing.load_seal("test") == elsewhere
    with pytest.raises(ValueError, match=r"local-10 \(late\).*remote-9 \(late\) was admitted after seeding"):
        publish("local-10", "late", [10])
    # A task this host admitted differently from the transported seal is the same-task rule across hosts.
    conflicting = admit_records(seal, [WriterRecord("remote-11", "local", {**late, "task_slots": [11]})])
    publish("local-12", "local", [12])
    with pytest.raises(ValueError, match=r"remote-11 \(local\).*local-12 \(local\) was admitted after seeding"):
        EnvInfoSharing.seal("test", conflicting)
    assert EnvInfoSharing.load_seal("test").admitted == {"remote-9": "late", "local-12": "local"}


def test_seal_is_immutable(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import MetadataSeal

    publish("worker-0", "first", [0])
    extras = {"task_slots": [0], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {}, {"worker-0": "first"}, {"first": extras}, {})
    EnvInfoSharing.seal("test", seal)
    with pytest.raises(ValueError, match="already sealed"):
        EnvInfoSharing.seal(
            "test", MetadataSeal({**seal.extras, "task_slots": [0, 5]}, {}, seal.sources, seal.task_extras, {})
        )
    assert EnvInfoSharing.load_seal("test") == seal


@pytest.mark.parametrize("collector_first", [True, False])
@pytest.mark.parametrize("difference", [None, "task_slots", "teacher_obs_slices"])
def test_remote_runner_seals_the_collectors_publication(
    monkeypatch: pytest.MonkeyPatch,
    collector_first: bool,
    difference: str | None,
) -> None:
    from dex_scale.runners import elastic_learner
    from dex_scale.utils.surgery_metadata import MetadataSeal

    buffer_name = f"remote_metadata_{uuid4().hex}"
    publication_name = EnvInfoSharing.job_env_info_name(buffer_name, "run")
    transport_name = f"{publication_name}_environment"
    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {}, {"donor": "first"}, {"first": extras}, {})
    environment = [[3], [2], "student.yaml", {}, None, None, None, None, None, extras, None]
    settings = {
        "buffer_name": buffer_name,
        "elastic_connection": {
            "host": "coordinator",
            "port": 12345,
            "run_id": "run",
            "worker_id": "remote",
            "generation": 2,
            "env_info_name": transport_name,
            "rank": 1,
        },
    }

    def publish_collector() -> None:
        collector_extras = dict(extras)
        if difference == "task_slots":
            collector_extras["task_slots"] = [0]
        elif difference == "teacher_obs_slices":
            collector_extras["teacher_obs_slices"] = {"goal_pos": ["teacher", 392, 395]}
        EnvInfoSharing.save_env_info(
            publication_name,
            (3,),
            (2,),
            "student.yaml",
            {},
            writer="remote-collector",
            task="first",
            extras=collector_extras,
        )

    manager = Mock(spec=elastic_learner.LearnerManager)

    def start(output_callback: Callable[[TextIO, str], None]) -> bool:
        if not collector_first:
            publish_collector()
        assert EnvInfoSharing.load_seal(publication_name) == seal
        return True

    manager.start.side_effect = start
    manager.is_alive.return_value = False
    manager.get_exit_code.return_value = 0
    manager.lifecycle_status.return_value = {"alive": False}
    monkeypatch.setattr(elastic_learner, "LearnerManager", Mock(return_value=manager))
    monkeypatch.setattr(elastic_learner, "TCPStore", Mock())
    monkeypatch.setattr(elastic_learner, "job_store", Mock())
    monkeypatch.setattr(elastic_learner.signal, "signal", Mock())
    monkeypatch.setattr(
        elastic_learner.sys,
        "argv",
        [
            "elastic_learner",
            "--settings",
            json.dumps(settings),
            "--environment",
            json.dumps(environment),
            "--metadata_seal",
            json.dumps(asdict(seal)),
        ],
    )
    # Keep the production path resolver: the transport and collector names must stay distinct.
    assert EnvInfoSharing._get_info_path(publication_name) != EnvInfoSharing._get_info_path(transport_name)
    try:
        if collector_first:
            publish_collector()
        if difference is None:
            assert elastic_learner.main() == 0
            state = json.loads(EnvInfoSharing._get_info_path(publication_name).with_suffix(".writers.json").read_text())
            assert state["writers"]["remote-collector"]["extras"] == extras
            assert EnvInfoSharing.load_seal(publication_name) == seal
        else:
            with pytest.raises(ValueError, match=difference):
                elastic_learner.main()
    finally:
        EnvInfoSharing.cleanup(publication_name)
        EnvInfoSharing.cleanup(transport_name)


def test_remote_seal_checks_collectors_already_present(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import MetadataSeal

    publish("remote-5", "remote", [5], ["teacher", 392, 395])
    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {"goal_pos": "own"}, {"donor": "source"}, {"source": extras}, {})
    EnvInfoSharing.save_env_info(
        "test",
        (3,),
        (2,),
        "student.yaml",
        {},
        extras=extras,
        metadata_seal=seal,
    )
    assert EnvInfoSharing.try_load_env_info("test")[9] == extras
    remote = {"task_slots": [5], "teacher_obs_slices": {"goal_pos": ["teacher", 392, 395]}}
    assert EnvInfoSharing.load_seal("test") == replace(seal, task_extras={**seal.task_extras, "remote": remote}, admitted={"remote-5": "remote"})
    assert publish("remote-9", "new-remote", [9]) is False
    with pytest.raises(ValueError, match=r"remote-5 and remote-6 of task remote .*task_slots"):
        publish("remote-6", "remote", [6], ["teacher", 392, 395])


def test_remote_seal_can_precede_collector_publication(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import MetadataSeal

    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {"goal_pos": "own"}, {"donor": "source"}, {"source": extras}, {})
    EnvInfoSharing.save_env_info(
        "test",
        (3,),
        (2,),
        "student.yaml",
        {},
        extras=extras,
        metadata_seal=seal,
    )
    assert publish("remote-5", "remote", [5], ["teacher", 392, 395]) is False
    EnvInfoSharing.expect_tasks("test", ["remote"], {"goal_pos": "own"})
    assert set(EnvInfoSharing.wait_for_writers("test", timeout=1)[0]) == {"remote-5"}


def test_remote_collector_of_a_donor_task_must_report_that_task_s_extras(info_path: Path) -> None:
    """The donor's own records are not on this node; the seal carries each seeded task's extras instead."""
    from dex_scale.utils.surgery_metadata import MetadataSeal

    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {"goal_pos": "own"}, {"rank0/worker-0": "first"}, {"first": extras}, {})
    EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, extras=extras, metadata_seal=seal)
    with pytest.raises(ValueError, match=r"remote-0 \(first\).*seeded from rank0/worker-0 \(first\)"):
        publish("remote-0", "first", [0])  # fits the union, but differs from its own task's collectors
    assert publish("remote-0", "first", [0, 5]) is False


def test_concurrent_collectors_preserve_all_records(info_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(publish, f"worker-{i}", f"task-{i}", [i]) for i in range(4)]
        assert [future.result(timeout=5) for future in futures].count(True) == 1
    EnvInfoSharing.expect_tasks("test", [f"task-{i}" for i in range(4)], {})
    records, declared = EnvInfoSharing.wait_for_writers("test", timeout=1)
    assert declared == {}
    assert set(records) == {f"worker-{i}" for i in range(4)}


def test_wait_for_writers_wakes_when_missing_task_publishes(
    monkeypatch: pytest.MonkeyPatch,
    info_path: Path,
) -> None:
    from dex_scale.utils import env_info_sharing as sharing

    publish("worker-0", "first", [0])
    EnvInfoSharing.expect_tasks("test", ["first", "second"], {})
    ready = threading.Event()
    original_watch = sharing._watch_env_info_file

    @contextmanager
    def tracked_watch(path: Path) -> Iterator[int]:
        with original_watch(path) as fd:
            ready.set()
            yield fd

    monkeypatch.setattr(sharing, "_watch_env_info_file", tracked_watch)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(EnvInfoSharing.wait_for_writers, "test", 2)
        assert ready.wait(timeout=1)
        assert not result.done()
        publish("worker-5", "second", [5])
        assert set(result.result(timeout=2)[0]) == {"worker-0", "worker-5"}


def test_missing_task_timeout_names_task_and_anonymous_cannot_satisfy_it(info_path: Path) -> None:
    EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {})
    EnvInfoSharing.expect_tasks("test", ["missing-task"], {})
    with pytest.raises(TimeoutError, match="missing-task"):
        EnvInfoSharing.wait_for_writers("test", timeout=0.01)


def test_cleanup_drops_records_and_seal(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import MetadataSeal

    publish("worker-0", "first", [0])
    EnvInfoSharing.seal(
        "test",
        MetadataSeal(
            {"task_slots": [0], "teacher_obs_slices": {"goal_pos": None}},
            {},
            {"worker-0": "first"},
            {"first": {"task_slots": [0], "teacher_obs_slices": {"goal_pos": None}}},
            {},
        ),
    )
    assert EnvInfoSharing.cleanup("test")
    assert not info_path.exists()
    assert not info_path.with_suffix(".writers.json").exists()
    assert EnvInfoSharing.load_seal("test") is None
    publish("worker-0", "replacement", [9])
    EnvInfoSharing.expect_tasks("test", ["replacement"], {})
    records, _ = EnvInfoSharing.wait_for_writers("test", timeout=1)
    assert records["worker-0"].extras["task_slots"] == [9]
    assert json.loads(info_path.read_text())["extras"]["task_slots"] == [9]


def test_missing_orchestrator_declaration_fails_even_with_a_writer(info_path: Path) -> None:
    publish("worker-0", "first", [0])
    with pytest.raises(TimeoutError, match="orchestrator never published"):
        EnvInfoSharing.wait_for_writers("test", timeout=0.01)


def test_expectations_are_immutable_and_survive_publication(info_path: Path) -> None:
    EnvInfoSharing.expect_tasks("test", ["first", "second"], {"goal_pos": "own"})
    publish("worker-0", "first", [0])
    publish("worker-5", "second", [5])
    EnvInfoSharing.expect_tasks("test", ["second", "first"], {"goal_pos": "own"})
    records, declared = EnvInfoSharing.wait_for_writers("test", timeout=1)
    assert set(records) == {"worker-0", "worker-5"}
    assert declared == {"goal_pos": "own"}
    with pytest.raises(ValueError, match="already declared"):
        EnvInfoSharing.expect_tasks("test", ["first"], {"goal_pos": "own"})
    with pytest.raises(ValueError, match="already declared"):
        EnvInfoSharing.expect_tasks("test", ["first", "second"], {"goal_pos": "teacher"})


@pytest.mark.parametrize("sealed", [False, True])
def test_a_value_differing_only_in_json_spelling_is_not_published(info_path: Path, sealed: bool) -> None:
    """A learner reseal compares JSON spellings; publication must not keep a record that reseal would refuse."""
    from dex_scale.utils.surgery_metadata import MetadataSeal

    first = {"custom_numeric": 1}
    assert EnvInfoSharing.save_env_info(
        "test", (3,), (2,), "student.yaml", {}, writer="worker-0", task="skill", extras=first
    )
    if sealed:
        EnvInfoSharing.seal("test", MetadataSeal(first, {}, {"worker-0": "skill"}, {"skill": first}, {}))
    before = info_path.with_suffix(".writers.json").read_bytes()
    with pytest.raises(ValueError, match="custom_numeric"):
        EnvInfoSharing.save_env_info(
            "test", (3,), (2,), "student.yaml", {}, writer="worker-1", task="skill", extras={"custom_numeric": 1.0}
        )
    assert info_path.with_suffix(".writers.json").read_bytes() == before


def test_reseal_after_collector_restart_preserves_original_provenance(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import MetadataSeal

    publish("worker-0", "first", [0])
    extras = {"task_slots": [0], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {}, {"worker-0": "first"}, {"first": extras}, {})
    EnvInfoSharing.seal("test", seal)
    publish("worker-1", "first", [0])
    EnvInfoSharing.seal(
        "test", MetadataSeal(seal.extras, {}, {"worker-0": "first", "worker-1": "first"}, seal.task_extras, {})
    )
    assert EnvInfoSharing.load_seal("test") == seal


def test_seal_cannot_override_orchestrator_declaration(info_path: Path) -> None:
    from dex_scale.utils.surgery_metadata import MetadataSeal

    EnvInfoSharing.expect_tasks("test", ["first"], {"goal_pos": "own"})
    publish("worker-0", "first", [0], ["teacher", 392, 395])
    extras = {"task_slots": [0], "teacher_obs_slices": {"goal_pos": ["teacher", 392, 395]}}
    seal = MetadataSeal(extras, {"goal_pos": "teacher"}, {"worker-0": "first"}, {"first": extras}, {})
    with pytest.raises(ValueError, match="orchestrator.*teacher_obs_stats"):
        EnvInfoSharing.seal("test", seal)
    with pytest.raises(ValueError, match="orchestrator.*teacher_obs_stats"):
        EnvInfoSharing.save_env_info("test", (3,), (2,), "student.yaml", {}, extras=extras, metadata_seal=seal)
    assert EnvInfoSharing.load_seal("test") is None


def test_incompatible_schema_does_not_leave_a_writer_record(info_path: Path) -> None:
    publish("worker-0", "first", [0])
    before = info_path.with_suffix(".writers.json").read_bytes()
    with pytest.raises(ValueError, match="obs_shape"):
        EnvInfoSharing.save_env_info(
            "test",
            (8,),
            (2,),
            "student.yaml",
            {},
            writer="worker-5",
            task="second",
            extras={"task_slots": [5], "teacher_obs_slices": {"goal_pos": None}},
        )
    assert info_path.with_suffix(".writers.json").read_bytes() == before


def test_writer_registration_race_rechecks_after_watch_install(
    monkeypatch: pytest.MonkeyPatch,
    info_path: Path,
) -> None:
    from dex_scale.utils import env_info_sharing as sharing

    EnvInfoSharing.expect_tasks("test", ["first"], {})
    original_watch = sharing._watch_env_info_file

    @contextmanager
    def racing_watch(path: Path) -> Iterator[int]:
        publish("worker-0", "first", [0])
        with original_watch(path) as fd:
            yield fd

    monkeypatch.setattr(sharing, "_watch_env_info_file", racing_watch)
    monkeypatch.setattr(sharing, "_wait_for_env_info_event", lambda *args: pytest.fail("Missed publication"))
    records, _ = EnvInfoSharing.wait_for_writers("test", timeout=1)
    assert set(records) == {"worker-0"}

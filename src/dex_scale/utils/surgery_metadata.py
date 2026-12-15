"""One learner's surgery metadata, reconciled from every collector's env extras.

A learner that co-trains several tasks seeds one student (dex-rl's DAgger surgery) from the
env extras its collectors publish. Each collector reports its own task's extras, so the
learner-wide value is computed from all of them, never taken from whichever collector
published first. dex-rl's ``dex_rl.utils.env.reconcile_extras`` owns how each key merges (the
union of ``task_slots``, the per-channel ``teacher_obs_slices`` under the experiment's declared
``teacher_obs_stats`` choice, equality for any other key); this module gathers the collectors'
records into it, seals the result and checks later collectors against the seal.

Two collectors of the same task must report equal extras. Every refusal names the writers,
their tasks and the key. After the learner seals its result, a later collector is checked
against the seal (:func:`check_late_record`) instead of changing it: the seal's extras are what
the learner was built from, and a restarted learner or elastic joiner is built from them again.
A collector of a new task may report its own values of a key dex-rl merges as a union
(``task_slots``); every other key must leave the seeded extras unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

# dex_rl.utils.env.TEACHER_OBS_STAT_CHOICES, restated because the orchestrator validates its declaration
# without importing dex_rl; tests/test_surgery_metadata.py holds the two equal.
ObsStatChoice = Literal["teacher", "own"]
OBS_STAT_CHOICES: tuple[str, ...] = get_args(ObsStatChoice)


@dataclass(frozen=True)
class WriterRecord:
    """One collector's published env extras: ``writer`` is its worker id, ``task`` its task."""

    writer: str
    task: str
    extras: dict[str, Any]

    def describe(self) -> str:
        return f"{self.writer} ({self.task})"


@dataclass(frozen=True)
class MetadataSeal:
    """The extras a learner seeded from, the ``teacher_obs_stats`` it declared, the writers (worker id -> task)
    it reconciled them from, the extras each of their tasks, or of a task admitted later, reported
    (task -> extras) and the first collector of each admitted task (worker id -> task)."""

    extras: dict[str, Any]
    obs_stats: dict[str, str]
    sources: dict[str, str]
    task_extras: dict[str, dict[str, Any]]
    admitted: dict[str, str]

    def describe_sources(self, task: str | None = None) -> str:
        return _describe(self.sources, task)

    def admitted_records(self) -> list[WriterRecord]:
        """The first collector of each admitted task with the extras it was admitted with."""
        return [WriterRecord(writer, task, self.task_extras[task]) for writer, task in sorted(self.admitted.items())]


def seal_records(records: Mapping[str, WriterRecord], obs_stats: Mapping[str, str] | None) -> MetadataSeal:
    """Reconcile ``records`` (writer -> record) under ``obs_stats`` into the seal a learner seeds from."""
    extras = reconcile_extras(records, obs_stats)
    return MetadataSeal(extras=extras, obs_stats=validate_obs_stats(obs_stats),
                        sources={writer: record.task for writer, record in records.items()},
                        task_extras={record.task: _plain(record.extras) for record in records.values()},
                        admitted={})


def validate_obs_stats(obs_stats: Mapping[str, str] | None) -> dict[str, str]:
    """A declared ``{channel: "teacher" | "own"}`` map, checked; ``None`` declares nothing."""
    if obs_stats is None:
        return {}
    if not isinstance(obs_stats, Mapping):
        raise TypeError(f"teacher_obs_stats must map channel names to 'teacher' or 'own', got {obs_stats!r}")
    for channel, choice in obs_stats.items():
        if not isinstance(channel, str) or choice not in OBS_STAT_CHOICES:
            raise ValueError(
                f"teacher_obs_stats[{channel!r}] must be one of {OBS_STAT_CHOICES}, got {choice!r}")
    return dict(obs_stats)


def reconcile_extras(records: Mapping[str, WriterRecord], obs_stats: Mapping[str, str] | None) -> dict[str, Any]:
    """The learner-wide extras of ``records`` (writer -> record) under the declared ``obs_stats``.

    dex-rl's reducer owns what each extras key means; this host adds the same-task rule and names
    the collectors in a refusal."""
    # dex_rl (and torch) load only where keys are merged: the orchestrator imports this module to
    # validate its declaration and must stay free of the training runtime.
    from dex_rl.utils.env import reconcile_extras as reduce_extras

    if not records:
        raise ValueError("No collector has published its env extras")
    declared = validate_obs_stats(obs_stats)
    ordered = [records[writer] for writer in sorted(records)]
    check_same_task(ordered)
    try:
        return reduce_extras([(record.describe(), record.extras) for record in ordered], declared)
    except ValueError as refusal:
        raise ValueError(f"Collectors {_names(ordered)} cannot seed one learner: {refusal}") from refusal


def admit_records(seal: MetadataSeal, records: Iterable[WriterRecord]) -> MetadataSeal:
    """``seal`` once every record fits it (:func:`check_late_record`), with each new task's extras and first
    collector recorded so its later collectors are held to them; ``seal.extras`` never changes."""
    task_extras = dict(seal.task_extras)
    admitted = dict(seal.admitted)
    for record in records:
        check_late_record(record, replace(seal, task_extras=task_extras, admitted=admitted))
        if record.task not in task_extras:
            task_extras[record.task] = _plain(record.extras)
            admitted[record.writer] = record.task
    return replace(seal, task_extras=task_extras, admitted=admitted)


def check_late_record(record: WriterRecord, seal: MetadataSeal) -> None:
    """Refuse a collector published after the learner sealed ``seal`` when its extras would change an agreement
    key of the seal, or when they differ from those its task's collectors reported (the same-task rule, across
    nodes and restarts too)."""
    from dex_rl.utils.env import UNION_EXTRAS_KEYS
    from dex_rl.utils.env import reconcile_extras as reduce_extras

    extras = _plain(record.extras)
    sealed_task = seal.task_extras.get(record.task)
    if sealed_task is not None:
        differing = _differing(extras, _plain(sealed_task))
        if differing:
            seeded_from = seal.describe_sources(record.task)
            if seeded_from:
                held_to = f"the learner seeded from {seeded_from} of that task, which reported"
            else:
                held_to = f"{_describe(seal.admitted, record.task)} was admitted after seeding with"
            raise ValueError(
                f"Collector {record.describe()} reports env extras {_pick(extras, differing)}, but {held_to} "
                f"{_pick(sealed_task, differing)}")
        return
    # A new task fits when merging it into the seeded extras leaves every agreement key unchanged. The learner
    # was built from the seal's union keys and keeps them; the new task's own values extend no seeded state.
    sealed = _plain(seal.extras)
    try:
        merged = reduce_extras([("the seeded extras", sealed), (record.describe(), extras)],
                               validate_obs_stats(seal.obs_stats))
    except ValueError as refusal:
        raise ValueError(f"Collector {record.describe()} does not fit the seeded extras ({refusal}); the learner "
                         f"already seeded from {seal.describe_sources()}") from refusal
    changed = [key for key in _differing(merged, sealed) if key not in UNION_EXTRAS_KEYS]
    if changed:
        raise ValueError(
            f"Collector {record.describe()} reports {_pick(extras, changed)}, which would change the seeded "
            f"{_pick(sealed, changed)} to {_pick(merged, changed)}; the learner already seeded from "
            f"{seal.describe_sources()}")


def check_same_task(records: list[WriterRecord]) -> None:
    """Refuse two collectors of one task whose extras differ: no learner-wide rule makes that legal."""
    records = [WriterRecord(r.writer, r.task, _plain(r.extras)) for r in records]
    by_task: dict[str, list[WriterRecord]] = {}
    for record in records:
        by_task.setdefault(record.task, []).append(record)
    for task, group in by_task.items():
        first = group[0]
        for other in group[1:]:
            differing = _differing(first.extras, other.extras)
            if differing:
                raise ValueError(
                    f"Collectors {first.writer} and {other.writer} of task {task} report different env extras "
                    f"{differing}: {first.writer} {_pick(first.extras, differing)}, "
                    f"{other.writer} {_pick(other.extras, differing)}")


def _differing(extras: Mapping[str, Any], other: Mapping[str, Any]) -> list[str]:
    # Values agree when their JSON spellings do, as in dex-rl's reducer: 1 and 1.0 (or True and 1) differ,
    # so publication, the job Store and a learner reseal refuse the same records.
    return sorted(key for key in set(extras) | set(other)
                  if key not in extras or key not in other or _spelling(extras[key]) != _spelling(other[key]))


def _spelling(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _describe(writers: Mapping[str, str], task: str | None) -> str:
    return ", ".join(f"{writer} ({source})" for writer, source in sorted(writers.items())
                     if task is None or source == task)


def _names(records: list[WriterRecord]) -> str:
    return ", ".join(record.describe() for record in records)


def _pick(extras: Mapping[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: extras.get(key, "<absent>") for key in keys}


def _plain(extras: Mapping[str, Any]) -> dict[str, Any]:
    # Records round-trip through JSON; compare published values, not tuple-vs-list spellings.
    return json.loads(json.dumps(dict(extras)))

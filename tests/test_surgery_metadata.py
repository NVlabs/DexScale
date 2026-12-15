"""Learner-wide surgery metadata: every collector's env extras reconcile to one value, none by arrival order."""

from typing import get_args

import pytest
from dex_rl.utils.env import IMAGE_LETTERBOX_ROWS, TASK_SLOTS, TEACHER_OBS_SLICES, TEACHER_OBS_STAT_CHOICES

from dex_scale.cluster.config import ExperimentConfig
from dex_scale.utils.surgery_metadata import (
    OBS_STAT_CHOICES,
    WriterRecord,
    admit_records,
    check_late_record,
    check_same_task,
    reconcile_extras,
    seal_records,
)

LIFT, PLACE, PUSH, PEG = (f"Dextrah-KukaAllegro-{skill}-Distill" for skill in ("Lift", "Place", "Push", "PegStandInsert"))
GOAL = ["teacher", 392, 395]


def _extras(slots, goal_pos=GOAL):
    return {TASK_SLOTS: list(slots),
            TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46], "goal_pos": goal_pos}}


def _records(*rows):
    return {writer: WriterRecord(writer, task, extras) for writer, task, extras in rows}


SKILLS = (("w0", LIFT, _extras([0])), ("w1", PLACE, _extras([5])),
          ("w2", PUSH, _extras([9])), ("w3", PEG, _extras([8], goal_pos=None)))


@pytest.mark.parametrize("choice, goal", [("teacher", GOAL), ("own", None)])
def test_four_co_trained_skills_seed_from_the_union_and_the_declared_goal_choice(choice, goal):
    for order in (SKILLS, SKILLS[::-1]):
        reconciled = reconcile_extras(_records(*order), {"goal_pos": choice})
        assert reconciled == {TASK_SLOTS: [0, 5, 8, 9],
                              TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46], "goal_pos": goal}}


def test_mixed_goal_slices_without_a_declaration_are_refused_naming_writers_and_channel():
    with pytest.raises(ValueError, match=r"goal_pos.*w0 \(.*Lift-Distill\).*w3 \(.*PegStandInsert-Distill\).*declare"):
        reconcile_extras(_records(*SKILLS), None)


def test_differing_task_slots_across_tasks_are_the_union_not_the_first_writer():
    reconciled = reconcile_extras(_records(("w0", LIFT, _extras([0])), ("w1", PLACE, _extras([5]))), None)
    assert reconciled[TASK_SLOTS] == [0, 5]


@pytest.mark.parametrize("later", [_extras([5]), _extras([0], goal_pos=None)])
def test_two_collectors_of_one_task_with_differing_extras_are_refused(later):
    records = _records(("w0", LIFT, _extras([0])), ("w1", LIFT, later))
    with pytest.raises(ValueError, match=r"w0 and w1 of task .*Lift-Distill.*different env extras"):
        check_same_task(list(records.values()))
    with pytest.raises(ValueError, match="different env extras"):
        reconcile_extras(records, {"goal_pos": "own"})


@pytest.mark.parametrize("sealed, late", [(1, 1.0), (1, True), (0.0, -0.0)])
def test_values_agree_only_when_their_json_spellings_do(sealed, late):
    """dex-rl's reducer compares JSON spellings, so the same-task rule and a seeded task's late check do too."""
    records = _records(("w0", LIFT, {"custom_numeric": sealed}), ("w1", LIFT, {"custom_numeric": late}))
    with pytest.raises(ValueError, match=r"w0 and w1 of task .*custom_numeric"):
        check_same_task(list(records.values()))
    seal = seal_records(_records(("w0", LIFT, {"custom_numeric": sealed})), None)
    with pytest.raises(ValueError, match=r"w9 \(.*Lift-Distill\) reports env extras .*custom_numeric.* seeded from w0"):
        check_late_record(WriterRecord("w9", LIFT, {"custom_numeric": late}), seal)


def test_one_collector_reconciles_to_its_own_extras():
    extras = _extras([0])
    assert reconcile_extras(_records(("w0", LIFT, extras)), None) == extras
    assert reconcile_extras(_records(("w0", LIFT, {})), None) == {}


@pytest.mark.parametrize("rows, declared, message", [
    # One collector reports the key and another does not.
    ((("w0", LIFT, _extras([0])), ("w1", PLACE, {TASK_SLOTS: [5]})), None, "whether they report 'teacher_obs_slices'"),
    ((("w0", LIFT, {TASK_SLOTS: [0]}), ("w1", PLACE, {})), None, "whether they report 'task_slots'"),
    # Different channel sets.
    ((("w0", LIFT, _extras([0])), ("w1", PLACE, {TASK_SLOTS: [5], TEACHER_OBS_SLICES: {"proprio": None}})),
     None, "teacher_obs_slices channels"),
    # 'teacher' with two different spans, and with none at all.
    ((("w0", LIFT, _extras([0])), ("w1", PLACE, _extras([5], goal_pos=["teacher", 380, 383]))),
     {"goal_pos": "teacher"}, r"goal_pos.*w0.*w1"),
    ((("w0", LIFT, _extras([0], goal_pos=None)), ("w1", PLACE, _extras([5], goal_pos=None))),
     {"goal_pos": "teacher"}, r"no source \(w0 \(.*\), w1 \(.*\)\) reports a teacher span"),
    # A declaration naming a channel no collector reports, or with no slices at all.
    ((("w0", LIFT, _extras([0])),), {"goal_quat": "own"}, r"\['goal_quat'\], which no source"),
    ((("w0", LIFT, {TASK_SLOTS: [0]}),), {"goal_pos": "own"}, r"no source \(w0 \(.*\)\) reports 'teacher_obs_slices'"),
    # Any other key must be equal.
    ((("w0", LIFT, {IMAGE_LETTERBOX_ROWS: {"img": [0, 4]}}), ("w1", PLACE, {IMAGE_LETTERBOX_ROWS: {"img": [0, 6]}})),
     None, r"image_letterbox_rows.*w0.*w1"),
])
def test_irreconcilable_collectors_are_refused(rows, declared, message):
    with pytest.raises(ValueError, match=message):
        reconcile_extras(_records(*rows), declared)


@pytest.mark.parametrize("declared", [{"goal_pos": "both"}, {"goal_pos": None}, ["goal_pos"]])
def test_a_malformed_declaration_is_refused(declared):
    with pytest.raises((TypeError, ValueError), match="teacher_obs_stats"):
        reconcile_extras(_records(*SKILLS), declared)


def test_the_declarable_choices_are_dex_rl_s():
    assert OBS_STAT_CHOICES == TEACHER_OBS_STAT_CHOICES
    choices_map, _ = get_args(ExperimentConfig.model_fields["teacher_obs_stats"].annotation)
    _, choices = get_args(choices_map)
    assert get_args(choices) == TEACHER_OBS_STAT_CHOICES


def test_a_refusal_names_every_collector_it_reconciled():
    rows = (("w0", LIFT, _extras([0])), ("w1", PLACE, _extras([5], goal_pos=["teacher", 380, 383])))
    with pytest.raises(ValueError, match=r"^Collectors w0 \(.*Lift-Distill\), w1 \(.*Place-Distill\) cannot seed"):
        reconcile_extras(_records(*rows), None)


def test_no_records_is_refused():
    with pytest.raises(ValueError, match="No collector"):
        reconcile_extras({}, None)


def test_a_declared_own_overrides_a_span_every_collector_agrees_on():
    reconciled = reconcile_extras(_records(*SKILLS[:3]), {"goal_pos": "own"})
    assert reconciled[TEACHER_OBS_SLICES]["goal_pos"] is None


def test_tuples_and_lists_are_the_same_published_value():
    rows = (("w0", LIFT, {TEACHER_OBS_SLICES: {"goal_pos": ("teacher", 392, 395)}}),
            ("w1", PLACE, {TEACHER_OBS_SLICES: {"goal_pos": ["teacher", 392, 395]}}))
    assert reconcile_extras(_records(*rows), None) == {TEACHER_OBS_SLICES: {"goal_pos": GOAL}}


REORIENT = "Dextrah-KukaAllegro-Reorient-Distill"     # a task none of the seeding collectors ran


def _seal(choice):
    return seal_records(_records(*SKILLS), {"goal_pos": choice})


def test_the_seal_names_its_writers_and_each_task_s_extras():
    seal = _seal("teacher")
    assert seal.extras == reconcile_extras(_records(*SKILLS), {"goal_pos": "teacher"})
    assert seal.sources == {writer: task for writer, task, _ in SKILLS}
    assert seal.task_extras == {task: extras for _, task, extras in SKILLS}


class TestLateRecords:
    SEAL = _seal("teacher")

    @pytest.mark.parametrize("extras", [_extras([5]), _extras([8], goal_pos=None), _extras([0, 9]), _extras([12]),
                                        _extras([5, 12])])
    def test_a_late_collector_of_a_new_task_is_accepted_with_its_own_task_slots(self, extras):
        """task_slots merges as a union: a new task's slots extend no state the learner was built from."""
        check_late_record(WriterRecord("w9", REORIENT, extras), self.SEAL)

    def test_a_new_skill_admitted_after_seeding_is_accepted(self):
        """rollout add of a skills task the learner did not seed from, with a slot outside the seal."""
        seal = seal_records(_records(("w0", LIFT, {TASK_SLOTS: [0]}), ("w1", PUSH, {TASK_SLOTS: [5]})), None)
        check_late_record(WriterRecord("w2", PEG, {TASK_SLOTS: [9]}), seal)

    @pytest.mark.parametrize("extras, message", [
        (_extras([5], goal_pos=["teacher", 380, 383]), r'goal_pos.*the seeded extras: \["teacher", 392, 395\]; w9 \(.*\): \["teacher", 380, 383\]'),
        ({TASK_SLOTS: [5]}, r"whether they report 'teacher_obs_slices': the seeded extras do, w9 \(.*\) do not"),
        ({**_extras([5]), TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 46]}}, "channels"),
        ({**_extras([5]), TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 40], "goal_pos": GOAL}}, "proprio"),
    ])
    def test_a_late_collector_that_would_change_the_seal_is_refused_naming_the_seeding_writers(self, extras, message):
        with pytest.raises(ValueError, match=message) as refused:
            check_late_record(WriterRecord("w9", REORIENT, extras), self.SEAL)
        assert "already seeded from w0 (Dextrah-KukaAllegro-Lift-Distill), w1" in str(refused.value)

    def test_an_own_declaration_accepts_any_late_span_of_a_new_task_for_that_channel(self):
        check_late_record(WriterRecord("w9", REORIENT, _extras([5], goal_pos=["teacher", 1, 4])), _seal("own"))

    def test_every_record_the_seal_came_from_fits_it(self):
        for choice in ("teacher", "own"):
            for writer, task, extras in SKILLS:
                check_late_record(WriterRecord(writer, task, extras), _seal(choice))

    @pytest.mark.parametrize("choice", ["teacher", "own"])
    @pytest.mark.parametrize("extras", [_extras([0]), _extras([5], goal_pos=["teacher", 1, 4])])
    def test_a_late_collector_of_a_seeded_task_must_report_that_task_s_extras(self, choice, extras):
        """Even a value the seal would admit for a new task: two collectors of one task never differ."""
        with pytest.raises(ValueError, match=r"w9 \(.*Place-Distill\) reports env extras .* seeded from w1 \("):
            check_late_record(WriterRecord("w9", PLACE, extras), _seal(choice))
        check_late_record(WriterRecord("w9", PLACE, _extras([5])), _seal(choice))

    def test_other_keys_must_equal_the_seal(self):
        seal = seal_records(_records(("w0", LIFT, {IMAGE_LETTERBOX_ROWS: {"img": [0, 4]}})), None)
        for task in (LIFT, REORIENT):
            check_late_record(WriterRecord("w9", task, {IMAGE_LETTERBOX_ROWS: {"img": (0, 4)}}), seal)
            with pytest.raises(ValueError, match="image_letterbox_rows"):
                check_late_record(WriterRecord("w9", task, {IMAGE_LETTERBOX_ROWS: {"img": [0, 6]}}), seal)

    def test_admitting_a_new_task_records_its_extras_and_keeps_the_seeded_extras(self):
        admitted = admit_records(self.SEAL, [WriterRecord("w9", REORIENT, _extras([12]))])
        assert admitted.extras == self.SEAL.extras and admitted.sources == self.SEAL.sources
        assert admitted.task_extras == {**self.SEAL.task_extras, REORIENT: _extras([12])}
        assert admitted.admitted == {"w9": REORIENT}
        # Later collectors of the admitted task are held to its first collector's extras, even within one batch.
        with pytest.raises(ValueError, match=r"w10 \(.*Reorient.*\) reports env extras \{'task_slots': \[13\]\}, "
                                             r"but w9 \(.*Reorient.*\) was admitted after seeding with \{'task_slots': \[12\]\}"):
            admit_records(admitted, [WriterRecord("w10", REORIENT, _extras([13]))])
        with pytest.raises(ValueError, match=r"w10 \(.*Reorient.*\) reports env extras"):
            admit_records(self.SEAL, [WriterRecord("w9", REORIENT, _extras([12])),
                                      WriterRecord("w10", REORIENT, _extras([13]))])
        assert admit_records(admitted, [WriterRecord("w10", REORIENT, _extras([12]))]) == admitted

    def test_a_new_task_cannot_change_a_generic_numeric_value_s_json_representation(self) -> None:
        seal = seal_records(_records(("w0", LIFT, {"custom_numeric": 1})), None)
        check_late_record(WriterRecord("w9", REORIENT, {"custom_numeric": 1}), seal)
        with pytest.raises(ValueError, match="custom_numeric") as refused:
            check_late_record(WriterRecord("w9", REORIENT, {"custom_numeric": 1.0}), seal)
        assert f"w9 ({REORIENT})" in str(refused.value)
        assert f"already seeded from w0 ({LIFT})" in str(refused.value)

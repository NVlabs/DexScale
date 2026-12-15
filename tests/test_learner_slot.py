"""Learner capacity is held until teardown, including failed admissions."""

import json
from uuid import uuid4

import pytest

from dex_scale.lifecycle.learner_slot import learner_slot


def test_slot_rejects_concurrent_jobs_and_can_be_reacquired_after_teardown(tmp_path) -> None:
    device = str(uuid4())
    with learner_slot(device, "first", directory=tmp_path):
        with (
            pytest.raises(RuntimeError, match="already has a managed learner"),
            learner_slot(
                device,
                "second",
                directory=tmp_path,
            ),
        ):
            pytest.fail("Two learners claimed the same GPU")
        assert json.loads((tmp_path / f"{device}.lock").read_text())["run_name"] == "first"
    with learner_slot(device, "second", directory=tmp_path):
        assert json.loads((tmp_path / f"{device}.lock").read_text())["run_name"] == "second"


def test_failed_preparation_releases_only_its_own_slot(tmp_path) -> None:
    first, second = str(uuid4()), str(uuid4())
    with learner_slot(first, "running", directory=tmp_path):
        with pytest.raises(ValueError, match="setup failed"), learner_slot(second, "joining", directory=tmp_path):
            raise ValueError("setup failed")
        with learner_slot(second, "retry", directory=tmp_path):
            with (
                pytest.raises(RuntimeError, match="managed learner"),
                learner_slot(first, "conflict", directory=tmp_path),
            ):
                pytest.fail("The surviving learner's reservation was released")

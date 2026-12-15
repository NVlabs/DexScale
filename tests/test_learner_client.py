"""Learner controls use escaped paths, explicit reset semantics and bounded waits."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError


def test_status_encodes_exact_name(monkeypatch: pytest.MonkeyPatch) -> None:
    response = Mock()
    response.json.return_value = {"status": "success", "learner": {}}
    request = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", request)
    DexScaleClient("node:9000").learner_status("ant run?#")
    request.assert_called_once_with("http://node:9000/experiments/ant%20run%3F%23/learner", timeout=10)


@pytest.mark.parametrize("phase", ["prepare", "stop", "start", "complete", "abort"])
def test_mutation_pins_generation_and_allows_server_to_finish(
    monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    request = Mock(return_value=Mock())
    monkeypatch.setattr(requests, "post", request)
    client = DexScaleClient("node:9000")
    body = {"operation_id": "unique-command"}
    if phase == "prepare":
        body.update(expected_generation="old-allocation", intent="restart", fresh_start=True)
    client.learner_control("ant_123", phase, body, timeout_seconds=23.5)
    assert request.call_args.kwargs["json"] == {
        **body, "timeout_seconds": 23.5}
    assert request.call_args.kwargs["timeout"] == 28.5
    assert request.call_args.args[0].endswith(f"/{phase}")


def test_unknown_phase_fails_before_http(monkeypatch: pytest.MonkeyPatch) -> None:
    request = Mock()
    monkeypatch.setattr(requests, "post", request)
    with pytest.raises(ValueError, match="Unknown learner lifecycle phase"):
        DexScaleClient("node:9000").learner_control("ant", "kill", {})
    request.assert_not_called()


def test_timeout_is_never_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    request = Mock(side_effect=requests.Timeout())
    monkeypatch.setattr(requests, "post", request)
    with pytest.raises(DexScaleClientError, match="timed out"):
        DexScaleClient("node:9000").learner_control("ant", "stop", {"operation_id": "unique-command"})
    assert request.call_count == 1

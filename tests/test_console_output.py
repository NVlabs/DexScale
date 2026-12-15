"""CLI status styling must not pollute pipes and log files."""

import io
from unittest.mock import Mock

import pytest

from dex_scale.cluster.commands import status
from dex_scale.cluster.commands.server import run_errors
from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize("terminal,no_color,styled", [(False, False, False), (True, False, True), (True, True, False)])
def test_error_summary_obeys_output_destination(
    monkeypatch: pytest.MonkeyPatch,
    terminal: bool,
    no_color: bool,
    styled: bool,
) -> None:
    stream = Terminal() if terminal else io.StringIO()
    monkeypatch.setattr("sys.stdout", stream)
    monkeypatch.delenv("NO_COLOR", raising=False)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    client = Mock()
    client.list_scripts.return_value = {"scripts": []}
    client.server_state.return_value = {"active_jobs": []}

    run_errors(client)

    assert "No errors found" in stream.getvalue()
    assert ("\x1b[" in stream.getvalue()) is styled


def test_first_dependency_status_is_plain_when_piped(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = ExperimentConfig(
        name="ant",
        tasks=["Isaac-Ant-Direct"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"], envs_per_rollout=1, replay_buffer={"capacity_slots": 1}
        ),
        deps=[Dep(path="dex-rl", branch="develop")],
    )
    monkeypatch.setattr(
        status,
        "_query_server",
        lambda server: (
            server,
            {
                "deps": [{"path": "dex-rl", "branch": "develop", "commit": "abc123"}],
            },
            None,
        ),
    )
    status.run_status(["node"], config)
    output = capsys.readouterr().out
    assert "[match]" in output
    assert "\x1b[" not in output

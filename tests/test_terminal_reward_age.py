"""The terminal dashboard distinguishes retained rewards from fresh observations."""

from collections.abc import Iterator
from contextlib import contextmanager
from io import StringIO

import pytest
from rich.console import Console, RenderableType

from dex_scale.cluster.commands import dashboard


@pytest.mark.parametrize(
    "metrics, expected, age",
    [
        ({"reward": 7.5, "reward_timestamp": 90, "reward_iteration": 4}, "7.5", "30s ago"),
        ({"reward": 0.0, "reward_timestamp": 120, "reward_iteration": 10}, "0.0", "0s ago"),
        ({"reward": 1.0}, "1.0", "unknown age"),
        ({"reward": None, "reward_nonfinite": True, "reward_timestamp": 110}, "Non-finite", "10s ago"),
        ({"reward": None}, "—", None),
    ],
)
def test_terminal_reward_reports_observation_age(
    monkeypatch: pytest.MonkeyPatch, metrics: dict[str, float | bool | None], expected: str, age: str | None
) -> None:
    output = StringIO()
    console = Console(file=output, width=220, color_system=None)
    state = {"active_jobs": [{"experiment_name": "ant", "metrics": {"iteration": 10, **metrics}}]}
    monkeypatch.setattr(dashboard, "_query_server", lambda server: (server, state))
    monkeypatch.setattr(dashboard.time, "time", lambda: 120)
    monkeypatch.setattr("rich.console.Console", lambda: console)

    @contextmanager
    def one_frame(display: RenderableType, *, console: Console, refresh_per_second: float) -> Iterator[None]:
        console.print(display)
        yield

    def stop_after_frame(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("rich.live.Live", one_frame)
    monkeypatch.setattr(dashboard.time, "sleep", stop_after_frame)
    dashboard.run_dashboard(["local:9000"])
    rendered = output.getvalue()
    assert expected in rendered
    if age is None:
        assert "ago" not in rendered and "unknown age" not in rendered
    else:
        assert age in rendered

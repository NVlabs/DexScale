"""Unit tests for Learner._update_throughput (async-correct FPS).

Pure logic: env-steps/sec measured against wall clock (the arg `now`), so it
stays well-defined whether the learner waited (producer-bound) or not
(producer-ahead) — unlike samples/consumer-wait, which explodes when wait→0.
"""
from types import SimpleNamespace

from dex_scale.learners.base import Learner

tput = Learner._update_throughput


def _state():
    return SimpleNamespace(
        _tput_train_start=None, _tput_win_start_t=None,
        _tput_win_start_steps=0, _tput_windowed=0.0,
    )


def test_first_call_initializes_and_returns_zero():
    s = _state()
    assert tput(s, 0, 100.0) == (0.0, 0.0)
    assert s._tput_train_start == 100.0 and s._tput_win_start_steps == 0


def test_steady_rate_windowed_equals_cumulative():
    s = _state()
    tput(s, 0, 0.0)                      # init at t=0
    win, cum = tput(s, 1000, 10.0)       # 1000 steps over 10s
    assert win == 100.0 and cum == 100.0


def test_zero_wait_does_not_explode():
    # Producer-ahead: the learner barely blocked, but throughput is vs wall
    # clock, so it reports the real rate (not samples / ~0 wait).
    s = _state()
    tput(s, 0, 0.0)
    win, cum = tput(s, 4096, 2.0)
    assert win == 2048.0 and cum == 2048.0


def test_window_slides_and_windowed_tracks_recent_rate():
    s = _state()
    tput(s, 0, 0.0)
    tput(s, 600, 6.0, window_s=5.0)      # dt=6 ≥ window → slide anchor to (6, 600)
    assert s._tput_win_start_steps == 600 and s._tput_win_start_t == 6.0
    win, cum = tput(s, 750, 7.0, window_s=5.0)
    assert win == 150.0                  # recent: (750-600)/1, regime change caught
    assert abs(cum - 750 / 7) < 1e-9     # cumulative lags, smooths

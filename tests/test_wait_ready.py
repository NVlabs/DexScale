# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Tests for ``dex_scale wait_ready`` readiness parsing.

These pin the parser to the **real** ``/pool/status`` payload shape returned by
``DexScaleServer.get_worker_pool_status`` (old format: ``{"running", "gpu_pools":
{<gpu_id>: {"desired_count", "workers": [{"is_ready": ...}]}}}``). An earlier
version parsed a fabricated ``{"pools": [...]}`` / ``is_healthy`` shape, which
passed its own test but hung forever against a live server — these tests use the
true shape so that regression can't recur.
"""
import pytest

from dex_scale.cluster.commands import wait_ready
from dex_scale.cluster.commands.wait_ready import _pool_ready, run_wait_ready


def _pool(gpu_id, desired, workers):
    return {"gpu_id": gpu_id, "desired_count": desired,
            "current_count": len(workers), "auto_respawn": True, "workers": workers}


def _worker(is_ready, status="idle", is_healthy=True):
    # Mirrors a worker_info from get_worker_pool_status after its final pass.
    return {"pid": 123, "port": 45495, "is_healthy": is_healthy,
            "is_ready": is_ready, "status": status, "is_busy": False}


# Real ready payload: one healthy idle worker the server marks is_ready=True.
READY = {"running": True, "gpu_pools": {"0": _pool(0, 1, [_worker(True)])}}
# The exact hang case: worker registered but still initializing (is_ready False).
STARTING = {"running": True,
            "gpu_pools": {"0": _pool(0, 1, [_worker(False, status="starting", is_healthy=False)])}}


def test_ready_payload_is_ready():
    ok, detail = _pool_ready(READY, None)
    assert ok, detail


def test_starting_payload_not_ready():
    ok, _ = _pool_ready(STARTING, None)
    assert not ok


def test_not_running():
    assert not _pool_ready({"running": False}, None)[0]


def test_no_pools_yet():
    assert not _pool_ready({"running": True, "gpu_pools": {}}, None)[0]


def test_partial_pool_not_ready():
    # 1/2 desired workers ready -> not ready.
    ps = {"running": True, "gpu_pools": {"0": _pool(0, 2, [_worker(True), _worker(False, "starting")])}}
    assert not _pool_ready(ps, None)[0]


def test_min_workers_override():
    ps = {"running": True, "gpu_pools": {"0": _pool(0, 4, [_worker(True)])}}
    assert _pool_ready(ps, 1)[0] is True      # only need 1
    assert _pool_ready(ps, 2)[0] is False     # need 2, have 1


def test_multi_gpu_all_ready():
    ps = {"running": True, "gpu_pools": {
        "0": _pool(0, 1, [_worker(True)]),
        "1": _pool(1, 1, [_worker(True)]),
    }}
    assert _pool_ready(ps, None)[0] is True


def test_busy_worker_not_placeable():
    # is_ready=True but busy -> launch can't place here, so not "ready".
    w = _worker(True, status="busy")
    w["is_busy"] = True
    ps = {"running": True, "gpu_pools": {"0": _pool(0, 1, [w])}}
    assert not _pool_ready(ps, None)[0]


def test_regression_old_format_key_not_used():
    # The bug: parsing a list ``pools`` instead of dict ``gpu_pools``. A payload
    # with ONLY the real ``gpu_pools`` key must still be read as ready.
    assert "pools" not in READY  # real payload has gpu_pools, not pools
    assert _pool_ready(READY, None)[0] is True


class _FakeClient:
    """DexScaleClient stand-in returning queued /pool/status responses."""
    _responses: list = []

    def __init__(self, server, timeout=10):
        pass

    def pool_status(self):
        # success(pool=status) wraps the status under "pool".
        resp = _FakeClient._responses.pop(0) if _FakeClient._responses else READY
        return {"status": "success", "pool": resp}


def test_run_wait_ready_returns_zero_when_ready(monkeypatch):
    monkeypatch.setattr(wait_ready, "DexScaleClient", _FakeClient)
    _FakeClient._responses = [READY]
    assert run_wait_ready(["localhost:9000"], timeout=5, poll_interval=0) == 0


def test_run_wait_ready_polls_until_ready(monkeypatch):
    monkeypatch.setattr(wait_ready, "DexScaleClient", _FakeClient)
    _FakeClient._responses = [STARTING, STARTING, READY]
    assert run_wait_ready(["localhost:9000"], timeout=5, poll_interval=0) == 0


def test_run_wait_ready_times_out(monkeypatch):
    monkeypatch.setattr(wait_ready, "DexScaleClient", _FakeClient)
    _FakeClient._responses = [STARTING] * 100
    assert run_wait_ready(["localhost:9000"], timeout=0, poll_interval=0) == 1

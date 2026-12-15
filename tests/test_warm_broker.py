"""Status remains responsive while another job starts."""

import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from dex_scale.utils import warm_broker


def test_standalone_managers_share_a_warm_service(monkeypatch):
    from unittest.mock import Mock

    constructor = Mock()
    constructor.return_value.address = "/tmp/standalone-broker.sock"
    monkeypatch.setattr(warm_broker, "_local_broker", None)
    monkeypatch.setattr(warm_broker, "WarmBroker", constructor)
    register = Mock()
    monkeypatch.setattr(warm_broker.atexit, "register", register)
    for _ in range(2):
        env = {}
        assert warm_broker.learner_broker_address(env) == "/tmp/standalone-broker.sock"
        assert env[warm_broker.WARM_ENV] == "/tmp/standalone-broker.sock"
    constructor.assert_called_once_with()
    register.assert_called_once_with(constructor.return_value.close)


def test_existing_broker_is_required_without_local_fallback(monkeypatch):
    from unittest.mock import Mock

    constructor = Mock(side_effect=AssertionError("must not replace configured service"))
    monkeypatch.setattr(warm_broker, "WarmBroker", constructor)
    assert warm_broker.learner_broker_address({warm_broker.WARM_ENV: "/missing.sock"}) == "/missing.sock"
    with pytest.raises(ValueError, match="must not be empty"):
        warm_broker.learner_broker_address({warm_broker.WARM_ENV: ""})
    constructor.assert_not_called()


def test_slow_start_does_not_block_status_or_shutdown(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    class Process:
        pid = 1234

        def __init__(self, command, **kwargs):
            if command == ["slow"]:
                entered.set()
                assert release.wait(5)

        def poll(self):
            return 0

    monkeypatch.setattr(warm_broker, "warm_learner_imports", lambda: 1)
    monkeypatch.setattr(warm_broker, "WarmProcess", Process)
    broker = warm_broker.WarmBroker()
    first, second = str(uuid4()), str(uuid4())

    def start(identity, command):
        return broker.handle_request(
            {
                "id": identity,
                "action": "start",
                "request": {
                    "command": [command],
                    "env": {},
                    "cwd": "/tmp",
                },
            },
            [1, 2, 3],
        )

    try:
        start(first, "ready")
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(start, second, "slow")
            try:
                assert entered.wait(2)
                status = pool.submit(broker.handle_request, {"id": first, "action": "status"}, [])
                assert status.result(timeout=1) == {"pid": 1234, "returncode": 0}
            finally:
                release.set()
            assert pending.result(timeout=2)["returncode"] == 0
    finally:
        release.set()
        broker.close()

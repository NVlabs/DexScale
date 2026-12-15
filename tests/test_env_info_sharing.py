"""CPU-only environment-info notification and publication contracts."""

import errno
import json
import os
import queue
import struct
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from dex_scale.utils import env_info_sharing as sharing


@pytest.fixture
def path(monkeypatch, tmp_path):
    target = tmp_path / "test_env_info.json"
    monkeypatch.setattr(sharing.EnvInfoSharing, "_get_info_path", lambda _: target)
    return target


def publish(config="/task/agent.yaml", **extra):
    return sharing.EnvInfoSharing.save_env_info(
        "test", (27,), (8,), config,
        {"is_dict": True, "keys": {"policy": {"shape": (27,), "dtype": "float32"}}},
        state_shape={"critic": (32,)},
        info_tensor_specs={"success": {"shape": (1,), "dtype": "bool"}},
        obs_groups={"obs": ["policy"]},
        obs_space_shapes={"policy": (27,)},
        builds={"dex_scale": "test-revision"}, **extra,
    )


def test_concurrent_first_writer_wins_without_partial_publication(monkeypatch, path):
    writers = 4
    barrier = threading.Barrier(writers)
    original_dump = sharing.json.dump

    def simultaneous_dump(*args, **kwargs):
        barrier.wait(timeout=3)
        assert not path.exists(), "Metadata must not be published before serialization"
        barrier.wait(timeout=3)
        return original_dump(*args, **kwargs)

    monkeypatch.setattr(sharing.json, "dump", simultaneous_dump)
    with ThreadPoolExecutor(max_workers=writers) as executor:
        futures = [executor.submit(publish, f"/task/agent_{i}.yaml") for i in range(writers)]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(future.result(timeout=5))
            except Exception as error:
                outcomes.append(error)
    assert outcomes.count(True) == 1, outcomes
    assert outcomes.count(False) == writers - 1, outcomes
    result = sharing.EnvInfoSharing.try_load_env_info("test")
    winner = outcomes.index(True)
    assert len(result) == 11
    assert result[:3] == ((27,), (8,), f"/task/agent_{winner}.yaml")
    assert result[4] == {"critic": (32,)}
    assert result[6]["success"]["shape"] == (1,)
    assert result[7:9] == ({"obs": ["policy"]}, {"policy": (27,)})
    assert result[10] == {"dex_scale": "test-revision"}
    assert list(path.parent.iterdir()) == [path]


def test_failed_serialization_does_not_publish_or_leave_staging_file(path):
    with pytest.raises(TypeError):
        publish(extras={"bad": object()})
    assert list(path.parent.iterdir()) == []


def test_successful_existing_metadata_does_not_allocate_watch(monkeypatch, path):
    assert publish()
    monkeypatch.setattr(sharing, "_watch_env_info_file", lambda _: pytest.fail("Unexpected watch"))
    assert sharing.EnvInfoSharing.wait_for_env_info("test")[2] == "/task/agent.yaml"
    original_bytes = path.read_bytes()
    assert not publish("/different.yaml")
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("timeout", [0, -1])
def test_nonpositive_timeout_never_reads_or_allocates_watch(monkeypatch, path, timeout):
    assert publish()
    monkeypatch.setattr(sharing.EnvInfoSharing, "try_load_env_info", lambda _: pytest.fail("Unexpected read"))
    monkeypatch.setattr(sharing, "_watch_env_info_file", lambda _: pytest.fail("Unexpected watch"))
    with pytest.raises(TimeoutError):
        sharing.EnvInfoSharing.wait_for_env_info("test", timeout=timeout)


def test_publication_before_watch_registration_is_found_by_recheck(monkeypatch, path):
    original_watch = sharing._watch_env_info_file

    @contextmanager
    def racing_watch(target):
        assert publish()
        with original_watch(target) as fd:
            yield fd

    monkeypatch.setattr(sharing, "_watch_env_info_file", racing_watch)
    monkeypatch.setattr(sharing, "_wait_for_env_info_event", lambda *args: pytest.fail("Missed registration recheck"))
    assert sharing.EnvInfoSharing.wait_for_env_info("test", timeout=1)[2] == "/task/agent.yaml"


def test_one_publication_wakes_all_readers_and_closes_each_watch(monkeypatch, path):
    ready = queue.Queue()
    fds = []
    original_watch = sharing._watch_env_info_file

    @contextmanager
    def tracked_watch(target):
        with original_watch(target) as fd:
            fds.append(fd)
            ready.put(fd)
            yield fd

    monkeypatch.setattr(sharing, "_watch_env_info_file", tracked_watch)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(sharing.EnvInfoSharing.wait_for_env_info, "test", 3) for _ in range(4)]
        for _ in futures:
            try:
                ready.get(timeout=3)
            except queue.Empty:
                # Surface startup failures instead of masking them as missing readiness.
                for future in futures:
                    if future.done():
                        future.result()
                raise
        assert publish()
        results = [future.result(timeout=3) for future in futures]
    assert all(result[2] == "/task/agent.yaml" for result in results)
    assert len(set(fds)) == 4
    for fd in fds:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(fd)


@pytest.mark.parametrize("method", ["rename", "direct_write"])
def test_legacy_publication_notifications(path, method):
    with sharing._watch_env_info_file(path) as fd:
        metadata = {"obs_shape": [27], "action_shape": [8], "config_path": "/legacy.yaml"}
        if method == "rename":
            staging = path.with_suffix(".old-tmp")
            staging.write_text(json.dumps(metadata))
            staging.rename(path)
        else:
            path.write_text(json.dumps(metadata))
        assert sharing._wait_for_env_info_event(fd, path, timeout=1)
        assert sharing.EnvInfoSharing.try_load_env_info("test")[2] == "/legacy.yaml"


def test_timeout_closes_watch_even_with_unrelated_events(monkeypatch, path):
    original_watch = sharing._watch_env_info_file
    fds = []
    stop = threading.Event()

    @contextmanager
    def tracked_watch(target):
        with original_watch(target) as fd:
            fds.append(fd)
            yield fd

    def unrelated_writer():
        while not stop.wait(0.003):
            other = path.with_name("other.json")
            other.write_text("{}")

    monkeypatch.setattr(sharing, "_watch_env_info_file", tracked_watch)
    writer = threading.Thread(target=unrelated_writer)
    writer.start()
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="not ready after 0.05s"):
            sharing.EnvInfoSharing.wait_for_env_info("test", timeout=0.05)
    finally:
        stop.set()
        writer.join(timeout=1)
    assert time.monotonic() - started < 1
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(fds[0])


def test_missing_parent_watch_failure_closes_fd(tmp_path):
    before = set(Path("/proc/self/fd").iterdir())
    with pytest.raises(OSError, match="Cannot watch environment-info directory") as error:
        with sharing._watch_env_info_file(tmp_path / "missing" / "env_info.json"):
            pytest.fail("Unexpected watch success")
    assert error.value.errno == errno.ENOENT
    assert set(Path("/proc/self/fd").iterdir()) == before


def test_parent_watch_invalidation_fails_and_closes_fd(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    with pytest.raises(RuntimeError, match="watch was invalidated"):
        with sharing._watch_env_info_file(parent / "env_info.json") as fd:
            parent.rmdir()
            sharing._wait_for_env_info_event(fd, parent / "env_info.json", timeout=1)
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(fd)


def test_event_overflow_rechecks_target(monkeypatch, path):
    event = struct.pack("iIII", -1, sharing._IN_Q_OVERFLOW, 0, 0)
    poller = SimpleNamespace(register=lambda *args: None, poll=lambda timeout: [(12, sharing.select.POLLIN)])
    monkeypatch.setattr(sharing.select, "poll", lambda: poller)
    monkeypatch.setattr(sharing.os, "read", lambda *args: event)
    assert sharing._wait_for_env_info_event(12, path, timeout=1)


def test_progress_uses_monotonic_deadline_without_periodic_file_reads(monkeypatch, path, capsys):
    now = 0.0
    reads = []
    waits = []

    @contextmanager
    def fake_watch(target):
        yield 12

    def wait_event(fd, target, timeout):
        nonlocal now
        waits.append(timeout)
        now += timeout
        return False

    def load(_):
        reads.append(now)
        return None

    monkeypatch.setattr(sharing, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(sharing, "_watch_env_info_file", fake_watch)
    monkeypatch.setattr(sharing, "_wait_for_env_info_event", wait_event)
    monkeypatch.setattr(sharing.EnvInfoSharing, "try_load_env_info", load)
    with pytest.raises(TimeoutError):
        sharing.EnvInfoSharing.wait_for_env_info("test", timeout=25)
    assert waits == [10, 10, 5]
    assert reads == [0, 0]
    assert capsys.readouterr().out.count("Still waiting for env info") == 2


@pytest.mark.parametrize("incomplete_first", [False, True])
def test_missing_or_incomplete_metadata_times_out(path, incomplete_first):
    if incomplete_first:
        path.write_text(json.dumps({"obs_shape": [27], "action_shape": [8]}))
    with pytest.raises(TimeoutError, match="Environment info not ready after 0.02s"):
        sharing.EnvInfoSharing.wait_for_env_info("test", timeout=0.02)


def test_incomplete_metadata_can_be_completed_after_watch_registration(monkeypatch, path):
    path.write_text(json.dumps({"obs_shape": [27], "action_shape": [8]}))
    ready = threading.Event()
    original_load = sharing.EnvInfoSharing.try_load_env_info
    reads = 0

    def tracked_load(name):
        nonlocal reads
        result = original_load(name)
        reads += 1
        if reads == 2:
            ready.set()
        return result

    monkeypatch.setattr(sharing.EnvInfoSharing, "try_load_env_info", tracked_load)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(sharing.EnvInfoSharing.wait_for_env_info, "test", 2)
        assert ready.wait(timeout=2)
        path.write_text(json.dumps({"obs_shape": [27], "action_shape": [8], "config_path": "/repaired.yaml"}))
        assert result.result(timeout=2)[2] == "/repaired.yaml"


def test_watch_descriptor_exhaustion_fails_clearly(monkeypatch, path):
    def init(_):
        sharing.ctypes.set_errno(errno.EMFILE)
        return -1

    def add_watch(*args):
        pytest.fail("Must not register a watch without a descriptor")

    monkeypatch.setattr(sharing.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(
        inotify_init1=init, inotify_add_watch=add_watch,
    ))
    with pytest.raises(OSError, match="Cannot create environment-info watch") as error:
        sharing.EnvInfoSharing.wait_for_env_info("test", timeout=1)
    assert error.value.errno == errno.EMFILE



def test_notification_accepts_high_watch_descriptor_in_isolated_process(tmp_path):
    script = textwrap.dedent("""
        import fcntl
        import os
        import resource
        import sys
        from pathlib import Path
        from dex_scale.utils import env_info_sharing as sharing

        original_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
        minimum_limit = 1101
        if original_limit[1] != resource.RLIM_INFINITY and original_limit[1] < minimum_limit:
            sys.exit(77)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (max(original_limit[0], minimum_limit), original_limit[1]))
            path = Path(sys.argv[1]) / "metadata.json"
            with sharing._watch_env_info_file(path) as fd:
                high_fd = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, minimum_limit - 1)
                try:
                    assert high_fd >= 1100
                    path.write_text("{}")
                    assert sharing._wait_for_env_info_event(high_fd, path, timeout=1)
                    assert not sharing._wait_for_env_info_event(high_fd, path, timeout=0.01)
                finally:
                    os.close(high_fd)
            for closed_fd in (fd, high_fd):
                try:
                    os.fstat(closed_fd)
                except OSError:
                    pass
                else:
                    raise AssertionError(f"Leaked descriptor {closed_fd}")
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, original_limit)
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == original_limit
    """)
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=5)
    if result.returncode == 77:
        pytest.skip("The hard descriptor limit does not allow descriptors above FD_SETSIZE")
    assert result.returncode == 0, result.stdout + result.stderr



def test_poll_wait_rounds_up_submillisecond_deadline(monkeypatch, path):
    waits = []
    poller = SimpleNamespace(register=lambda *args: None, poll=lambda timeout: waits.append(timeout) or [])
    monkeypatch.setattr(sharing.select, "poll", lambda: poller)
    monkeypatch.setattr(sharing, "time", SimpleNamespace(monotonic=lambda: 0))
    assert not sharing._wait_for_env_info_event(12, path, timeout=0.0001)
    assert waits == [1], "A positive deadline must not become a zero-timeout polling loop"


@pytest.mark.parametrize('field,value', [
    ('obs_shape', [28]), ('action_shape', [9]), ('state_shape', {'critic': [33]}),
    ('obs_groups', {'obs': ['different']}),
    ('obs_space_shapes', {'policy': [28]}),
    ('obs_shape_metadata', {'is_dict': False, 'keys': {}}),
])
def test_joining_collector_rejects_schema_mismatch_without_replacing_publication(path, field, value):
    publish()
    recorded = json.loads(path.read_text())
    recorded[field] = value
    path.write_text(json.dumps(recorded))
    before = path.read_bytes()
    with pytest.raises(ValueError, match=field):
        publish()
    assert path.read_bytes() == before


def test_concurrent_incompatible_collectors_cannot_publish_two_schemas(monkeypatch, path):
    barrier = threading.Barrier(2)
    original_dump = sharing.json.dump

    def simultaneous_dump(*args, **kwargs):
        barrier.wait(timeout=3)
        return original_dump(*args, **kwargs)

    monkeypatch.setattr(sharing.json, 'dump', simultaneous_dump)
    def writer(size):
        return sharing.EnvInfoSharing.save_env_info('test', (size,), (8,), '/agent.yaml', {})
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [executor.submit(writer, size) for size in (27, 28)]
        successes, failures = [], []
        for result in results:
            try:
                successes.append(result.result(timeout=5))
            except ValueError as error:
                failures.append(str(error))
    assert successes == [True]
    assert len(failures) == 1 and 'obs_shape' in failures[0]


def test_joining_collector_adopts_the_published_info_specs(path):
    """Info specs are discovered from one env step and can differ per collector; the publication wins."""
    publish()
    recorded = json.loads(path.read_text())
    recorded['info_tensor_specs'] = {'success': {'shape': [1], 'dtype': 'bool'},
                                     'new_metric': {'shape': [], 'dtype': 'float32'}}
    path.write_text(json.dumps(recorded))
    before = path.read_bytes()
    adopted = {}
    assert publish(adopted=adopted) is False
    assert adopted == recorded['info_tensor_specs']
    assert path.read_bytes() == before
    same = {}
    recorded['info_tensor_specs'] = {'success': {'shape': [1], 'dtype': 'bool'}}
    path.write_text(json.dumps(recorded))
    assert publish(adopted=same) is False and same == {}, "an identical schema adopts nothing"


@pytest.mark.parametrize('collector_first', [True, False])
def test_remote_collector_uses_authoritative_metrics_before_publication(path, collector_first):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dex_scale.rollouts.dex_rl import DexRLRollout

    specs = {'task_1/adr_num_increments': {'shape': (), 'dtype': 'float64', 'is_scalar_aggregate': True}}
    rollout = DexRLRollout({
        'task': 'remote-task', 'worker_id': 0, 'device': 'cpu',
        'buffer_name': 'test', 'config': '/task.yaml', 'published_info_specs': specs,
    })
    rollout.rollout_policy = SimpleNamespace(decision_horizon=4)
    rollout._task_metric_sources = ()
    rollout.get_env_info = Mock(return_value={'obs_shape': (3,), 'action_shape': (2,), 'info_tensor_specs': {}})
    rollout.prepare_env_info = Mock()
    if not collector_first:
        sharing.EnvInfoSharing.save_env_info('test', (3,), (2,), '/task.yaml', {}, info_tensor_specs=specs)
    rollout._share_env_info()
    assert sharing.EnvInfoSharing.try_load_env_info('test')[6] == specs
    assert rollout.info_tensor_specs == specs


def test_authoritative_metrics_refuse_an_existing_partial_publication(path):
    sharing.EnvInfoSharing.save_env_info('test', (3,), (2,), '/task.yaml', {}, info_tensor_specs={})
    with pytest.raises(ValueError, match='authoritative learner'):
        sharing.EnvInfoSharing.save_env_info(
            'test', (3,), (2,), '/task.yaml', {},
            info_tensor_specs={'success': {'shape': (), 'dtype': 'float64'}}, strict_info_specs=True)

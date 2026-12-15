"""HTTP submissions reach the worker without waiting for filesystem polling."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from dex_scale.sim_worker.http_api import DexScaleSimWorkerHTTP
from dex_scale.sim_worker.script_executor import ScriptExecutor


@pytest.fixture
def worker(tmp_path, monkeypatch):
    module = import_module("dex_scale.sim_worker.worker")
    monkeypatch.setattr(module, "_ISAAC_IMPORT_ERROR", None)
    instance = object.__new__(module.DexScaleSimWorker)
    instance.running = True
    instance.shutdown_requested = False
    instance.enable_http = True
    instance.polling_interval = 600
    instance.script_dir = tmp_path / "scripts"
    instance.completed_dir = tmp_path / "completed"
    instance.failed_dir = tmp_path / "failed"
    instance.script_dir.mkdir()
    instance.simulation_app = SimpleNamespace(update=lambda: None)
    instance.executor = ScriptExecutor(
        instance.script_dir,
        tmp_path / "completed",
        tmp_path / "failed",
        instance.simulation_app,
        None,
        enable_interrupt_trace=False,
    )
    monkeypatch.setattr(instance.executor, "release_simulation", lambda: None)
    clock = SimpleNamespace(now=1000.0, frame=0, sleeps=[], executed=[])
    monkeypatch.setattr(module.time, "time", lambda: clock.now)
    monkeypatch.setattr(module.time, "sleep", clock.sleeps.append)

    def execute(request, **kwargs):
        clock.executed.append((clock.frame, request.script_path.read_text()))
        return True

    monkeypatch.setattr(instance.executor, "execute_script", execute)
    api = DexScaleSimWorkerHTTP(instance, host="127.0.0.1", port=0)
    return instance, api.app, clock


def submit(app, name="job.py", content="pass\n"):
    with app.test_client() as client:
        response = client.post(
            "/submit",
            headers={"X-Dex-Submission-Generation": client.get("/status").get_json()["submission_generation"]},
            json={
                "script_name": name,
                "script_content": content,
                "modify_script": False,
                "reuse_sim": True,
            },
        )
    assert response.status_code == 200
    reply = response.get_json()
    assert reply["status"] == "success", reply
    return Path(reply["script_path"])


def test_http_submission_runs_on_next_frame_before_poll_deadline(worker):
    instance, app, clock = worker

    def update():
        clock.frame += 1
        if clock.frame == 1:
            submit(app)
        elif clock.frame == 3:
            instance.running = False

    instance.simulation_app.update = update
    instance.run()
    assert [frame for frame, _ in clock.executed] == [1]
    assert clock.sleeps == []


def test_submission_during_scan_is_seen_on_next_frame_without_duplicates(worker, monkeypatch):
    instance, app, clock = worker
    scan = instance.executor.scan_for_scripts
    scans = []

    def scan_then_submit():
        scan()
        scans.append(clock.frame)
        if len(scans) == 1:
            submit(app, "first.py")
        elif len(scans) == 2:
            submit(app, "second.py")

    monkeypatch.setattr(instance.executor, "scan_for_scripts", scan_then_submit)

    def update():
        clock.frame += 1
        if clock.frame == 4:
            instance.running = False

    instance.simulation_app.update = update
    instance.run()
    assert [frame for frame, _ in clock.executed] == [1, 2]
    assert scans == [0, 1, 2]


def test_filesystem_submissions_still_use_periodic_scan(worker):
    instance, _, clock = worker

    def update():
        clock.frame += 1
        if clock.frame == 1:
            (instance.script_dir / "external.py").write_text("pass\n")
        elif clock.frame == 2:
            clock.now += instance.polling_interval
        elif clock.frame == 4:
            instance.running = False

    instance.simulation_app.update = update
    instance.run()
    assert [frame for frame, _ in clock.executed] == [2]


@pytest.mark.parametrize("stop_flag", ["running", "shutdown_requested"])
def test_idle_wait_paces_application_updates_and_skips_stopping(worker, monkeypatch, stop_flag):
    instance, _, clock = worker
    started = clock.now

    def wait(timeout: float) -> bool:
        assert instance.running and not instance.shutdown_requested
        clock.now += timeout
        return False

    def update() -> None:
        clock.frame += 1
        if clock.frame == 5:
            setattr(instance, stop_flag, stop_flag == "shutdown_requested")

    monkeypatch.setattr(instance.executor.scripts_changed, "wait", wait)
    instance.simulation_app.update = update
    instance.run()
    assert clock.now - started == pytest.approx(0.4)
    assert clock.executed == []


def test_http_publication_wakes_an_idle_wait(worker, monkeypatch):
    instance, app, clock = worker
    wait = instance.executor.scripts_changed.wait
    awakened = []
    publications = []

    with ThreadPoolExecutor(max_workers=1) as publisher:

        def publish_during_wait(timeout: float) -> bool:
            publications.append(publisher.submit(submit, app))
            awakened.append(wait(timeout))
            return awakened[-1]

        def update() -> None:
            clock.frame += 1
            if clock.executed or clock.frame == 4:
                instance.running = False

        monkeypatch.setattr(instance.executor.scripts_changed, "wait", publish_during_wait)
        instance.simulation_app.update = update
        instance.run()
        for publication in publications:
            publication.result(timeout=1)

    assert awakened == [True]
    assert [frame for frame, _ in clock.executed] == [1]


def test_queued_batch_runs_without_idle_waits(worker, monkeypatch):
    instance, app, clock = worker
    for index in range(3):
        submit(app, name=f"job_{index}.py")

    def unexpected_wait(timeout: float) -> bool:
        pytest.fail("queued requests or a stopping worker must not wait")

    def update() -> None:
        clock.frame += 1
        if len(clock.executed) == 3:
            instance.running = False

    monkeypatch.setattr(instance.executor.scripts_changed, "wait", unexpected_wait)
    instance.simulation_app.update = update
    instance.run()
    assert [frame for frame, _ in clock.executed] == [0, 1, 2]


def test_idle_wait_respects_filesystem_scan_deadline(worker, monkeypatch):
    instance, _, clock = worker
    instance.polling_interval = 0.0625
    started = clock.now

    def wait(timeout: float) -> bool:
        clock.now += timeout
        return False

    def update() -> None:
        clock.frame += 1
        if clock.frame == 1:
            (instance.script_dir / "external.py").write_text("pass\n")
            clock.now += 0.03125
        elif clock.executed or clock.frame == 4:
            instance.running = False

    monkeypatch.setattr(instance.executor.scripts_changed, "wait", wait)
    instance.simulation_app.update = update
    instance.run()
    assert [frame for frame, _ in clock.executed] == [1]
    assert clock.now - started == instance.polling_interval


def test_concurrent_same_name_submissions_publish_distinct_complete_files(worker):
    instance, app, _ = worker
    bodies = [f"job_number = {index}\n" * 1000 for index in range(8)]
    with ThreadPoolExecutor(max_workers=8) as threads:
        paths = list(threads.map(lambda body: submit(app, content=body), bodies))
    assert len(set(paths)) == len(bodies)
    assert {path.read_text() for path in paths} == {"# __REUSE_SIM__\n" + body for body in bodies}
    assert len(list(instance.script_dir.iterdir())) == len(bodies)


def test_queue_scan_cannot_see_a_partially_written_http_submission(worker, monkeypatch):
    instance, app, _ = worker
    module = import_module("dex_scale.sim_worker.http_api")
    original_link = module.os.link
    publication_checks = []

    def inspect_before_publication(source, destination):
        instance.executor.scan_for_scripts()
        assert instance.executor.script_queue.empty()
        assert Path(source).read_text() == "# __REUSE_SIM__\npass\n"
        publication_checks.append(destination)
        original_link(source, destination)

    monkeypatch.setattr(module.os, "link", inspect_before_publication)
    path = submit(app)
    assert publication_checks == [path]
    instance.executor.scan_for_scripts()
    assert instance.executor.script_queue.get_nowait().script_path == path


def test_http_only_notifies_after_publication_and_leaves_queue_to_main_thread(worker):
    instance, app, _ = worker
    path = submit(app)
    assert path.read_text() == "# __REUSE_SIM__\npass\n"
    assert instance.executor.scripts_changed.is_set()
    assert instance.executor.script_queue.empty()
    assert instance.executor.queued_scripts == set()


def test_failed_publication_removes_staging_file_without_notifying(worker, monkeypatch):
    instance, app, _ = worker
    module = import_module("dex_scale.sim_worker.http_api")

    def fail_link(source, destination):
        raise OSError("publication failed")

    monkeypatch.setattr(module.os, "link", fail_link)
    with app.test_client() as client:
        response = client.post(
            "/submit",
            headers={"X-Dex-Submission-Generation": client.get("/status").get_json()["submission_generation"]},
            json={
                "script_name": "job.py",
                "script_content": "pass\n",
                "modify_script": False,
            },
        )
    assert "publication failed" in response.get_json()["message"]
    assert not instance.executor.scripts_changed.is_set()
    assert instance.executor.script_queue.empty()
    assert list(instance.script_dir.iterdir()) == []


def test_filesystem_producers_publish_complete_files_atomically(worker, monkeypatch, tmp_path):
    instance, _, _ = worker
    import os

    original_link = os.link
    published = []

    def inspect_publication(source, destination):
        assert not list(instance.script_dir.glob("*.py"))
        body = Path(source).read_text()
        assert body.startswith("# __CREATE_NEW_STAGE__\n")
        assert "--task" in body
        original_link(source, destination)
        published.append(Path(destination))

    monkeypatch.setattr(os, "link", inspect_publication)
    from dex_scale.orchestration.rollout_manager import RolloutManager

    manager = object.__new__(RolloutManager)
    manager.reuse_sim = False
    manager.reload_modules = []
    request = SimpleNamespace(dex_worker={"script_dir": str(instance.script_dir)}, worker_id=42, reload_modules=None)
    template = tmp_path / "template.py"
    template.write_text("import sys\nprint(sys.argv)\n")
    assert manager._submit_via_filesystem(request, str(template), "job.py", ["--task", "Ant"])
    assert request.script_path == str(published[0])
    assert len(published) == 1
    assert list(instance.script_dir.iterdir()) == published


@pytest.mark.parametrize('state', ['queued', 'completed', 'failed', 'unknown'])
def test_status_reports_exact_submission_on_worker(worker, state):
    instance, app, _ = worker
    instance.completed_dir = instance.executor.completed_dir
    instance.failed_dir = instance.executor.failed_dir
    name = 'unique_admission.py'
    directory = {'queued': instance.script_dir, 'completed': instance.completed_dir,
                 'failed': instance.failed_dir}.get(state)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text('pass')
    with app.test_client() as client:
        result = client.get('/status', query_string={'script_name': name})
        assert result.status_code == 200
        assert result.json['script_state'] == state
        # Similar names must not confirm another submission.
        result = client.get('/status', query_string={'script_name': 'unique.py'})
        assert result.json['script_state'] == 'unknown'


@pytest.mark.parametrize('query', [{'script_name': '../job.py'}, {'script_name': '..'}])
def test_submission_status_rejects_invalid_query(worker, query):
    instance, app, _ = worker
    instance.completed_dir = instance.executor.completed_dir
    instance.failed_dir = instance.executor.failed_dir
    with app.test_client() as client:
        assert client.get('/status', query_string=query).status_code == 400


def test_submission_status_ignores_coordinator_clock(worker):
    instance, app, _ = worker
    instance.completed_dir = instance.executor.completed_dir
    instance.failed_dir = instance.executor.failed_dir
    instance.completed_dir.mkdir(parents=True, exist_ok=True)
    marker = instance.completed_dir / 'job_20261012_101010.py'
    marker.write_text('pass')
    with app.test_client() as client:
        assert client.get('/status', query_string={'script_name': 'job.py'}).json['script_state'] == 'completed'
        query = {'script_name': 'job.py', 'since': marker.stat().st_ctime + 1}
        assert client.get('/status', query_string=query).json['script_state'] == 'completed'


def test_status_returns_error_for_renamed_submission_without_coordinator_clock(worker):
    instance, app, _ = worker
    instance.completed_dir = instance.executor.completed_dir
    instance.failed_dir = instance.executor.failed_dir
    instance.failed_dir.mkdir(exist_ok=True)
    (instance.failed_dir / 'unique_job_20261126_101010.py').write_text('pass')
    (instance.failed_dir / 'unique_job.error').write_text('ValueError: reset failed')
    with app.test_client() as client:
        body = client.get('/status', query_string={'script_name': 'unique_job.py'}).json
    assert body['script_state'] == 'failed'
    assert body['script_error'] == 'ValueError: reset failed'


@pytest.mark.parametrize("unreadable", [False, True])
def test_failed_submission_status_survives_bad_error_file(worker, monkeypatch, unreadable):
    instance, app, _ = worker
    instance.failed_dir.mkdir(exist_ok=True)
    (instance.failed_dir / "job.py").write_text("pass")
    error = instance.failed_dir / "job.error"
    error.write_bytes(b"CUDA failure: \xff")
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path == error and unreadable:
            raise PermissionError("unreadable error file")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    with app.test_client() as client:
        response = client.get("/status", query_string={"script_name": "job.py"})
    assert response.status_code == 200
    assert response.json["script_state"] == "failed"
    if unreadable:
        assert "script_error" not in response.json
    else:
        assert response.json["script_error"] == "CUDA failure: \ufffd"

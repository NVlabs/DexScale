"""OSMO downloads use explicit sources and resume each transfer, including exit-zero partial copies."""

import json
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dex_scale import cli
from dex_scale.cluster import client
from dex_scale.cluster.commands.osmo import DOWNLOAD_RUNNER, _download_args, _link_target
from dex_scale.cluster.config import DepDataset, OsmoDataset
from dex_scale.runners.download_osmo_data import download_dataset, main


class Osmo:
    def __init__(self) -> None:
        self.version = {"major": "6", "minor": "4", "revision": "0", "hash": ""}
        self.downloads: list[list[str]] = []
        self.fail = False
        self.failed_files = False
        self.run = subprocess.run

    def __call__(
        self,
        command: list[str],
        *,
        check: bool,
        capture_output: bool = False,
        text: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if command[0] == "ln":
            return self.run(command, check=check, capture_output=capture_output, text=text)
        if command == ["osmo", "version", "--format-type", "json"]:
            return subprocess.CompletedProcess(command, 0, json.dumps({"client": self.version}))
        assert command[:3] == ["osmo", "data", "download"]
        assert command[-1] == "--resume"
        self.downloads.append(command)
        content = Path(command[4]) / "data"
        content.mkdir(exist_ok=True)
        (content / "sample").write_text("partial" if self.fail or self.failed_files else "complete")
        if self.fail:
            raise subprocess.CalledProcessError(1, command)
        if self.failed_files:
            print("Download Failed on files: data/sample")
        return subprocess.CompletedProcess(command, 0)


@pytest.fixture
def osmo(monkeypatch: pytest.MonkeyPatch) -> Osmo:
    fake = Osmo()
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


def test_download_command_preserves_arguments_and_layout(
    tmp_path: Path,
    osmo: Osmo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "download dir"
    link = tmp_path / "consumer" / "assets"
    uri = "s3://bucket/path with spaces/"
    args = _download_args("example", str(target), [(str(target / "example" / "data"), str(link))], uri=uri)
    # The DexScaleServer appends its port flag to every module script it runs.
    monkeypatch.setattr(sys, "argv", [DOWNLOAD_RUNNER, *args, "--dex_server_port", "9000"])
    main()
    assert osmo.downloads == [["osmo", "data", "download", uri, str(target / "example"), "--resume"]]
    assert (link / "sample").read_text() == "complete"
    assert (target / "example" / ".dex_scale_download_source").read_text() == uri + "\n"
    assert not (target / "example" / ".dex_scale_download_complete").exists()


def test_a_root_target_keeps_link_paths_consistent_with_the_runner() -> None:
    downloaded = _link_target("/", "example", "data")
    assert downloaded == str(Path("/") / "example" / "data")
    args = _download_args("example", "/", [(downloaded, "/consumer/assets")], uri="s3://bucket/data/")
    assert args[-3:] == ["--link", "/example/data", "/consumer/assets"]


@pytest.mark.parametrize("version", [("5", "9"), ("6", "3"), ("7", "0")])
def test_unsupported_cli_fails_before_download(tmp_path: Path, osmo: Osmo, version: tuple[str, str]) -> None:
    osmo.version["major"], osmo.version["minor"] = version
    with pytest.raises(RuntimeError, match="OSMO CLI 6.4"):
        download_dataset("example", "s3://bucket/data/", tmp_path, links=[])
    assert not osmo.downloads
    assert not (tmp_path / "example").exists()


@pytest.mark.parametrize("failure", ["timeout", "missing", "exit", "json", "fields"])
def test_version_lookup_is_bounded_and_explains_how_to_check_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def failed_version(
        command: list[str], *, check: bool, capture_output: bool, text: bool, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        assert command == ["osmo", "version", "--format-type", "json"]
        assert timeout == 30
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 30)
        if failure == "missing":
            raise FileNotFoundError("osmo")
        if failure == "exit":
            raise subprocess.CalledProcessError(1, command, stderr="authentication required")
        if failure == "json":
            return subprocess.CompletedProcess(command, 0, "service unavailable")
        return subprocess.CompletedProcess(command, 0, '{"client": {}}')

    monkeypatch.setattr(subprocess, "run", failed_version)
    with pytest.raises(RuntimeError, match=r"OSMO CLI.*osmo version --format-type json"):
        download_dataset("example", "s3://bucket/data/", tmp_path, links=[])
    assert not (tmp_path / "example").exists()


@pytest.mark.parametrize("old_marker", [False, True])
def test_exit_zero_with_failed_files_is_resumed_on_the_next_call(
    tmp_path: Path, osmo: Osmo, capsys: pytest.CaptureFixture[str], old_marker: bool
) -> None:
    uri = "s3://bucket/data/"
    destination = tmp_path / "example"
    if old_marker:
        destination.mkdir()
        (destination / ".dex_scale_download_source").write_text(uri + "\n")
        (destination / ".dex_scale_download_complete").touch()
    osmo.failed_files = True
    download_dataset("example", uri, tmp_path, links=[])
    assert (destination / "data" / "sample").read_text() == "partial"
    first_output = capsys.readouterr().out
    assert "Download Failed on files" in first_output
    assert "complete" not in first_output.lower()

    osmo.failed_files = False
    download_dataset("example", uri, tmp_path, links=[])
    assert len(osmo.downloads) == 2
    assert all(command[-1] == "--resume" for command in osmo.downloads)
    assert (destination / "data" / "sample").read_text() == "complete"
    if not old_marker:
        assert not (destination / ".dex_scale_download_complete").exists()


@pytest.mark.parametrize("uri", ["isaac/DexTaskAssets", "--resume", "s3://", "s3://bucket/data \r", "s3://a\nb"])
def test_a_value_that_is_not_a_storage_uri_is_refused(tmp_path: Path, osmo: Osmo, uri: str) -> None:
    with pytest.raises(ValueError, match="storage URI"):
        download_dataset("example", uri, tmp_path, links=[])
    assert not osmo.downloads


def test_partial_download_retries_and_subsequent_calls_still_resume(tmp_path: Path, osmo: Osmo) -> None:
    uri = "s3://bucket/data/"
    marker = tmp_path / "example" / ".dex_scale_download_complete"
    osmo.fail = True
    with pytest.raises(subprocess.CalledProcessError):
        download_dataset("example", uri, tmp_path, links=[])
    assert not marker.exists()
    assert (tmp_path / "example" / "data" / "sample").read_text() == "partial"
    osmo.fail = False
    download_dataset("example", uri, tmp_path, links=[])
    download_dataset("example", uri, tmp_path, links=[])
    assert len(osmo.downloads) == 3
    assert (tmp_path / "example" / "data" / "sample").read_text() == "complete"
    with pytest.raises(RuntimeError, match="holds data from 's3://bucket/data/'"):
        download_dataset("example", "s3://other/data/", tmp_path, links=[])
    assert len(osmo.downloads) == 3


def test_an_interrupted_download_is_not_resumed_from_another_source(tmp_path: Path, osmo: Osmo) -> None:
    osmo.fail = True
    with pytest.raises(subprocess.CalledProcessError):
        download_dataset("example", "s3://bucket/a/", tmp_path, links=[])
    osmo.fail = False
    with pytest.raises(RuntimeError, match="holds data from 's3://bucket/a/'"):
        download_dataset("example", "s3://bucket/b/", tmp_path, links=[])
    assert len(osmo.downloads) == 1
    assert not (tmp_path / "example" / ".dex_scale_download_complete").exists()


def test_the_source_record_is_compared_exactly(tmp_path: Path, osmo: Osmo) -> None:
    download_dataset("example", "s3://bucket/data/ ", tmp_path, links=[])
    with pytest.raises(RuntimeError, match="holds data from 's3://bucket/data/ '"):
        download_dataset("example", "s3://bucket/data/", tmp_path, links=[])
    download_dataset("example", "s3://bucket/data/ ", tmp_path, links=[])
    assert len(osmo.downloads) == 2


@pytest.mark.parametrize("second_uri", ["s3://bucket/data/", "s3://other/data/"])
def test_a_concurrent_runner_waits_for_the_transfer_into_its_destination(
    tmp_path: Path,
    osmo: Osmo,
    monkeypatch: pytest.MonkeyPatch,
    second_uri: str,
) -> None:
    transfers_entered: list[list[str]] = []
    first_in_transfer = threading.Event()
    release = threading.Event()

    def held_transfer(command: list[str], **kwargs: bool) -> subprocess.CompletedProcess[str]:
        if command[:3] == ["osmo", "data", "download"]:
            transfers_entered.append(command)
            first_in_transfer.set()
            assert release.wait(5)
        return osmo(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", held_transfer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(download_dataset, "example", "s3://bucket/data/", tmp_path, links=[])
        assert first_in_transfer.wait(5)
        second = pool.submit(download_dataset, "example", second_uri, tmp_path, links=[])
        time.sleep(0.2)
        assert len(transfers_entered) == 1
        release.set()
        first.result()
        if second_uri == "s3://bucket/data/":
            second.result()
        else:
            with pytest.raises(RuntimeError, match="holds data from 's3://bucket/data/'"):
                second.result()
    assert len(osmo.downloads) == (2 if second_uri == "s3://bucket/data/" else 1)


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "../example", "-assets"])
def test_a_dataset_name_that_is_not_one_directory_is_refused(tmp_path: Path, osmo: Osmo, name: str) -> None:
    with pytest.raises(ValueError, match="Dataset name must be one directory name"):
        download_dataset(name, "s3://bucket/data/", tmp_path, links=[])
    assert not osmo.downloads


@pytest.mark.parametrize("target", ["data", "/data/../other"])
def test_a_relative_or_parent_referencing_target_is_refused(tmp_path: Path, osmo: Osmo, target: str) -> None:
    with pytest.raises(ValueError, match="absolute path without '..'"):
        download_dataset("example", "s3://bucket/data/", Path(target), links=[])
    assert not osmo.downloads


def test_a_source_record_without_a_newline_is_reported_whole(tmp_path: Path, osmo: Osmo) -> None:
    (tmp_path / "example").mkdir()
    (tmp_path / "example" / ".dex_scale_download_source").write_text("s3://bucket/a/")
    with pytest.raises(RuntimeError, match="holds data from 's3://bucket/a/'"):
        download_dataset("example", "s3://bucket/b/", tmp_path, links=[])
    assert not osmo.downloads


def test_data_without_a_source_record_is_refused(tmp_path: Path, osmo: Osmo) -> None:
    (tmp_path / "example").mkdir()
    (tmp_path / "example" / "old").write_text("unknown origin")
    with pytest.raises(RuntimeError, match="unrecorded source"):
        download_dataset("example", "s3://bucket/data/", tmp_path, links=[])
    assert not osmo.downloads


def test_a_symlink_to_a_path_missing_from_the_download_fails(tmp_path: Path, osmo: Osmo) -> None:
    link = tmp_path / "consumer" / "assets"
    download_dataset("example", "s3://bucket/data/", tmp_path, links=[])
    with pytest.raises(FileNotFoundError, match="missing_subdir"):
        download_dataset(
            "example", "s3://bucket/data/", tmp_path, links=[(tmp_path / "example" / "missing_subdir", link)]
        )
    assert not link.is_symlink()


@pytest.mark.parametrize("model", [OsmoDataset, DepDataset])
def test_dataset_requires_source_uri(model: type[OsmoDataset] | type[DepDataset]) -> None:
    with pytest.raises(ValueError, match="uri"):
        model(name="example", symlink_relative="data")


@pytest.mark.parametrize("model", [OsmoDataset, DepDataset])
@pytest.mark.parametrize("path", ["../../etc", "/etc", "data/../etc", ""])
def test_dataset_symlink_subpath_stays_inside_the_download(
    model: type[OsmoDataset] | type[DepDataset], path: str
) -> None:
    fields = {"symlink_relative": "data"} if model is DepDataset else {}
    with pytest.raises(ValueError, match="symlink_subpath.*relative path without"):
        model(name="example", uri="s3://bucket/data/", symlink_subpath=path, **fields)


@pytest.mark.parametrize("path", ["../../etc", "/etc", "data/../etc", ""])
def test_dependency_symlink_stays_inside_its_dependency(path: str) -> None:
    with pytest.raises(ValueError, match="symlink_relative.*relative path without"):
        DepDataset(name="example", uri="s3://bucket/data/", symlink_relative=path)


@pytest.mark.parametrize("path", ["data", "../../etc", "/data/../etc", ""])
def test_dataset_consumer_symlink_is_absolute(path: str) -> None:
    with pytest.raises(ValueError, match="symlink_to.*absolute path without"):
        OsmoDataset(name="example", uri="s3://bucket/data/", symlink_to=path)


@pytest.mark.parametrize("flag,value", [("--symlink_subpath", "../../etc"), ("--symlink_to", "relative")])
def test_invalid_symlink_cli_paths_fail_before_contacting_servers(
    monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    monkeypatch.setattr(client, "DexScaleClient", lambda *args, **kwargs: pytest.fail("contacted a server"))
    with pytest.raises(SystemExit, match="symlink"):
        cli.main(["osmo", "dataset", "example", "--uri", "s3://bucket/data/", "--servers", "node-a:1", flag, value])


@pytest.mark.parametrize("bad_path", ["outside", "parent", "relative_target", "relative_link"])
def test_invalid_runner_links_fail_before_download(
    tmp_path: Path, osmo: Osmo, monkeypatch: pytest.MonkeyPatch, bad_path: str
) -> None:
    monkeypatch.chdir(tmp_path)
    downloaded = tmp_path / "example" / "data"
    link = tmp_path / "consumer" / "assets"
    if bad_path == "outside":
        downloaded = tmp_path / "elsewhere"
    elif bad_path == "parent":
        downloaded = tmp_path / "example" / ".." / "elsewhere"
    elif bad_path == "relative_target":
        downloaded = Path("example/data")
    elif bad_path == "relative_link":
        link = Path("consumer/assets")
    with pytest.raises(ValueError, match="(downloaded path|symlink)"):
        download_dataset("example", "s3://bucket/data/", tmp_path, links=[(downloaded, link)])
    assert not osmo.downloads


class _RefusingClient:
    def __init__(self, server: str, timeout: float) -> None:
        self.server = server

    def run_script(self, script_path: str, args: list[str], name: str, **kwargs) -> dict:
        if self.server == "node-b:2":
            return {"status": "error", "message": "module not found"}
        if self.server == "node-c:3":
            raise client.DexScaleClientError("read timed out", self.server)
        if self.server == "node-d:4":
            raise client.DexScaleClientError("forbidden", self.server, status_code=403)
        return {"status": "success", "process": {"name": name, "job_id": f"job-{name}"}}


def test_osmo_dataset_fails_when_a_server_does_not_start_the_download(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "DexScaleClient", _RefusingClient)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["osmo", "dataset", "example", "--uri", "s3://bucket/data/", "--servers", "node-a:1", "node-b:2"])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "Submitted: osmo_dataset_example_0" in out
    assert "Not started: module not found" in out
    assert "Download submitted on node-a:1" in out


def test_osmo_dataset_reports_a_lost_reply_as_unconfirmed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "DexScaleClient", _RefusingClient)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["osmo", "dataset", "my data", "--uri", "s3://bucket/data/", "--servers", "node-c:3"])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "Submission unconfirmed: [node-c:3] read timed out" in out
    assert "check before retrying: dex_scale logs 'osmo_dataset_my data_0' --servers node-c:3" in out
    assert "Not started" not in out


def test_osmo_dataset_does_not_wait_when_every_server_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "DexScaleClient", _RefusingClient)
    monkeypatch.setattr(time, "sleep", pytest.fail)
    with pytest.raises(SystemExit):
        cli.main(
            [
                "osmo",
                "dataset",
                "example",
                "--uri",
                "s3://bucket/data/",
                "--servers",
                "node-b:2",
                "node-d:4",
                "--wait",
                "60",
            ]
        )
    out = capsys.readouterr().out
    assert "Refused: [node-d:4] forbidden" in out
    assert "unconfirmed" not in out


def test_the_missing_servers_hint_quotes_its_values(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "discover_servers", lambda: ["node-a:1"])
    uri = "s3://bucket/path with spaces/"
    with pytest.raises(SystemExit):
        cli.main(["osmo", "dataset", "example", "--uri", uri, "--symlink_to", "/repo/my data"])
    out = capsys.readouterr().out
    assert f"--uri {shlex.quote(uri)} " in out
    assert "--symlink_to '/repo/my data'" in out


@pytest.mark.parametrize("model", [OsmoDataset, DepDataset])
@pytest.mark.parametrize("target", ["data", ".", "", "/data/staging/..", "/data/../other"])
def test_a_dataset_target_must_be_absolute_without_parent_references(
    model: type[OsmoDataset] | type[DepDataset], target: str
) -> None:
    fields = {"symlink_relative": "data"} if model is DepDataset else {}
    with pytest.raises(ValueError, match="absolute path without '..'"):
        model(name="example", uri="s3://bucket/data/", target=target, **fields)


@pytest.mark.parametrize("model", [OsmoDataset, DepDataset])
@pytest.mark.parametrize("uri", ["isaac/DexTaskAssets", "", "--uri=s3://bucket/data/"])
def test_a_dataset_uri_must_be_a_storage_uri_at_config_load(
    model: type[OsmoDataset] | type[DepDataset], uri: str
) -> None:
    fields = {"symlink_relative": "data"} if model is DepDataset else {}
    with pytest.raises(ValueError, match="Expected a storage URI"):
        model(name="example", uri=uri, **fields)


@pytest.mark.parametrize("model", [OsmoDataset, DepDataset])
@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "../example", "-assets"])
def test_dataset_name_is_validated_when_config_loads(model: type[OsmoDataset] | type[DepDataset], name: str) -> None:
    fields = {"symlink_relative": "data"} if model is DepDataset else {}
    with pytest.raises(ValueError, match="Dataset name must be one directory name"):
        model(name=name, uri="s3://bucket/data/", **fields)


@pytest.mark.parametrize(
    ("name", "uri", "target", "match"),
    [
        ("../other", "s3://bucket/data/", "/workspace", "one directory name"),
        ("example", "bare-dataset", "/workspace", "storage URI"),
        ("example", "s3://bucket/data/", "relative", "absolute path"),
        ("example", "s3://bucket/data/", "", "absolute path"),
        ("example", "s3://bucket/data/", "/data/../other", "absolute path"),
    ],
)
def test_dataset_cli_validates_all_inputs_before_contacting_servers(
    monkeypatch: pytest.MonkeyPatch, name: str, uri: str, target: str, match: str
) -> None:
    monkeypatch.setattr(client, "DexScaleClient", lambda *args, **kwargs: pytest.fail("contacted a server"))
    with pytest.raises(SystemExit, match=match):
        cli.main(["osmo", "dataset", name, "--uri", uri, "--target", target, "--servers", "node-a:1", "node-b:2"])


def test_older_server_accepts_download_without_job_id(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class OlderClient(_RefusingClient):
        def run_script(self, script_path: str, args: list[str], name: str, **kwargs) -> dict:
            return {"status": "success", "process": {"name": name, "running": True}}

    monkeypatch.setattr(client, "DexScaleClient", OlderClient)
    with pytest.raises(SystemExit) as result:
        cli.main(["osmo", "dataset", "example", "--uri", "s3://bucket/data/", "--servers", "node-a:1"])
    assert result.value.code == 0
    assert "Submitted: osmo_dataset_example_0" in capsys.readouterr().out


def test_setup_shares_a_download_and_publishes_both_consumer_links(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from dex_scale.cluster.commands import osmo as osmo_commands
    from dex_scale.cluster.commands import setup

    submissions = []

    class DatasetClient(_RefusingClient):
        def run_script(self, script_path: str, args: list[str], name: str, **kwargs) -> dict:
            submissions.append((self.server, script_path, args, name))
            return {"status": "success", "process": {"name": name}}

    datasets = [
        OsmoDataset(name="example", uri="s3://bucket/data/", target="/data", symlink_to="/one/assets"),
        OsmoDataset(name="example", uri="s3://bucket/data/", target="/data/", symlink_to="/two/assets"),
    ]
    monkeypatch.setattr(setup, "DexScaleClient", DatasetClient)
    monkeypatch.setattr(osmo_commands, "wait_for_script", lambda *args, **kwargs: {"running": False, "return_code": 0})
    setup._provision_osmo_datasets(SimpleNamespace(all_osmo_datasets=lambda: datasets), ["node-a:1", "node-b:2"])
    assert len(submissions) == 2
    assert {server for server, _, _, _ in submissions} == {"node-a:1", "node-b:2"}
    for _server, runner, args, name in submissions:
        assert name.startswith("osmo_dataset_example_")
        assert runner == DOWNLOAD_RUNNER
        assert args == [
            "example",
            "--uri",
            "s3://bucket/data/",
            "--target",
            "/data",
            "--link",
            "/data/example",
            "/one/assets",
            "--link",
            "/data/example",
            "/two/assets",
        ]


def test_setup_rejects_conflicting_sources_before_any_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from dex_scale.cluster.commands import setup

    datasets = [
        OsmoDataset(name="example", uri="s3://bucket/a/", target="/data"),
        OsmoDataset(name="example", uri="s3://bucket/b/", target="/data/"),
    ]
    monkeypatch.setattr(setup, "DexScaleClient", lambda *args, **kwargs: pytest.fail("contacted a server"))
    with pytest.raises(ValueError, match="two sources"):
        setup._provision_osmo_datasets(SimpleNamespace(all_osmo_datasets=lambda: datasets), ["node-a:1"])


def test_setup_does_not_accept_a_failed_dataset_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from dex_scale.cluster.commands import osmo as osmo_commands
    from dex_scale.cluster.commands import setup

    stops: list[tuple[str, str]] = []

    class DatasetClient(_RefusingClient):
        def script_status(self, name: str) -> dict:
            return {"script": {"name": name, "job_id": f"job-{name}", "running": False}}

        def stop_script(self, name: str, *, job_id: str) -> dict:
            stops.append((name, job_id))
            return {"status": "success"}

    datasets = [OsmoDataset(name="example", uri="s3://bucket/a/", target="/data")]
    monkeypatch.setattr(setup, "DexScaleClient", DatasetClient)
    monkeypatch.setattr(
        osmo_commands,
        "wait_for_script",
        lambda client, name, **kwargs: {"job_id": f"job-{name}", "running": False, "return_code": 1},
    )
    with pytest.raises(client.DexScaleClientError, match="failed"):
        setup._provision_osmo_datasets(SimpleNamespace(all_osmo_datasets=lambda: datasets), ["node-a:1"])
    assert stops == [("osmo_dataset_example_0", "job-osmo_dataset_example_0")]


def test_option_looking_dataset_name_is_refused_before_direct_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.cluster.commands.osmo import run_osmo_dataset_download

    monkeypatch.setattr(client, "DexScaleClient", lambda *args, **kwargs: pytest.fail("contacted a server"))
    with pytest.raises(SystemExit, match="Dataset name"):
        run_osmo_dataset_download("-assets", ["node-a:1"], uri="s3://bucket/data/")

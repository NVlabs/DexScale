# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale server checkpoint_pull`` moves the file through OSMO 6.4 ``osmo data`` storage URIs."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import pytest

from dex_scale.cli import build_parser
from dex_scale.cluster.commands import server


@pytest.fixture
def pod(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """A pod whose upload succeeds and a local ``osmo data download`` that writes the checkpoint."""
    calls = {"snippets": [], "downloads": []}
    monkeypatch.setattr(server, "_osmo_workflow", lambda _server: ("wf-1", "task-0"))

    def fake_exec(workflow: str, task: str, entry: str) -> str:
        bash, flag, snippet = shlex.split(entry)
        assert (workflow, task, bash, flag) == ("wf-1", "task-0", "/bin/bash", "-lc")
        calls["snippets"].append(snippet)
        return "__UPLOAD_OK__\n"

    def fake_run(argv: list[str], **_kwargs) -> subprocess.CompletedProcess:
        calls["downloads"].append(argv)
        (Path(argv[-1]) / "dextrah_lstm.pth").write_bytes(b"weights")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(server, "_osmo_exec", fake_exec)
    monkeypatch.setattr(server.subprocess, "run", fake_run)
    return calls


def test_pull_uploads_and_downloads_one_fresh_prefix_with_osmo_data(pod: dict[str, list], tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "server",
            "checkpoint_pull",
            "localhost:9000",
            "exp_a",
            str(tmp_path),
            "--uri",
            "s3://bucket/pulls/",
        ]
    )

    assert server.run(args) == 0

    (snippet,) = pod["snippets"]
    (download,) = pod["downloads"]
    transfer_uri = download[3]
    assert re.fullmatch(r"s3://bucket/pulls/exp_a/[0-9a-f]{32}/", transfer_uri)
    remote_file = "/workspace/dex_scale/logs/experiments/exp_a/nn/dextrah_lstm.pth"
    assert f"osmo data upload '{transfer_uri}' '{remote_file}';" in snippet
    assert "osmo dataset" not in snippet
    assert download[:3] == ["osmo", "data", "download"] and len(download) == 5
    assert (tmp_path / "dextrah_lstm.pth").read_bytes() == b"weights"


def test_each_pull_uses_its_own_prefix(pod: dict[str, list], tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "server",
            "checkpoint_pull",
            "localhost:9000",
            "exp_a",
            str(tmp_path),
            "--uri",
            "s3://bucket/pulls",
        ]
    )

    assert server.run(args) == 0
    assert server.run(args) == 0

    first, second = (argv[3] for argv in pod["downloads"])
    assert first != second


def test_pull_requires_a_storage_uri(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["server", "checkpoint_pull", "localhost:9000", "exp_a"])
    assert "--uri" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("experiment", "uri", "match"),
    [
        ("../other", "s3://bucket/pulls/", "one directory name"),
        ("exp_a/nn", "s3://bucket/pulls/", "one directory name"),
        ("exp_a", "isaac/DexTaskAssets", "storage URI"),
    ],
)
def test_pull_refuses_a_prefix_it_cannot_keep_unique(
    pod: dict[str, list], tmp_path: Path, experiment: str, uri: str, match: str
) -> None:
    args = build_parser().parse_args(
        ["server", "checkpoint_pull", "localhost:9000", experiment, str(tmp_path), "--uri", uri]
    )

    with pytest.raises(SystemExit, match=f"^Error: .*{match}"):
        server.run(args)
    assert pod["snippets"] == [] and pod["downloads"] == []


def test_pull_quotes_the_checkpoint_path_in_both_remote_commands(pod: dict[str, list], tmp_path: Path) -> None:
    remote_file = "/workspace/it's a run/nn/dextrah_lstm.pth"
    args = build_parser().parse_args(
        [
            "server",
            "checkpoint_pull",
            "localhost:9000",
            "exp_a",
            str(tmp_path),
            "--uri",
            "s3://bucket/pulls/",
            "--checkpoint_path",
            remote_file,
        ]
    )
    assert server.run(args) == 0
    (snippet,) = pod["snippets"]
    tokens = shlex.split(snippet)
    assert tokens[tokens.index("-s") + 1] == remote_file
    assert remote_file + ";" in tokens

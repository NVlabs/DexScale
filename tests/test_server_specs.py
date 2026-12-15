"""Every server list the CLI accepts expands host:A-B and host:A,B,C into plain addresses."""

import pytest

from dex_scale.cli import build_parser
from dex_scale.cluster.helpers import expand_server_specs


@pytest.mark.parametrize(
    "specs, expected",
    [
        (["localhost:9000"], ["localhost:9000"]),
        (["localhost:8016-8018"], ["localhost:8016", "localhost:8017", "localhost:8018"]),
        (["localhost:8001,8004,8009"], ["localhost:8001", "localhost:8004", "localhost:8009"]),
        (["localhost:8001-8002,8009"], ["localhost:8001", "localhost:8002", "localhost:8009"]),
        (["host-a:8000-8001", "host-b:9000"], ["host-a:8000", "host-a:8001", "host-b:9000"]),
        (["localhost:8001-8002", "localhost:8002"], ["localhost:8001", "localhost:8002"]),
        (["10.0.0.5:8000"], ["10.0.0.5:8000"]),
    ],
)
def test_expand_server_specs(specs, expected):
    assert expand_server_specs(specs) == expected


@pytest.mark.parametrize(
    "spec",
    ["localhost", "localhost:", ":8000", "localhost:8003-8001", "localhost:abc", "localhost:0", "localhost:70000"],
)
def test_expand_server_specs_rejects_malformed(spec):
    with pytest.raises(ValueError):
        expand_server_specs([spec])


@pytest.mark.parametrize(
    "argv, attr",
    [
        (["status", "--servers", "localhost:8016-8018"], "servers"),
        (["wait_ready", "--servers", "localhost:8016-8018"], "servers"),
        (["learner", "status", "run", "--servers", "localhost:8016-8018"], "servers"),
        (["pool", "restart", "localhost:8016-8018"], "servers_pos"),
        (["pool", "restart", "--servers", "localhost:8016-8018"], "servers"),
    ],
)
def test_cli_server_lists_expand_ranges(argv, attr):
    args = build_parser().parse_args(argv)
    assert getattr(args, attr) == ["localhost:8016", "localhost:8017", "localhost:8018"]


def test_cli_rejects_a_descending_range():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["status", "--servers", "localhost:8018-8016"])

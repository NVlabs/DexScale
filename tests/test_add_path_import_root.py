"""``add_path`` puts a dependency checkout's import root on the server's and each worker's ``sys.path``."""

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from flask import Flask

from dex_scale.server.http_api import DexScaleServerHTTPAPI
from dex_scale.sim_worker.http_api import DexScaleSimWorkerHTTP


def _server_add_path(checkout: Path) -> str:
    client = DexScaleServerHTTPAPI(Mock()).app.test_client()
    return client.post("/server/add_path", json={"path": str(checkout)}).get_json()["path"]


def _worker_add_path(checkout: Path) -> str:
    client = DexScaleSimWorkerHTTP(dex_worker=Mock(), host="127.0.0.1", port=0).app.test_client()
    reply = client.post("/add_path", json={"path": str(checkout), "reload_modules": False}).get_json()
    return reply["path"]


@pytest.mark.parametrize(
    "files, import_root",
    [
        (["src/dextrah/__init__.py"], "src"),
        (["dextrah/__init__.py"], "."),
        # A switch from the src/ layout back to a root package leaves untracked files under src/.
        (["dextrah/__init__.py", "src/dextrah/assets/robot.usd", "src/dextrah/__pycache__/__init__.pyc"], "."),
        # The rule's contract where it knows no package name (see checkout_import_root): any regular
        # package under src/ wins, and anything else falls back to the checkout itself.
        (["dextrah/__init__.py", "src/dextrah/__init__.py"], "src"),
        (["dextrah/__init__.py", "src/other/__init__.py"], "src"),
        (["src/acme/tasks/__init__.py"], "."),
        (["src/custom_task.py"], "."),
        (["README.md"], "."),
    ],
)
@pytest.mark.parametrize("add_path", [_server_add_path, _worker_add_path])
def test_add_path_puts_the_checkout_import_root_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    add_path: Callable[[Path], str],
    files: list[str],
    import_root: str,
) -> None:
    for file in files:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text("")
    monkeypatch.setattr(sys, "path", list(sys.path))

    added = add_path(tmp_path)

    assert added == str(tmp_path / import_root)
    assert sys.path[0] == added


@pytest.mark.parametrize(
    "make_app, endpoint",
    [
        (lambda: DexScaleServerHTTPAPI(Mock()).app, "/server/remove_path"),
        (lambda: DexScaleSimWorkerHTTP(dex_worker=Mock(), host="127.0.0.1", port=0).app, "/remove_path"),
    ],
)
@pytest.mark.parametrize("trailing_slash", [False, True])
@pytest.mark.parametrize("reload_modules", [False, True])
def test_remove_path_preserves_modules_from_sibling_checkouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_app: Callable[[], Flask],
    endpoint: str,
    trailing_slash: bool,
    reload_modules: bool,
) -> None:
    checkout = tmp_path / "dex"
    path = str(checkout) + ("/" if trailing_slash else "")
    modules = {}
    for name, source in {
        "task_cleanup_probe": checkout / "src/dextrah/__init__.py",
        "rl_cleanup_probe": tmp_path / "dex-rl/src/dex_rl/__init__.py",
        "host_cleanup_probe": tmp_path / "dex-scale/src/other_package/__init__.py",
        "dex_scale_cleanup_probe": checkout / "src/dex_scale/__init__.py",
    }.items():
        module = ModuleType(name)
        module.__file__ = str(source)
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", [path, *sys.path])

    response = make_app().test_client().post(endpoint, json={"path": path, "reload_modules": reload_modules})

    assert response.status_code == 200
    assert path not in sys.path
    if reload_modules:
        assert "task_cleanup_probe" not in sys.modules
        assert response.get_json()["unloaded_modules"] == ["task_cleanup_probe"]
    else:
        assert sys.modules["task_cleanup_probe"] is modules["task_cleanup_probe"]
    for name in ("rl_cleanup_probe", "host_cleanup_probe", "dex_scale_cleanup_probe"):
        assert sys.modules[name] is modules[name]


@pytest.mark.parametrize(
    "make_app, endpoint",
    [
        (lambda: DexScaleServerHTTPAPI(Mock()).app, "/server/remove_path"),
        (lambda: DexScaleSimWorkerHTTP(dex_worker=Mock(), host="127.0.0.1", port=0).app, "/remove_path"),
    ],
)
@pytest.mark.parametrize("file_kind", ["relative", "replaced_by_symlink"])
def test_remove_path_uses_recorded_absolute_module_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_app: Callable[[], Flask],
    endpoint: str,
    file_kind: str,
) -> None:
    checkout = tmp_path / "dex"
    checkout.mkdir()
    module = ModuleType("cleanup_probe")
    if file_kind == "relative":
        module.__file__ = "_ops.py"
    elif file_kind == "replaced_by_symlink":
        source = checkout / "task.py"
        source.write_text("old_value = 1\n")
        module.__file__ = str(source)
        source.unlink()
        replacement = tmp_path / "replacement.py"
        replacement.write_text("new_value = 2\n")
        source.symlink_to(replacement)
    else:
        raise ValueError(f"Unknown file kind: {file_kind}")
    # Isolate module eviction, including synthetic entries from installed libraries.
    monkeypatch.setattr(sys, "modules", {**sys.modules, module.__name__: module})
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(sys, "path", [str(checkout), *sys.path])

    response = make_app().test_client().post(endpoint, json={"path": str(checkout), "reload_modules": True})

    assert response.status_code == 200
    assert str(checkout) not in sys.path
    if file_kind == "relative":
        assert sys.modules[module.__name__] is module
        assert module.__name__ not in response.get_json()["unloaded_modules"]
    elif file_kind == "replaced_by_symlink":
        assert module.__name__ not in sys.modules
        assert module.__name__ in response.get_json()["unloaded_modules"]

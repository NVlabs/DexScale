"""Cleanup imports must not leave exception tracebacks retaining their caller."""

import importlib
import importlib._bootstrap_external
import os
import sys
import weakref
from pathlib import Path

import pytest

from dex_scale.utils import isaaclab_cleanup, sim_lifecycle


@pytest.mark.parametrize("write_bytecode", [False, True])
def test_clear_process_caches_releases_caller_after_first_registry_import(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, write_bytecode: bool
) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", not write_bytecode)
    module_name = "_test_first_cleanup_registry_import"
    (tmp_path / f"{module_name}.py").write_text("registry = {}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    # Exercise a real import miss even when Python does not write bytecode.
    missing_entry = str(tmp_path / "missing_import_entry")
    monkeypatch.syspath_prepend(missing_entry)
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    cached_errors: dict[str, OSError] = {}
    missing_import_paths: list[str] = []

    class Owner:
        pass

    def cached_stat(path: str) -> os.stat_result:
        # Kit memoizes stat exception objects, whose traceback frames keep
        # importlib's callers alive even when the importer handles the miss.
        if path in cached_errors:
            raise cached_errors[path]
        try:
            return os.stat(path)
        except OSError as error:
            cached_errors[path] = error
            missing_import_paths.append(path)
            raise

    def purge_registries() -> int:
        registry = importlib.import_module(module_name).registry
        registry.clear()
        return 1

    def finish_job() -> weakref.ReferenceType[Owner]:
        owner = Owner()
        reference = weakref.ref(owner)
        purge_registries()
        sim_lifecycle.clear_process_caches()
        return reference

    monkeypatch.setattr(isaaclab_cleanup, "purge_omni_stat_cache", cached_errors.clear)
    try:
        with monkeypatch.context() as imports:
            imports.setattr(importlib._bootstrap_external, "_path_stat", cached_stat)
            reference = finish_job()
        assert missing_entry in missing_import_paths
        assert reference() is None, "A cleanup import's cached traceback retained the finished job"
        assert not cached_errors
    finally:
        sys.modules.pop(module_name, None)
        cached_errors.clear()

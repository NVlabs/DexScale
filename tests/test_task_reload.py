"""Explicit reloads use edited source and refresh selected consumer bindings."""

import importlib
import sys

import pytest

from dex_scale.utils.task_reload import reload_task_modules, validate_reload_modules, validate_task_checkout


@pytest.fixture
def task_modules(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "task_reward.py").write_text("def reward(): return 5\nold_name = 1\n")
    (tmp_path / "task_consumer.py").write_text("from task_reward import reward\n")
    importlib.import_module("task_consumer")
    yield tmp_path
    for name in ("task_reward", "task_consumer"):
        sys.modules.pop(name, None)


def test_changed_reward_and_consumer_bindings(task_modules):
    old_reward = sys.modules["task_consumer"].reward
    (task_modules / "task_reward.py").write_text("def reward(): return 7.5\n")
    revisions = reload_task_modules(["task_reward", "task_consumer"])
    assert sys.modules["task_consumer"].reward() == 7.5
    assert sys.modules["task_consumer"].reward is not old_reward
    assert not hasattr(sys.modules["task_reward"], "old_name")
    assert all(len(value) == 64 for value in revisions.values())


def test_compilation_failure_leaves_loaded_modules_unchanged(task_modules):
    (task_modules / "task_reward.py").write_text("def reward(): return 7.5\n")
    (task_modules / "task_consumer.py").write_text("invalid python!\n")
    with pytest.raises(SyntaxError):
        reload_task_modules(["task_reward", "task_consumer"])
    assert sys.modules["task_reward"].reward() == 5


def test_runtime_failure_is_not_swallowed(task_modules):
    (task_modules / "task_reward.py").write_text("raise ValueError('broken edit')\n")
    with pytest.raises(RuntimeError, match="restart the worker"):
        reload_task_modules(["task_reward", "task_consumer"])


@pytest.mark.parametrize("names", [
    "my_task", ["omni.usd"], ["torch"], ["isaaclab_isaacsim.physics.physx_manager"],
    ["my_task", "my_task"], ["x.*"], [1],
])
def test_bad_requests_rejected(names):
    with pytest.raises(ValueError):
        validate_reload_modules(names)


def test_unloaded_module_is_not_silently_ignored():
    with pytest.raises(ModuleNotFoundError):
        reload_task_modules(["not_loaded_task_module"])


def test_direct_from_import_is_refreshed_without_reexecuting_consumer(task_modules):
    (task_modules / "task_reward.py").write_text("def reward(): return 7.5\n")
    reload_task_modules(["task_reward"])
    assert sys.modules["task_consumer"].reward() == 7.5


def test_dependency_order_is_checked(task_modules):
    with pytest.raises(ValueError, match="before its consumer"):
        reload_task_modules(["task_consumer", "task_reward"])


def test_cold_worker_imports_module_once(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    counter = tmp_path / "imports.txt"
    (tmp_path / "cold_task.py").write_text(
        f"from pathlib import Path\np = Path({str(counter)!r})\n"
        "p.write_text(p.read_text() + 'x' if p.exists() else 'x')\n"
    )
    try:
        assert "cold_task" in reload_task_modules(["cold_task"])
        assert counter.read_text() == "x"
    finally:
        sys.modules.pop("cold_task", None)


def test_package_reexport_refreshed_without_package_execution(task_modules):
    import gc
    import weakref
    from types import ModuleType

    package = ModuleType("reward_exports")
    package.__path__ = []
    package.reward = sys.modules["task_reward"].reward
    original = weakref.ref(package.reward)
    sys.modules[package.__name__] = package
    try:
        (task_modules / "task_reward.py").write_text("def reward(): return 9\n")
        reload_task_modules(["task_reward"])
        assert package.reward() == 9
        assert sys.modules["task_consumer"].reward is package.reward
        gc.collect()
        assert original() is None
    finally:
        sys.modules.pop(package.__name__)


def test_removed_imported_definition_fails_loud(task_modules):
    (task_modules / "task_reward.py").write_text("replacement = 42\n")
    with pytest.raises(RuntimeError, match="still imported"):
        reload_task_modules(["task_reward"])


def test_gym_direct_cfg_reference_refreshes_and_old_class_collects(task_modules):
    import gc
    import weakref

    import gymnasium as gym

    module = sys.modules["task_reward"]
    (task_modules / "task_reward.py").write_text("class Cfg: value = 1\n")
    # Remove the old reward consumer before changing the module's declarations.
    sys.modules.pop("task_consumer")
    reload_task_modules(["task_reward"])
    old = weakref.ref(module.Cfg)
    gym.register("ReloadDirectCfg-v0", entry_point="unused:Env", kwargs={"env_cfg_entry_point": module.Cfg})
    gym.register("ReloadStringCfg-v0", entry_point="unused:Env", kwargs={"env_cfg_entry_point": "task_reward:Cfg"})
    try:
        (task_modules / "task_reward.py").write_text("class Cfg: value = 2\n")
        reload_task_modules(["task_reward"])
        assert gym.spec("ReloadDirectCfg-v0").kwargs["env_cfg_entry_point"].value == 2
        assert gym.spec("ReloadStringCfg-v0").kwargs["env_cfg_entry_point"] == "task_reward:Cfg"
        gc.collect()
        assert old() is None
    finally:
        gym.registry.pop("ReloadDirectCfg-v0")
        gym.registry.pop("ReloadStringCfg-v0")


def test_gym_callable_entry_point_refreshes_across_repeated_reloads(task_modules):
    import gc
    import weakref

    import gymnasium as gym

    module = sys.modules["task_reward"]
    gym.register("ReloadCallable-v0", entry_point=module.reward)
    try:
        for value in range(3):
            old = weakref.ref(module.reward)
            (task_modules / "task_reward.py").write_text(f"def reward(): return {value}\n")
            reload_task_modules(["task_reward"])
            assert gym.spec("ReloadCallable-v0").entry_point() == value
            gc.collect()
            assert old() is None
    finally:
        gym.registry.pop("ReloadCallable-v0")


def test_explicit_registration_reload_can_replace_a_removed_cfg(task_modules):
    import gymnasium as gym

    sys.modules.pop("task_consumer")
    (task_modules / "task_reward.py").write_text("class Cfg: value = 1\n")
    reload_task_modules(["task_reward"])
    registration = task_modules / "cfg_registration.py"
    registration.write_text(
        "import gymnasium as gym\nfrom task_reward import Cfg\n"
        "gym.register('ReplaceCfg-v0', entry_point='unused:Env', kwargs={'env_cfg_entry_point': Cfg})\n"
    )
    importlib.import_module("cfg_registration")
    try:
        (task_modules / "task_reward.py").write_text("class NewCfg: value = 2\n")
        registration.write_text(
            registration.read_text().replace("Cfg", "NewCfg").replace("ReplaceNewCfg", "ReplaceCfg")
        )
        with pytest.warns(UserWarning, match="Overriding environment"):
            reload_task_modules(["task_reward", "cfg_registration"])
        assert gym.spec("ReplaceCfg-v0").kwargs["env_cfg_entry_point"].value == 2
    finally:
        gym.registry.pop("ReplaceCfg-v0")
        sys.modules.pop("cfg_registration")


def _load_protected_from(package_dir, monkeypatch) -> None:
    """``dex_tensors`` as if imported from ``package_dir`` (through its path as given)."""
    module = type(sys)("dex_tensors")
    module.__file__ = str(package_dir / "__init__.py")
    module.__path__ = [str(package_dir)]
    monkeypatch.setitem(sys.modules, "dex_tensors", module)


@pytest.fixture
def checkout_with_loaded_package(tmp_path, monkeypatch):
    """A checkout carrying the loaded dex_tensors at src/dex_tensors."""
    checkout = tmp_path / "checkout"
    (checkout / "src" / "dex_tensors").mkdir(parents=True)
    (checkout / "src" / "dex_tensors" / "__init__.py").write_text("")
    _load_protected_from(checkout / "src" / "dex_tensors", monkeypatch)
    return checkout


@pytest.mark.parametrize(
    "changed", ["src/dex_tensors/__init__.py", "src/dex_tensors/engine/new.py", "src", "src/dex_tensors"]
)
def test_a_change_inside_at_or_above_the_loaded_package_is_refused(checkout_with_loaded_package, changed) -> None:
    with pytest.raises(ValueError, match="changes retained infrastructure 'dex_tensors'"):
        validate_task_checkout(checkout_with_loaded_package, ["src/dextrah/task.py", changed])


def test_a_change_beside_the_loaded_package_is_accepted(checkout_with_loaded_package) -> None:
    validate_task_checkout(
        checkout_with_loaded_package, ["src/dextrah/task.py", "src/dex_tensors_extra.py", "README.md"]
    )


def test_a_package_loaded_from_another_checkout_does_not_hold_this_one(tmp_path, monkeypatch) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    _load_protected_from(tmp_path / "elsewhere" / "dex_tensors", monkeypatch)
    validate_task_checkout(checkout, ["src/dex_tensors/__init__.py"])


def test_a_checkout_reached_through_an_alias_is_compared_inside_it(
    checkout_with_loaded_package, tmp_path, monkeypatch
) -> None:
    (tmp_path / "alias").symlink_to(checkout_with_loaded_package)
    _load_protected_from(tmp_path / "alias" / "src" / "dex_tensors", monkeypatch)
    with pytest.raises(ValueError, match="changes retained infrastructure"):
        validate_task_checkout(checkout_with_loaded_package, ["src/dex_tensors/__init__.py"])
    validate_task_checkout(checkout_with_loaded_package, ["README.md"])


def test_a_symlink_inside_the_loaded_package_refuses_any_update(checkout_with_loaded_package) -> None:
    checkout = checkout_with_loaded_package
    (checkout / "elsewhere.py").write_text("")
    (checkout / "src" / "dex_tensors" / "ops.py").symlink_to("../../elsewhere.py")
    with pytest.raises(ValueError, match="through or holds"):
        validate_task_checkout(checkout_with_loaded_package, ["README.md"])


@pytest.mark.parametrize("through", ["link", "dotdot"])
def test_a_package_loaded_through_a_symlink_refuses_any_update(tmp_path, monkeypatch, through) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "engines" / "v1" / "dex_tensors").mkdir(parents=True)
    (checkout / "engines" / "v1" / "dex_tensors" / "__init__.py").write_text("")
    (checkout / "engines" / "current").symlink_to("v1")
    loaded = {
        "link": checkout / "engines" / "current" / "dex_tensors",
        "dotdot": checkout / "engines" / "current" / ".." / "v1" / "dex_tensors",
    }[through]
    _load_protected_from(loaded, monkeypatch)
    with pytest.raises(ValueError, match="through or holds"):
        validate_task_checkout(checkout, ["README.md"])


def test_a_link_inside_the_checkout_to_its_root_is_walked(tmp_path, monkeypatch) -> None:
    # src -> . : the package is reached through a link git lists as the single path "src".
    checkout = tmp_path / "checkout"
    (checkout / "dex_tensors").mkdir(parents=True)
    (checkout / "dex_tensors" / "__init__.py").write_text("")
    (checkout / "src").symlink_to(".")
    _load_protected_from(checkout / "src" / "dex_tensors", monkeypatch)
    with pytest.raises(ValueError, match="through or holds"):
        validate_task_checkout(checkout, ["README.md"])


def test_a_package_reaching_the_checkout_only_through_an_outside_link_is_refused(tmp_path, monkeypatch) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "dex_tensors").mkdir(parents=True)
    (checkout / "dex_tensors" / "__init__.py").write_text("")
    (tmp_path / "engine").symlink_to(checkout / "dex_tensors")
    _load_protected_from(tmp_path / "engine", monkeypatch)
    with pytest.raises(ValueError, match="reaches this checkout only through a symlink"):
        validate_task_checkout(checkout, ["README.md"])


def test_a_protected_module_file_is_compared_as_that_file(tmp_path, monkeypatch) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "dex_tensors.py").write_text("")
    module = type(sys)("dex_tensors")
    module.__file__ = str(checkout / "dex_tensors.py")
    monkeypatch.setitem(sys.modules, "dex_tensors", module)
    with pytest.raises(ValueError, match="changes retained infrastructure"):
        validate_task_checkout(checkout, ["dex_tensors.py"])
    validate_task_checkout(checkout, ["dex_tensors_extra.py"])


def test_a_package_that_is_the_checkout_root_refuses_any_change(tmp_path, monkeypatch) -> None:
    checkout = tmp_path / "dex_tensors"
    checkout.mkdir()
    (checkout / "__init__.py").write_text("")
    _load_protected_from(checkout, monkeypatch)
    with pytest.raises(ValueError, match="changes retained infrastructure"):
        validate_task_checkout(checkout, ["README.md"])

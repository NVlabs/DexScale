"""One live IPC owner per name per process: a second constructor would unlink what
the rollouts still map."""
import pytest

from dex_scale.utils import live_owners

pytestmark = pytest.mark.replay_buffer


def test_a_second_owner_under_a_live_name_is_refused_until_the_first_unlinks():
    live_owners.refuse_if_live("bufX/shard0")                          # nothing live yet
    live_owners.register("bufX/shard0", "SharedGPUStorage")
    try:
        assert live_owners.is_live("bufX/shard0")
        with pytest.raises(RuntimeError, match="live SharedGPUStorage owner for 'bufX/shard0' already exists"):
            live_owners.refuse_if_live("bufX/shard0")
        live_owners.claim("bufX/shard1", "SharedGPUStorage")          # another shard is another owner
    finally:
        live_owners.release("bufX/shard0")
        live_owners.release("bufX/shard1")
    assert not live_owners.is_live("bufX/shard0")
    live_owners.claim("bufX/shard0", "SharedGPUStorage")              # free again after release
    live_owners.release("bufX/shard0")
    live_owners.release("never-claimed")                              # release is idempotent


def test_the_registry_survives_a_module_reload():
    """The worker's reload_modules() re-executes dex_scale modules between scripts;
    a live owner must stay registered across it."""
    import importlib
    from dex_scale.utils import live_owners
    live_owners.register("reload:probe", "probe")
    try:
        reloaded = importlib.reload(live_owners)
        assert reloaded.is_live("reload:probe")
        with pytest.raises(RuntimeError):
            reloaded.refuse_if_live("reload:probe")
    finally:
        live_owners.release("reload:probe")
    assert not live_owners.is_live("reload:probe")

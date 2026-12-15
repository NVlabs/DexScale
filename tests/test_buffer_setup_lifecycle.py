"""Storage is attached before binding; a failed setup or draw cannot publish readiness."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.buffers.logical_windows import LogicalDraw
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.core.types import TensorSpec

from dex_scale.learners import base as base_learner
from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer, WindowRead

pytestmark = pytest.mark.replay_buffer


def _storage(mode: str = "default", *, seed: int | None = None, shard_index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        role="owner",
        is_dict_obs=False,
        config=SimpleNamespace(
            timesteps=2,
            replay_buffer=BufferConfig(window_mode=mode, retention="RecycleOldest", seed=seed),
            extra_tensors=[],
        ),
        tensor_store=SimpleNamespace(get_all_tensors=lambda: {"observations": torch.zeros(2, 8, 2)}),
        slot_manager=SimpleNamespace(table=SimpleNamespace(version=np.zeros(8, dtype=np.int64))),
        device=torch.device("cpu"),
        shard_index=shard_index,
        slots_per_shard=8,
    )


def _view(gpu: SimpleNamespace) -> SharedSlotBuffer:
    return SharedSlotBuffer(gpu, specs=[TensorSpec("obs", (2,))], obs_keys=["obs"], slots=2, block=2, info_specs={})


def test_view_requires_attached_storage_and_keeps_its_declared_schema() -> None:
    gpu = _storage()
    specs = [TensorSpec("obs", (2,))]
    with pytest.raises(TypeError):
        SharedSlotBuffer(specs=specs, obs_keys=["obs"], slots=2, block=2, info_specs={})
    view = SharedSlotBuffer(gpu, specs=specs, obs_keys=["obs"], slots=2, block=2, info_specs={})
    assert view.storage is gpu and view.T == 2 and view.N == 2
    specs.append(TensorSpec("reward", ()))
    assert view.declared_keys == {"obs"}, "the caller's list cannot change a constructed view"
    view.create_from_specs([TensorSpec("obs", (2,))])
    with pytest.raises(FrozenInstanceError):
        specs[0].shape = (3,)
    with pytest.raises(ValueError, match="schema"):
        view.create_from_specs([TensorSpec("obs", (3,))])
    with pytest.raises(NotImplementedError, match="fixed schema"):
        view.create_tensor("new_field", (1,))
    view.close()
    assert view.storage is gpu, "closing a learner view does not close owner storage"


def test_metadata_rng_follows_the_torch_seed_unless_configured() -> None:
    def draws(**storage_kwargs) -> list[int]:
        return _view(_storage(**storage_kwargs))._dp_rng.integers(1 << 30, size=4).tolist()

    torch.manual_seed(7)
    first = draws()
    assert draws() == first, "the same Torch seed and shard reproduce the metadata draws"
    assert draws(shard_index=1) != first, "shards draw independent streams"
    configured = draws(seed=3)
    assert configured != first, "an explicit BufferConfig.seed overrides the Torch-derived one"
    torch.manual_seed(11)
    assert draws() != first, "the reader follows the process Torch seed"
    assert draws(seed=3) == configured, "an explicit seed is stable across Torch seeds"


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
def test_window_upload_failure_ends_the_single_active_read(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = _storage(mode)
    view = _view(gpu)
    view.finish_window_draw = Mock()
    view.finish_logical_draw = Mock()
    anchors = np.array([0, 1], dtype=np.int64)
    failure = RuntimeError("address upload failed")
    if mode == "logical":
        plan = SimpleNamespace(
            anchor_slots=anchors, versions=np.zeros(2, dtype=np.int64), device_addresses=Mock(side_effect=failure)
        )
        view.draw_logical_windows = Mock(return_value=plan)
    else:
        view.draw_window_anchors = Mock(return_value=(anchors, torch.zeros(2, dtype=torch.int64)))
        monkeypatch.setattr(torch.Tensor, "pin_memory", Mock(side_effect=failure))
    with pytest.raises(RuntimeError, match="address upload failed"):
        view.draw_anchors(UniformWindows(), 2, span=2)
    assert view._draw is None
    view.end_draw()
    if mode == "logical":
        view.finish_logical_draw.assert_called_once_with(plan)
        view.finish_window_draw.assert_not_called()
    else:
        view.finish_window_draw.assert_called_once_with(anchors, 2)
        view.finish_logical_draw.assert_not_called()
    with pytest.raises(RuntimeError, match="outside a draw"):
        view.gather(torch.zeros(2, dtype=torch.int64), torch.zeros(2, dtype=torch.int64), ["obs"])


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
def test_consumer_failure_releases_one_draw_once(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = _storage(mode)
    view = _view(gpu)
    view.finish_window_draw = Mock()
    view.finish_logical_draw = Mock()
    anchors = np.array([0, 1], dtype=np.int64)
    if mode == "logical":
        zeros = np.zeros(2, dtype=np.int64)
        plan = LogicalDraw(
            anchor_slots=anchors, starts=zeros, span=2, horizon=2,
            leased_slots=anchors, versions=zeros, address_columns=anchors[:, None],
        )
        view.draw_logical_windows = Mock(return_value=plan)
    else:
        view.draw_window_anchors = Mock(return_value=(anchors, torch.zeros(2, dtype=torch.int64)))
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
    view._gather_fields = Mock(side_effect=KeyError("missing payload"))
    starts, slots = view.draw_anchors(UniformWindows(), 2, span=2)
    assert isinstance(view._draw, WindowRead)
    with pytest.raises(RuntimeError, match="previous draw"):
        view.draw_anchors(UniformWindows(), 2, span=2)
    with pytest.raises(KeyError, match="missing payload"):
        try:
            view.gather(starts, slots, ["obs"])
        finally:
            view.end_draw()
    assert view._draw is None
    view.close()
    if mode == "logical":
        view.finish_logical_draw.assert_called_once_with(plan)
    else:
        view.finish_window_draw.assert_called_once_with(anchors, 2)


@pytest.mark.parametrize("bind_fails", [False, True])
@pytest.mark.parametrize("distributed", [False, True])
def test_setup_binds_discovered_storage_before_publishing_readiness(
    bind_fails: bool, distributed: bool, monkeypatch: pytest.MonkeyPatch, make_setup_stub
) -> None:
    events: list[str] = []
    env_info = {"obs_shape": (2,)}
    gpu = _storage()

    def seed_extras(info: dict[str, tuple[int, ...]]) -> None:
        assert info is env_info
        events.append("seed extras")

    def create_policy(info: dict) -> None:
        assert info is env_info
        assert events[-1] == "seed extras"
        events.append("declare specs")

    def create_buffer(info: dict) -> SimpleNamespace:
        assert info is env_info and events[-1] == "declare specs"
        events.append("allocate")
        return gpu

    def bind() -> None:
        assert learner.storage is gpu
        events.append("bind")
        if bind_fails:
            raise ValueError("incompatible schema")

    def ready(name: str) -> str:
        assert events[-1] == ("barrier" if distributed else "bind")
        events.append("ready")
        return name

    learner = make_setup_stub(
        collective_context=None,
        _before_ready=lambda: None,
        _after_ready=lambda: None,
        config={"run_name": "setup-test", "buffer_name": "setup-test"},
        distributed=distributed,
        world_size=2 if distributed else 1,
        _discover_env_info=lambda: env_info,
        _seed_extras=seed_extras,
        create_policy=create_policy,
        create_storage=create_buffer,
        _on_buffer_ready=bind,
        _dispatch_hooks_setup_complete=lambda: events.append("setup complete"),
    )
    monkeypatch.setattr(base_learner.ipc, "signal_ready", ready)
    monkeypatch.setattr(base_learner.dist, "is_initialized", lambda: distributed)
    monkeypatch.setattr(base_learner.dist, "barrier", lambda: events.append("barrier"))
    if bind_fails:
        with pytest.raises(ValueError, match="incompatible schema"):
            base_learner.Learner.setup(learner)
        assert events == ["seed extras", "declare specs", "allocate", "bind"]
    else:
        base_learner.Learner.setup(learner)
        expected = ["seed extras", "declare specs", "allocate", "bind"]
        if distributed:
            expected.append("barrier")
        assert events == expected + ["ready", "setup complete"]


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires second GPU")
def test_zero_copy_acquire_waits_for_the_payload_device_before_release() -> None:
    previous = torch.cuda.current_device()
    torch.cuda.synchronize(0)
    torch.cuda.set_device(1)
    gpu = SharedGPUStorage(
        SharedStorageConfig(
            buffer_name=f"acquire_stream_{uuid4().hex}",
            device="cuda:1",
            timesteps=2,
            max_num_slots=8,
            input_shape=(2,),
            output_shape=(1,),
            use_separate_process=False,
            replay_buffer=BufferConfig(learner_read="zero_copy", round_slots=4),
        ),
        verbose=False,
    )
    view = SharedSlotBuffer(gpu, specs=[TensorSpec("obs", (2,))], obs_keys=["obs"], slots=4, block=4, info_specs={})
    stream = torch.cuda.Stream(device=gpu.device)
    copied = torch.cuda.Event()
    try:
        start, count = gpu.claim_slots(7, 4)
        assert gpu.mark_complete(start, count)
        with torch.cuda.stream(stream):
            with view.acquire() as batch:
                torch.cuda._sleep(200_000_000)
                result = batch.data["obs"].clone()
                copied.record(stream)
                torch.cuda.set_device(0)
            assert copied.query(), "acquire released shared slots before the payload stream finished"
        assert result.shape == (2, 4, 2)
        assert not gpu.metadata.slot_lease_count.any()
    finally:
        stream.synchronize()
        view.close()
        gpu.close()
        gpu.unlink()
        torch.cuda.set_device(previous)

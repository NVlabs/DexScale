"""Buffer-declared dict-obs keys vs the rollout's (possibly larger) obs dict.

DAgger's rollout policy consumes teacher-only obs keys (e.g.
``object_state_noisy``) that the buffer never allocates — writers must
restrict to ``dict_obs_keys()``; an undeclared key reaching add_pre_step
fails loudly.
"""
import pytest
import torch

from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig, StorageTensorSpec

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_DECLARED = {
    "img": {"shape": (3, 8, 8), "dtype": "float32"},
    "proprio": {"shape": (7,), "dtype": "float32"},
    "goal": {"shape": (3,), "dtype": "float32"},
}


def _dict_obs_buffer(name):
    cfg = SharedStorageConfig(
        buffer_name=name,
        device="cuda:0",
        timesteps=4,
        max_num_slots=8,
        input_shape=(3, 8, 8),
        output_shape=(2,),
        extra_tensors=[
            StorageTensorSpec(f"{prefix}{key}", tuple(info["shape"]), dtype=info["dtype"], per_timestep=per_step)
            for key, info in _DECLARED.items() if key != "img"
            for prefix, per_step in (("obs_", True), ("last_obs_", False))
        ],
    )
    buf = SharedGPUStorage(cfg, role="owner")
    buf.configure_obs_metadata({"is_dict": True, "keys": _DECLARED, "first_key": "img"})
    return buf


def test_dict_obs_keys_matches_declared():
    buf = _dict_obs_buffer("test_declared_keys")
    try:
        assert buf.dict_obs_keys() == set(_DECLARED)
    finally:
        buf.close()


def test_dict_obs_keys_empty_for_box_obs():
    cfg = SharedStorageConfig(
        buffer_name="test_declared_keys_box",
        device="cuda:0",
        timesteps=4,
        max_num_slots=8,
        input_shape=(4,),
        output_shape=(2,),
        extra_tensors=[],
    )
    buf = SharedGPUStorage(cfg, role="owner")
    try:
        assert buf.dict_obs_keys() == set()
    finally:
        buf.close()


def test_undeclared_key_fails_loudly():
    buf = _dict_obs_buffer("test_declared_keys_strict")
    try:
        n = 2
        obs = {k: torch.zeros(n, *v["shape"], device="cuda:0")
               for k, v in _DECLARED.items()}
        obs["teacher_only_state"] = torch.zeros(n, 5, device="cuda:0")
        with pytest.raises(KeyError, match="teacher_only_state"):
            buf.add_pre_step(
                slot_start=0, slot_count=n, timestep=0,
                observations_dict=obs,
                dones=torch.zeros(n, dtype=torch.bool, device="cuda:0"),
            )
        # The declared subset — what the rollout writer now passes — works.
        buf.add_pre_step(
            slot_start=0, slot_count=n, timestep=0,
            observations_dict={k: obs[k] for k in buf.dict_obs_keys()},
            dones=torch.zeros(n, dtype=torch.bool, device="cuda:0"),
        )
    finally:
        buf.close()

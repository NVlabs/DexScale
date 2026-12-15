"""The dex_scale learner drives a per-draw algorithm (SAC) end to end against
the GPU backing: waits for the pool, lets update() draw through the backing
while a writer keeps filling, publishes, accounts, checkpoints by update count.
No Isaac: the writer is a thread stamping rounds into the shared buffer.
"""
import pathlib
import sys
import threading
import time
import uuid
from types import SimpleNamespace

from dex_rl.config_data import config_root
from dex_rl.utils.checkpoint import FINAL_CHECKPOINT_MARKER
import pytest
import torch

from dex_scale.learners.dex_rl import DexRLLearner, plan_buffer_read
from dex_scale.replay_buffers import BufferConfig, SharedGPUStorage, SharedStorageConfig

pytestmark = [pytest.mark.replay_buffer]
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

SAC_YAML = config_root() / "cartpole" / "dex_rl_sac_cfg.yaml"

N, ROUNDS, OBS, ACT = 64, 8, 4, 1
UPDATES, BATCH, GRAD_STEPS, MIN_COMPLETE = 4, 32, 2, 2 * N
ENV_INFO = {
    "obs_shape": (OBS,),
    "action_shape": (ACT,),
    "obs_groups": {"obs": ["obs"], "states": []},
    "obs_space_shapes": {"obs": (OBS,)},
    "obs_shape_metadata": {"is_dict": False},
    "info_tensor_specs": {},
}


class _Learner(DexRLLearner):
    """Stops the writer thread before the base shutdown unlinks the shared
    buffer it is filling (a real rollout is told to stop by the orchestrator)."""

    writer: "Writer | None" = None

    def on_shutdown(self) -> None:
        if self.writer is not None:
            self.writer.stop.set()
            self.writer.join(timeout=5)
        super().on_shutdown()


def _sac_learner(
    tmp_path: pathlib.Path,
    *,
    device: str = "cuda:0",
    **replay_overrides: str | int,
) -> DexRLLearner:
    overrides = {"algo_cfg.replay.min_complete_slots": MIN_COMPLETE, "algo_cfg.batch_size": BATCH,
                 "algo_cfg.gradient_steps": GRAD_STEPS, **replay_overrides}
    learner = _Learner({
        "task": "Isaac-Cartpole-Direct", "config": str(SAC_YAML), "algorithm": "sac",
        "config_overrides": [f"{k}={v}" for k, v in overrides.items()],
        "envs_per_rollout": N, "policy_device": device, "seed": 0,
        "run_name": f"per_draw_{uuid.uuid4().hex[:6]}", "logdir": str(tmp_path),
    })
    learner.algorithm_config = learner.load_algorithm_config()
    learner._apply_config_overrides()
    learner.create_policy(ENV_INFO)
    learner.env_info = ENV_INFO
    learner.run_name = learner.config["run_name"]         # setup() would name the run
    learner.max_iterations = UPDATES
    return learner


def _attach_gpu(learner: DexRLLearner, learner_read: str = "zero_copy", *, window_mode="default") -> SharedGPUStorage:
    cfg = SharedStorageConfig(
        logical_block_slots=learner.config["envs_per_rollout"] if window_mode == "logical" else None,
        buffer_name=f"per_draw_{uuid.uuid4().hex[:8]}",
        device=str(learner.device),
        timesteps=learner.config["horizon_length"],
        max_num_slots=N * ROUNDS,
        input_shape=(OBS,),
        output_shape=ENV_INFO["action_shape"],
        use_separate_process=False,
        extra_tensors=learner.get_extra_buffer_tensors(ENV_INFO),
        replay_buffer=BufferConfig(
            **learner.replay_rules(), learner_read=learner_read, round_slots=N, seed=0, window_mode=window_mode
        ),
    )
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    learner.storage = gpu
    learner._on_buffer_ready()
    learner.policy_manager = None
    return gpu


class Writer(threading.Thread):
    """Fills rounds forever: obs = version, reward = version; stops on request."""

    def __init__(self, gpu: SharedGPUStorage) -> None:
        super().__init__(daemon=True)
        self.gpu, self.stop, self.rounds, self.error = gpu, threading.Event(), 0, None

    def run(self) -> None:
        try:
            while not self.stop.is_set():
                start, count = self.gpu.slot_manager.claim_slots(worker_id=1, num_slots=N, block=False)
                if not count:
                    time.sleep(0.002)
                    continue
                self.rounds += 1
                tm = self.gpu.tensor_store
                tm.get_core_tensor("observations")[:, start:start + N] = float(self.rounds)
                tm.get_core_tensor("rewards")[:, start:start + N] = float(self.rounds)
                tm.get_core_tensor("last_obs")[start:start + N] = float(self.rounds)
                tm.get_core_tensor("dones")[:, start:start + N] = False
                torch.cuda.synchronize()
                self.gpu.slot_manager.mark_complete(start, N, policy_version=self.rounds, worker_id=1)
                time.sleep(0.005)
        except Exception as e:                       # surfaced by the test
            self.error = e


@pytest.mark.parametrize("window_mode", ["default", "logical"])
def test_single_action_sac_fixture_matches_the_policy_event_on_cpu(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    window_mode: str,
) -> None:
    learner = _sac_learner(tmp_path, device="cpu", **{"buffer.window_mode": window_mode})
    monkeypatch.setattr(learner, "_on_buffer_ready", lambda: None)
    monkeypatch.setattr(
        sys.modules[__name__],
        "SharedGPUStorage",
        lambda config, **kwargs: SimpleNamespace(config=config),
    )
    storage = _attach_gpu(learner, window_mode=window_mode)
    policy_event = tuple(learner.algo.policy.predict_bus_specs["action"].shape)
    assert policy_event == (ACT,)
    assert ENV_INFO["action_shape"] == policy_event
    assert storage.config.output_shape == policy_event
    assert learner.algo.action_chunk_size == 1


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("window_mode", ["default", "logical"])
def test_sac_trains_from_a_live_writer_through_the_per_draw_loop(tmp_path, window_mode):
    learner = _sac_learner(tmp_path, **{
        "buffer.window_mode": window_mode, "save_interval": 1, "save_keep_last": 0,
    })
    gpu = _attach_gpu(learner, window_mode=window_mode)
    writer = learner.writer = Writer(gpu)
    algo = learner.algo
    table = gpu.slot_manager.table
    counters: dict[str, int] = {}
    original_shutdown = learner.on_shutdown

    def _capture_then_shutdown() -> None:            # the table is unlinked by the base shutdown
        # Deferred logical leases legitimately survive end_draw until CUDA
        # completes; inspect the same drained state that close() guarantees.
        algo.buffer.reap_logical_draws(wait=True)
        counters.update(trained=int(table.counters.trained), inserted=int(table.counters.inserted),
                        leases=int(table.lease.sum()))
        original_shutdown()

    learner.on_shutdown = _capture_then_shutdown
    logged: list[dict] = []
    logged_intakes: list[int] = []
    original_log = learner._log_metrics

    def _record(metrics, **kw):
        logged.append(dict(metrics))
        logged_intakes.append(kw["env_steps"])
        return original_log(metrics, **kw)

    learner._log_metrics = _record
    writer.start()
    learner.run()                                     # per-draw branch: waits for MIN_COMPLETE, then UPDATES updates
    span = algo.n_step + 1
    assert learner.current_iteration == UPDATES
    assert counters["trained"] == UPDATES * GRAD_STEPS * BATCH * span, counters
    assert counters["inserted"] >= MIN_COMPLETE * gpu.config.timesteps, "the first draw waited for the pool"
    assert counters["leases"] == 0, "a draw left a lease behind"
    assert writer.error is None, writer.error
    # Per-update metrics are exact table facts, not estimates.
    assert len(logged) == UPDATES
    for m in logged:
        assert m["Perf/replay_ratio"] > 0 and m["Perf/pool_fill"] >= 1.0, m
        assert m["Perf/learner_fps"] > 0 and m["Perf/fresh_transitions_per_s"] > 0, m
        assert "warming_up" not in m, "the loop waited for the pool before the first update"
    # The writer keeps collecting during checkpoint I/O after the last log.
    # Compare each ratio with the intake snapshot used for that log.
    for update, (metrics, intake) in enumerate(zip(logged, logged_intakes, strict=True), start=1):
        assert metrics["Perf/replay_ratio"] == pytest.approx(update * GRAD_STEPS * BATCH * span / intake)
    assert counters["inserted"] >= logged_intakes[-1]
    checkpoint_dir = tmp_path / learner.run_name / "nn"
    checkpoints = list(checkpoint_dir.glob("last_*.pth"))
    saved_updates = [torch.load(path, map_location="cpu", weights_only=False)["update"] for path in checkpoints]
    assert sorted(saved_updates) == list(range(1, UPDATES + 1))
    final_path = checkpoint_dir / (checkpoint_dir / FINAL_CHECKPOINT_MARKER).read_text().strip()
    assert final_path in checkpoints
    assert torch.load(final_path, map_location="cpu", weights_only=False)["update"] == UPDATES


@pytest.mark.gpu
@requires_cuda
def test_the_draw_loop_waits_for_min_complete_slots(tmp_path):
    """_wait_ready_to_draw returns only once this shard holds min_complete_slots
    COMPLETE slots — one round short is not enough."""
    learner = _sac_learner(tmp_path)
    gpu = _attach_gpu(learner)
    try:
        done = threading.Event()
        threading.Thread(target=lambda: (learner._wait_ready_to_draw(), done.set()), daemon=True).start()
        for rounds_written in range(1, MIN_COMPLETE // N + 1):
            assert not done.wait(0.2), f"drew after {rounds_written - 1} round(s), below min_complete_slots"
            start, _ = gpu.slot_manager.claim_slots(worker_id=1, num_slots=N, block=False)
            gpu.slot_manager.mark_complete(start, N, policy_version=rounds_written, worker_id=1)
        assert done.wait(2.0), "min_complete_slots met but the loop still waits"
    finally:
        learner.algo.buffer.close()
        gpu.close()
        gpu.unlink()


def test_whole_horizon_algorithms_still_take_the_acquire_path(tmp_path):
    """Branch selection is the declared granularity: PPO plans a whole-horizon
    read and never enters the draw loop."""
    ppo = DexRLLearner({"task": "Isaac-Ant-Direct", "config": str(config_root() / "ant" / "dex_rl_ppo_cfg.yaml"),
                        "algorithm": "ppo", "config_overrides": [], "envs_per_rollout": 8192,
                        "policy_device": "cpu", "seed": 0})
    ppo.algorithm_config = ppo.load_algorithm_config()
    ppo._apply_config_overrides()
    ppo.create_policy(
        {
            "obs_shape": (36,),
            "action_shape": (8,),
            "obs_groups": {"obs": ["policy"], "states": []},
            "obs_space_shapes": {"policy": (36,)},
            "obs_shape_metadata": {"is_dict": False},
        }
    )
    assert ppo.algo.buffer is None
    assert ppo.algo.consumer_granularity == "slot"
    assert plan_buffer_read(ppo.algo.consumer_granularity, 8192, None) == 8192
    sac = _sac_learner(tmp_path, device="cpu")
    assert plan_buffer_read(sac.algo.consumer_granularity, None, MIN_COMPLETE) is None
    with pytest.raises(ValueError, match="min_complete_slots is required"):
        plan_buffer_read(sac.algo.consumer_granularity, None, None)

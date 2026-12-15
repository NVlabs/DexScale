# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Pin the NCCL env policy in ``LearnerManager._prepare_environment``.

History: an Oct 2025 commit set ``NCCL_IB_DISABLE=1``,
``NCCL_SHM_DISABLE=1``, ``NCCL_BLOCKING_WAIT=1`` etc. as a dev-box
bring-up workaround for hosts without InfiniBand. It leaked into the
OSMO production launch path and silently broke multi-node scaling on
RDMA pools (B/D) by forcing all cross-node allreduces over TCP and
serializing NCCL with the GPU (killing DDP's backward/allreduce
overlap). These tests pin the post-cleanup contract so the regression
can't return.

Contract:
  1. Production env MUST NOT carry the IB-killing flags.
  2. ``DEX_SCALE_DEV_NCCL=1`` opt-in restores the legacy dev behavior.
  3. Parent-process env (e.g. OSMO YAML) wins over LearnerManager
     defaults — ``setdefault`` not ``=``.
"""
from __future__ import annotations

import os

import pytest

from dex_scale.orchestration.learner_manager import LearnerManager


def _mgr(distributed: bool = True, master_addr: str = '10.0.0.1') -> LearnerManager:
    """Construct a minimal LearnerManager for env-only tests.

    Only fields read by ``_prepare_environment`` need to be valid;
    the rest are placeholder strings/ints to satisfy the constructor.
    """
    return LearnerManager(
        task='Isaac-Cartpole',
        envs_per_rollout=4,
        learner_gpus=['cuda:0'],
        logdir='/tmp/_learner_mgr_nccl_test',
        buffer_name='_test_buffer',
        experiment_name='_test_exp',
        distributed=distributed,
        rank=0,
        world_size=2,
        master_addr=master_addr,
        master_port=29500,
    )


def test_production_env_does_not_disable_ib(monkeypatch):
    """Without ``DEX_SCALE_DEV_NCCL=1``, the launched env MUST NOT carry
    any IB-killing flag. RDMA pools need ``NCCL_IB_DISABLE`` *unset*.

    The flags below are exactly the four that silently broke multi-node
    scaling on OSMO RDMA pools before this cleanup.
    """
    monkeypatch.delenv('DEX_SCALE_DEV_NCCL', raising=False)
    for var in (
        'NCCL_IB_DISABLE', 'NCCL_SHM_DISABLE',
        'NCCL_P2P_LEVEL', 'NCCL_BLOCKING_WAIT',
    ):
        monkeypatch.delenv(var, raising=False)

    env = _mgr()._prepare_environment()
    for var in (
        'NCCL_IB_DISABLE', 'NCCL_SHM_DISABLE',
        'NCCL_P2P_LEVEL', 'NCCL_BLOCKING_WAIT',
    ):
        assert var not in env, (
            f"{var} leaked into production env. This flag was a dev-box "
            f"workaround that silently breaks multi-node scaling on RDMA "
            f"pools (forces cross-node allreduce over TCP / serializes "
            f"NCCL with GPU killing DDP overlap). It must be gated behind "
            f"DEX_SCALE_DEV_NCCL=1 only."
        )


def test_dev_flag_enables_no_ib_fallback(monkeypatch):
    """``DEX_SCALE_DEV_NCCL=1`` restores the legacy dev-box behavior:
    IB off, /dev/shm off, P2P at SYS, blocking wait on.

    The dev fallback is for hosts without RDMA hardware — typically
    laptops or dev VMs. Pinning the exact values means anyone running
    locally without IB sees the same behavior we had pre-cleanup.
    """
    monkeypatch.setenv('DEX_SCALE_DEV_NCCL', '1')
    env = _mgr()._prepare_environment()
    assert env['NCCL_IB_DISABLE'] == '1'
    assert env['NCCL_SHM_DISABLE'] == '1'
    assert env['NCCL_P2P_LEVEL'] == 'SYS'
    assert env['NCCL_BLOCKING_WAIT'] == '1'


def test_pool_yaml_env_wins_via_setdefault(monkeypatch):
    """Per-pool YAML (e.g. ``dex_server_run_multi.yaml``) exports
    RDMA-tuned NCCL env via the parent process. LearnerManager must
    forward those values unchanged — ``setdefault``, never ``=``.

    Regression target: if anyone re-introduces direct assignment
    (``env['NCCL_BUFFSIZE'] = '2097152'``), this test fails because
    the parent's ``16777216`` would get clobbered.
    """
    monkeypatch.delenv('DEX_SCALE_DEV_NCCL', raising=False)
    monkeypatch.setenv('NCCL_BUFFSIZE', '16777216')
    monkeypatch.setenv('NCCL_TIMEOUT', '600')
    monkeypatch.setenv('NCCL_SOCKET_IFNAME', 'eth0')
    monkeypatch.setenv('NCCL_IB_HCA', 'mlx5')
    monkeypatch.setenv('NCCL_NET_GDR_LEVEL', '3')

    env = _mgr()._prepare_environment()
    assert env['NCCL_BUFFSIZE'] == '16777216'
    assert env['NCCL_TIMEOUT'] == '600'
    assert env['NCCL_SOCKET_IFNAME'] == 'eth0'
    assert env['NCCL_IB_HCA'] == 'mlx5'
    assert env['NCCL_NET_GDR_LEVEL'] == '3'


def test_localhost_master_forces_loopback(monkeypatch):
    """Single-host distributed runs need ``NCCL_SOCKET_IFNAME=lo`` —
    eth0/IB lookup on a localhost endpoint errors out.
    """
    monkeypatch.delenv('DEX_SCALE_DEV_NCCL', raising=False)
    monkeypatch.delenv('NCCL_SOCKET_IFNAME', raising=False)
    env = _mgr(master_addr='127.0.0.1')._prepare_environment()
    assert env['NCCL_SOCKET_IFNAME'] == 'lo'


def test_remote_master_default_filter(monkeypatch):
    """Cross-host runs default to the negation filter — NCCL picks
    whatever non-loopback, non-docker interface (eth0 or ib0) is up.
    """
    monkeypatch.delenv('DEX_SCALE_DEV_NCCL', raising=False)
    monkeypatch.delenv('NCCL_SOCKET_IFNAME', raising=False)
    env = _mgr(master_addr='10.0.0.42')._prepare_environment()
    assert env['NCCL_SOCKET_IFNAME'] == '^lo,docker'


def test_non_distributed_adds_no_nccl_vars(monkeypatch):
    """Non-distributed (single-rank) runs don't need any NCCL config —
    LearnerManager must not introduce NCCL vars of its own.

    If the parent process happens to have one set, it passes through —
    that's not LearnerManager's doing and not what we test here.
    """
    monkeypatch.delenv('DEX_SCALE_DEV_NCCL', raising=False)
    for var in (
        'NCCL_IB_DISABLE', 'NCCL_SHM_DISABLE', 'NCCL_BUFFSIZE',
        'NCCL_TIMEOUT', 'NCCL_SOCKET_IFNAME', 'NCCL_NTHREADS',
        'NCCL_ASYNC_ERROR_HANDLING',
    ):
        monkeypatch.delenv(var, raising=False)

    ambient = {k for k in os.environ if k.startswith('NCCL_')}
    env = _mgr(distributed=False)._prepare_environment()
    introduced = [k for k in env if k.startswith('NCCL_') and k not in ambient]
    assert introduced == [], (
        f"Non-distributed run introduced NCCL vars: {introduced}. "
        f"LearnerManager should only set NCCL env when distributed=True."
    )


class TestLearnerManagerNproc:
    def test_nproc_per_node_equals_len_learner_gpus(self):
        """LearnerManager._build_command must pass --nproc_per_node = len(learner_gpus)
        when launching via torchrun."""
        from dex_scale.orchestration.learner_manager import LearnerManager
        mgr = LearnerManager(
            task="Isaac-Ant-Direct",
            learner="dex_rl",
            envs_per_rollout=4096,
            learner_gpus=["cuda:0", "cuda:1"],   # 2 ranks
            distributed=True, rank=0, world_size=1,
            buffer_name="test_buf", experiment_name="t",
            logdir="/tmp", master_addr="localhost", master_port=29500,
        )
        cmd = mgr._build_command()
        # Find --nproc_per_node and verify
        assert "--nproc_per_node" in cmd
        idx = cmd.index("--nproc_per_node")
        assert cmd[idx + 1] == "2"

    def test_learner_gpus_passed_to_runner(self):
        from dex_scale.orchestration.learner_manager import LearnerManager
        mgr = LearnerManager(
            task="Isaac-Ant-Direct",
            learner="dex_rl",
            envs_per_rollout=4096,
            learner_gpus=["cuda:0", "cuda:2"],
            distributed=False, rank=0, world_size=1,
            buffer_name="test_buf", experiment_name="t",
            logdir="/tmp",
        )
        cmd = mgr._build_command()
        assert "--learner_gpus" in cmd
        idx = cmd.index("--learner_gpus")
        assert cmd[idx + 1] == "cuda:0,cuda:2"

    def test_single_learner_no_torchrun(self):
        """When learner_gpus has length 1 and distributed=False, no torchrun."""
        from dex_scale.orchestration.learner_manager import LearnerManager
        mgr = LearnerManager(
            task="Isaac-Ant-Direct",
            learner="dex_rl",
            envs_per_rollout=4096,
            learner_gpus=["cuda:0"],
            distributed=False, rank=0, world_size=1,
            buffer_name="test_buf", experiment_name="t",
            logdir="/tmp",
        )
        cmd = mgr._build_command()
        # Direct python exec, no torch.distributed.run module
        assert "torch.distributed.run" not in cmd


@pytest.mark.parametrize('name', ['NCCL_CUMEM_ENABLE', 'NCCL_CUMEM_HOST_ENABLE'])
def test_cumem_knobs_are_left_to_the_workflow_env(monkeypatch, name):
    """RTX contexts break NCCL's cuMem allocations, so the OSMO workflows
    disable both. They work around an Isaac Lab 3 limitation, so they live
    where they can be dropped without a code change — defaulting them here
    too would leave a second copy to drift.
    """
    monkeypatch.delenv(name, raising=False)

    env = _mgr(distributed=True)._prepare_environment()

    assert name not in env


def test_device_order_pinned_to_pci_bus_for_distributed_learners(monkeypatch):
    """Ranks bind by index, so ``cuda:N`` must mean the same card everywhere.

    CUDA's default FASTEST_FIRST reorders on hosts with unlike GPUs, where
    it would disagree with nvidia-smi, Kit's renderer and NCCL topology.
    """
    monkeypatch.delenv('CUDA_DEVICE_ORDER', raising=False)

    env = _mgr(distributed=True)._prepare_environment()

    assert env['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'


@pytest.mark.parametrize(
    'name, override',
    [
        ('CUDA_DEVICE_ORDER', 'FASTEST_FIRST'),
    ],
)
def test_parent_env_wins_over_new_defaults(monkeypatch, name, override):
    """Contract 3: OSMO YAML env overrides these, same as every other default."""
    monkeypatch.setenv(name, override)

    env = _mgr(distributed=True)._prepare_environment()

    assert env[name] == override


@pytest.mark.parametrize('name', ['CUDA_DEVICE_ORDER'])
def test_single_node_env_is_left_alone(monkeypatch, name):
    """Non-distributed learners return early, before any of this applies."""
    monkeypatch.delenv(name, raising=False)

    env = _mgr(distributed=False)._prepare_environment()

    assert name not in env

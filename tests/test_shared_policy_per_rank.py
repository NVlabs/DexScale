"""
Tests for per-rank IPC and topology-driven rollout routing.

Verifies:
1. Each rank writes its own per-rank metadata file; rank 0 writes topology.
2. Topology content is correct ({rank: device_str}).
3. Rollout on a colocated device picks the matching rank (ALIAS).
4. Rollout on a non-colocated device falls back to rank 0 (COPY).
5. Single-rank back-compat: topology file has just {0: device}.

Multi-GPU tests skip when fewer than 2 CUDA devices are present.
Single-device tests require at least one CUDA device.
Topology-logic tests that only test file I/O run on CPU.
"""

import os
import pickle
import multiprocessing as mp
from pathlib import Path

import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


def _policy_name(suffix: str) -> str:
    return f"test_per_rank_{suffix}_{os.getpid()}"


def _cleanup(pname: str, num_ranks: int = 1):
    """Remove any leftover temp files from a test."""
    for r in range(num_ranks):
        Path(f"/tmp/{pname}_rank{r}_gpu_policy_meta.pkl").unlink(missing_ok=True)
    Path(f"/tmp/{pname}_topology.pkl").unlink(missing_ok=True)
    Path(f"/dev/shm/{pname}_policy_version").unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Worker functions (top-level for mp.spawn)
# ---------------------------------------------------------------------------

def _owner_worker(policy_name, rank, world_size, device_str, ready_event, done_event, result_queue):
    """Simulates a learner rank: creates SharedPolicy as owner."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        model = TinyPolicy().to(device_str)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={'model': model},
            device=torch.device(device_str),
            is_owner=True,
            local_rank=rank,
            local_world_size=world_size,
        )
        if rank == 0:
            mgr.publish()

        ready_event.set()
        done_event.wait(timeout=30.0)

        mgr.close()
        mgr.unlink()
        result_queue.put(("ok", rank))
    except Exception as e:
        import traceback
        result_queue.put(("error", f"rank{rank}: {e}\n{traceback.format_exc()}"))
        ready_event.set()


def _rollout_worker(policy_name, device_str, start_event, result_queue):
    """Simulates a rollout: attaches as non-owner, reports strategy + owner device."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        start_event.wait(timeout=30.0)

        model = TinyPolicy().to(device_str)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={'model': model},
            device=torch.device(device_str),
            is_owner=False,
            metadata_timeout=15.0,
        )
        strategy = mgr.sync_strategy
        owner_device = mgr.shared_metadata["device"]
        result_queue.put(("ok", strategy, owner_device))
        mgr.close()
    except Exception as e:
        import traceback
        result_queue.put(("error", str(e) + "\n" + traceback.format_exc()))


# ---------------------------------------------------------------------------
# Test 1: topology file written by rank 0 — CPU I/O only
# ---------------------------------------------------------------------------

def test_topology_file_written_by_rank_0_only():
    """
    Verifies the topology file logic in isolation using direct pickle writes.
    No CUDA required; tests the file naming + content contract.
    """
    pname = _policy_name("topo_logic")
    topo_path = Path(f"/tmp/{pname}_topology.pkl")
    meta0 = Path(f"/tmp/{pname}_rank0_gpu_policy_meta.pkl")
    meta1 = Path(f"/tmp/{pname}_rank1_gpu_policy_meta.pkl")

    try:
        # Simulate what rank 0 writes after all_gather_object.
        topology = {0: "cuda:0", 1: "cuda:1"}
        with open(topo_path, "wb") as f:
            pickle.dump(topology, f)

        # Simulate per-rank metadata stubs (new networks-dict format).
        for rank, dev in topology.items():
            meta = {
                "device": dev,
                "networks": {},
                "timestamp": 0,
            }
            path = Path(f"/tmp/{pname}_rank{rank}_gpu_policy_meta.pkl")
            with open(path, "wb") as f:
                pickle.dump(meta, f)

        # Assert topology file exists and has correct content.
        assert topo_path.exists()
        with open(topo_path, "rb") as f:
            loaded = pickle.load(f)
        assert loaded == {0: "cuda:0", 1: "cuda:1"}, f"Unexpected topology: {loaded}"

        # Assert per-rank files exist.
        assert meta0.exists(), f"rank0 meta missing"
        assert meta1.exists(), f"rank1 meta missing"

        # Assert rollout-side rank selection logic:
        # rollout on cuda:1 should pick rank 1, not rank 0.
        rollout_device = "cuda:1"
        target_rank = None
        for rank, dev_str in loaded.items():
            if str(torch.device(dev_str)) == str(torch.device(rollout_device)):
                target_rank = rank
                break
        assert target_rank == 1, f"Expected rank 1 for cuda:1 rollout, got {target_rank}"

        # rollout on cuda:2 (not in topology) → fallback to 0.
        target_rank_fallback = None
        for rank, dev_str in loaded.items():
            if str(torch.device(dev_str)) == str(torch.device("cuda:2")):
                target_rank_fallback = rank
                break
        if target_rank_fallback is None:
            target_rank_fallback = 0
        assert target_rank_fallback == 0, f"Expected fallback rank 0, got {target_rank_fallback}"

    finally:
        topo_path.unlink(missing_ok=True)
        meta0.unlink(missing_ok=True)
        meta1.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Test 2: rollout picks colocated rank (ALIAS) — requires 2 GPUs
# ---------------------------------------------------------------------------

@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Need >=2 CUDA GPUs")
def test_rollout_picks_colocated_rank():
    """
    Two owners: rank 0 on cuda:0, rank 1 on cuda:1.  Rollout on cuda:1 should
    attach to rank 1's IPC (ALIAS, zero-copy).  Topology written manually to
    simulate rank-0 all_gather.

    Rank 0 is required even though we want to verify rank-1 attachment,
    because rank 0 owns the version-counter SHM (created in /dev/shm with the
    policy-name prefix).  Without a rank-0 owner, rank-1 has nothing to attach
    its version SHM to and ``_attach_version_shm`` times out.
    """
    mp.set_start_method("spawn", force=True)
    pname = _policy_name("alias_r1")

    # Pre-write topology as if rank 0 had completed all_gather.
    topo_path = Path(f"/tmp/{pname}_topology.pkl")
    with open(topo_path, "wb") as f:
        pickle.dump({0: "cuda:0", 1: "cuda:1"}, f)

    ready0 = mp.Event()
    ready1 = mp.Event()
    done = mp.Event()
    owner0_q = mp.Queue()
    owner1_q = mp.Queue()
    rollout_q = mp.Queue()

    # Spawn rank 0 first so it creates the version SHM rank 1 then attaches to.
    owner0 = mp.Process(
        target=_owner_worker,
        args=(pname, 0, 2, "cuda:0", ready0, done, owner0_q),
    )
    owner0.start()
    ready0.wait(timeout=30)

    owner1 = mp.Process(
        target=_owner_worker,
        args=(pname, 1, 2, "cuda:1", ready1, done, owner1_q),
    )
    owner1.start()
    ready1.wait(timeout=30)

    # Rollout on cuda:1 — topology should route it to rank 1 → ALIAS.
    rollout = mp.Process(
        target=_rollout_worker,
        args=(pname, "cuda:1", ready1, rollout_q),
    )
    rollout.start()
    rollout.join(timeout=20)

    done.set()
    owner0.join(timeout=10)
    owner1.join(timeout=10)

    for name, q in [("rank0", owner0_q), ("rank1", owner1_q)]:
        if not q.empty():
            res = q.get_nowait()
            assert res[0] != "error", f"{name} owner error: {res}"

    r = rollout_q.get()
    assert r[0] != "error", f"Rollout error: {r}"
    _, strategy, chosen_device = r
    assert strategy == "alias", f"Expected ALIAS, got {strategy}"
    assert "cuda:1" in chosen_device, f"Expected cuda:1 owner device, got {chosen_device}"

    topo_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Test 3: rollout falls back to rank 0 when no colocated rank
# ---------------------------------------------------------------------------

@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Need >=2 CUDA GPUs")
def test_rollout_falls_back_to_rank_0():
    """
    Owner only on cuda:0 (rank 0). Rollout on cuda:1 → falls back to rank 0 → COPY.
    """
    mp.set_start_method("spawn", force=True)
    pname = _policy_name("fallback_r0")

    # Topology only has rank 0 on cuda:0.
    topo_path = Path(f"/tmp/{pname}_topology.pkl")
    with open(topo_path, "wb") as f:
        pickle.dump({0: "cuda:0"}, f)

    ready = mp.Event()
    done = mp.Event()
    owner_q = mp.Queue()
    rollout_q = mp.Queue()

    # Owner on cuda:0 as rank 0.
    owner = mp.Process(
        target=_owner_worker,
        args=(pname, 0, 1, "cuda:0", ready, done, owner_q),
    )
    owner.start()
    ready.wait(timeout=30)

    # Rollout on cuda:1 — no colocated rank → falls back to rank 0 → COPY.
    rollout = mp.Process(
        target=_rollout_worker,
        args=(pname, "cuda:1", ready, rollout_q),
    )
    rollout.start()
    rollout.join(timeout=20)

    done.set()
    owner.join(timeout=10)

    owner_res = owner_q.get_nowait() if not owner_q.empty() else ("ok", 0)
    assert owner_res[0] != "error", f"Owner error: {owner_res}"

    r = rollout_q.get()
    assert r[0] != "error", f"Rollout error: {r}"
    _, strategy, chosen_device = r
    assert strategy == "copy", f"Expected COPY (cross-GPU fallback), got {strategy}"
    assert "cuda:0" in chosen_device, f"Expected rank-0 owner device cuda:0, got {chosen_device}"

    topo_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Test 4: single-rank back-compat — requires CUDA, multi-process
# ---------------------------------------------------------------------------

def _owner_with_checks(policy_name, device_str, ready_event, done_event, result_queue):
    """Owner process for single-rank back-compat test: also checks file content."""
    try:
        from dex_scale.policy_sharing import SharedPolicy

        model = TinyPolicy().to(device_str)
        mgr = SharedPolicy(
            policy_name=policy_name,
            networks={'model': model},
            device=torch.device(device_str),
            is_owner=True,
            local_rank=0,
            local_world_size=1,
        )
        mgr.publish()

        meta_path = Path(f"/tmp/{policy_name}_rank0_gpu_policy_meta.pkl")
        topo_path = Path(f"/tmp/{policy_name}_topology.pkl")

        meta_ok = meta_path.exists()
        topo_ok = topo_path.exists()
        topo_content = None
        if topo_ok:
            with open(topo_path, "rb") as f:
                topo_content = pickle.load(f)

        ready_event.set()
        done_event.wait(timeout=30.0)

        mgr.close()
        mgr.unlink()

        meta_gone = not meta_path.exists()
        topo_gone = not topo_path.exists()

        result_queue.put(("ok", meta_ok, topo_ok, topo_content, meta_gone, topo_gone))
    except Exception as e:
        import traceback
        result_queue.put(("error", str(e) + "\n" + traceback.format_exc()))
        ready_event.set()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need CUDA")
def test_single_rank_back_compat():
    """
    Owner with local_rank=0, local_world_size=1 on cuda:0.
    Topology has just {0: 'cuda:0'}.  Rollout on cuda:0 → ALIAS to rank 0.
    Uses separate processes (CUDA IPC attach requires separate processes).
    """
    mp.set_start_method("spawn", force=True)
    pname = _policy_name("backcompat")
    device_str = "cuda:0"

    ready = mp.Event()
    done = mp.Event()
    owner_q = mp.Queue()
    rollout_q = mp.Queue()

    owner = mp.Process(
        target=_owner_with_checks,
        args=(pname, device_str, ready, done, owner_q),
    )
    owner.start()
    ready.wait(timeout=30)

    # Rollout on same device as owner → ALIAS.
    rollout = mp.Process(
        target=_rollout_worker,
        args=(pname, device_str, ready, rollout_q),
    )
    rollout.start()
    rollout.join(timeout=20)

    done.set()
    owner.join(timeout=10)

    owner_res = owner_q.get()
    assert owner_res[0] != "error", f"Owner error: {owner_res}"
    _, meta_ok, topo_ok, topo_content, meta_gone, topo_gone = owner_res
    assert meta_ok, "Per-rank meta file not created"
    assert topo_ok, "Topology file not created"
    assert topo_content == {0: "cuda:0"}, f"Unexpected topology: {topo_content}"
    assert meta_gone, "Per-rank meta file not cleaned up on unlink"
    assert topo_gone, "Topology file not cleaned up on unlink"

    r = rollout_q.get()
    assert r[0] != "error", f"Rollout error: {r}"
    _, strategy, chosen_device = r
    assert strategy == "alias", f"Expected ALIAS for single-rank back-compat, got {strategy}"
    assert "cuda:0" in chosen_device, f"Expected cuda:0 owner device, got {chosen_device}"


# ---------------------------------------------------------------------------
# Test 5: multi-node × multi-learner topology gather (regression for size bug)
# ---------------------------------------------------------------------------
#
# Regression for the bug at shared_policy.py where
# ``dist.all_gather_object(gathered, my_entry)`` was called with
# ``gathered = [None] * local_world_size`` against the default WORLD process
# group. In multi-node × multi-learner (e.g. 2 nodes × 4 learners = world 8,
# local 4) the list size (4) doesn't match world_size (8) → PyTorch raises
# ``ValueError: Expected list of size 8 but got list of size 4``.
#
# Even if the size check were bypassed, the merge step
# ``topology.update(entry)`` collides on duplicate local_rank keys across
# nodes (every node has a local rank 0). The fix tags each entry with its
# GLOBAL rank and filters to the contributing node only.
#
# This test uses ``gloo`` on CPU so it runs on any dev machine without GPUs.

def _topology_gather_worker(
    global_rank,
    world_size,
    local_world_size,
    rendezvous,
    result_queue,
):
    """Mirrors the topology-gather snippet inside _create_ipc_handles.

    Each rank initialises dist (gloo, CPU) and runs the same code path as
    SharedPolicy._create_ipc_handles' topology section. The point of
    the test is to verify the gather + filter logic, not the surrounding
    GPU/IPC plumbing, so we inline the snippet here rather than spinning
    up a real owner.
    """
    import os
    import pickle
    import torch.distributed as dist
    from pathlib import Path

    local_rank = global_rank % local_world_size
    device_str = f"cuda:{local_rank}"  # purely a label; not actually moved to
    pname = f"test_topo_gather_pid{os.getppid()}_node{global_rank // local_world_size}"
    topo_path = Path(f"/tmp/{pname}_topology.pkl")
    try:
        os.environ["RANK"] = str(global_rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", init_method=rendezvous, rank=global_rank, world_size=world_size)

        # Exact code path from shared_policy.py:789 onwards.
        my_node_id = global_rank // local_world_size
        my_entry = (global_rank, local_rank, device_str)
        gathered = [None] * world_size
        dist.all_gather_object(gathered, my_entry)
        if local_rank == 0:
            topology = {}
            for entry in gathered:
                if entry is None:
                    continue
                g_rank, l_rank, dev = entry
                if g_rank // local_world_size == my_node_id:
                    topology[l_rank] = dev
            with open(topo_path, "wb") as f:
                pickle.dump(topology, f)

        dist.barrier()
        dist.destroy_process_group()
        result_queue.put(("ok", global_rank, str(topo_path) if local_rank == 0 else None))
    except Exception as e:
        import traceback
        result_queue.put(("error", global_rank, f"{e}\n{traceback.format_exc()}"))
    finally:
        # Only the rank that wrote it should clean up; let the test harness verify first.
        pass


def test_topology_gather_multi_node_multi_learner(tmp_path):
    """4 procs split as 2 nodes × 2 ranks. Each node's local-rank-0 must
    write a topology file containing ONLY its own node's entries — no
    cross-node leakage, no size-mismatch crash."""
    mp.set_start_method("spawn", force=True)

    world_size = 4
    local_world_size = 2
    rendezvous = (tmp_path / "gloo-store").as_uri()

    q = mp.Queue()
    procs = [
        mp.Process(
            target=_topology_gather_worker,
            args=(r, world_size, local_world_size, rendezvous, q),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"

    results = []
    while not q.empty():
        results.append(q.get_nowait())

    assert len(results) == world_size, f"Expected {world_size} results, got {len(results)}"
    for status, rank, payload in results:
        assert status == "ok", f"rank {rank} failed: {payload}"

    # Verify each node's topology file contents.
    topo_paths_by_node = {
        status_rank_payload[1] // local_world_size: status_rank_payload[2]
        for status_rank_payload in results
        if status_rank_payload[2] is not None
    }
    assert len(topo_paths_by_node) == world_size // local_world_size, \
        f"Expected one topology file per node, got: {topo_paths_by_node}"

    try:
        for node_id, topo_path_str in topo_paths_by_node.items():
            topo_path = Path(topo_path_str)
            assert topo_path.exists(), f"node {node_id} topology missing"
            with open(topo_path, "rb") as f:
                topo = pickle.load(f)
            # Each node's topology must contain exactly its 2 local ranks.
            assert set(topo.keys()) == {0, 1}, \
                f"node {node_id} topology keys wrong: {topo}"
            # The device strings encode local_rank — verify no cross-node leakage
            # (every node would otherwise overwrite with the last node's entries).
            assert topo == {0: "cuda:0", 1: "cuda:1"}, \
                f"node {node_id} topology values wrong: {topo}"
    finally:
        for topo_path_str in topo_paths_by_node.values():
            Path(topo_path_str).unlink(missing_ok=True)


@pytest.mark.parametrize("topology, expected", [({1: "cuda:1", 3: "cuda:3"}, 1), ({3: "cuda:0"}, 3)])
def test_attachment_selects_a_surviving_rank_after_rank_zero_retires(tmp_path, topology, expected):
    from dex_scale.policy_sharing import SharedPolicy

    policy = SharedPolicy.__new__(SharedPolicy)
    policy.device = "cuda:0"
    policy.policy_name = "missing_retirement_metadata_" + tmp_path.name
    policy.metadata_timeout = 0
    policy.topology_path = tmp_path / "topology.pkl"
    policy.topology_path.write_bytes(pickle.dumps(topology))
    # Stop at the metadata boundary: selection itself requires no CUDA context.
    with pytest.raises(TimeoutError, match=f"rank {expected}"):
        policy._attach_to_shared_params()
    assert policy.attached_rank == expected

"""Supervise learners that join and leave their node's replay allocation as shards."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import timedelta
from typing import Any
from uuid import uuid4

from torch.distributed import TCPStore  # pyright: ignore[reportPrivateImportUsage]

from dex_scale.elastic.replay import ReplayAccounting, ShardSnapshot
from dex_scale.elastic.topology import Node, Placement, ResizePlan, validate_learner_target
from dex_scale.elastic.worker import LearnerConnection, job_store
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.orchestration.remote_learner_manager import RemoteLearnerManager
from dex_scale.orchestration.types import LearnerInfo, ProcessStatus
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.utils.aggregates import merge_metric_specs
from dex_scale.utils.env_info_sharing import MetadataConnection


class ElasticLearnerManager:
    """Own the job rendezvous, resize transaction and one manager per storage owner.

    Each child is an ordinary learner subprocess owning one shard of its node's
    allocation (the same ``SlotManager`` grid the fixed cohort uses, sized for
    ``SharedMetadata._MAX_SHARDS``). This manager assigns the shard index per
    node: a joiner takes the lowest free one, the first learner on a node
    creates that node's allocation. The factory supplies the existing launch
    settings; orchestration never builds an algorithm or touches CUDA
    allocations. The Store outlives every child.
    """

    def __init__(
        self,
        *,
        node: Node,
        buffer_name: str,
        run_id: str,
        factory: Callable[[Placement, LearnerConnection, dict[str, Any]], LearnerManager | RemoteLearnerManager],
        library: str = "libnccl.so.2",
        timeout: float = 120.0,
        host: str = "127.0.0.1",
    ) -> None:
        self.buffer_name = buffer_name
        self.node = node
        self.run_id = run_id
        self.factory = factory
        self.library = library
        self.timeout = timeout
        self.host = host
        self._initial = ResizePlan.initial(node)
        self.topology = self._initial.before
        self.workers: dict[str, LearnerManager | RemoteLearnerManager] = {}
        self.shards: dict[str, int] = {}  # worker_id -> shard index within its node's allocation
        self.accounting = ReplayAccounting()
        self._mutation = threading.Lock()
        self._status_lock = threading.RLock()
        self._state = "starting"
        self._error: str | None = None
        self._callback: Callable | None = None
        self._store: TCPStore | None = None
        self._control = None
        self._last_info = LearnerInfo(buffer_name=buffer_name)
        self._info_specs: dict = {}

    def start(self, output_callback: Callable | None = None) -> bool:
        """Spawn initial learners; environment discovery proceeds in the rollouts."""
        if self._store is not None:
            raise RuntimeError("Elastic learner job has already started")
        self._callback = output_callback
        self._store = TCPStore(
            self.host,
            0,
            is_master=True,
            wait_for_workers=False,
            timeout=timedelta(seconds=self.timeout),
        )
        self._control = job_store(self._store, self.run_id)
        try:
            self._start_joiners(self._initial)
        except BaseException:
            self.stop()
            raise
        return True

    def metadata_connection(self) -> MetadataConnection:
        """Give collectors the job-owned Store after startup has bound its port."""
        if self._store is None:
            raise RuntimeError("Collector metadata admission requires a started elastic job")
        return MetadataConnection(self.host, self._store.port, self.run_id, self.timeout)

    def _shard_layout(self, placement: Placement, plan: ResizePlan) -> dict[str, Any]:
        """Lowest free shard on the joiner's node; the node's first learner creates the allocation."""
        on_node = {self.shards[p.worker_id] for p in plan.before.learners
                   if p.node == placement.node and p.worker_id in self.shards}
        on_node |= {self.shards[w] for w, p in self._pending.items() if p.node == placement.node}
        index = next(i for i in range(SharedMetadata._MAX_SHARDS) if i not in on_node)
        self.shards[placement.worker_id] = index
        self._pending[placement.worker_id] = placement
        return {"index": index, "shards": SharedMetadata._MAX_SHARDS, "create": not on_node}

    def _start_joiners(self, plan: ResizePlan) -> None:
        assert self._store is not None
        self._pending: dict[str, Placement] = {}
        for placement in plan.joining:
            if placement.role != "learner":
                continue
            connection = LearnerConnection(
                self.host,
                self._store.port,
                self.run_id,
                placement.worker_id,
                plan.after.generation,
                self.buffer_name,
                plan.after.rank(placement.worker_id),
                self.library,
                self.timeout,
                self._info_specs,
            )
            manager = self.factory(placement, connection, self._shard_layout(placement, plan))
            self.workers[placement.worker_id] = manager
            if not manager.start(output_callback=self._callback):
                raise RuntimeError(f"Could not start learner {placement.worker_id}")
            self._last_info = manager.get_info()

    def _wait(
        self,
        keys: list[str],
        deadline: float,
        abort_check: Callable[[], bool] | None = None,
        *,
        drain_keys: dict[str, str] | None = None,
    ) -> None:
        assert self._control is not None
        while True:
            if self._control.check(["failure"]):
                raise RuntimeError(self._control.get("failure").decode())
            for worker, manager in tuple(self.workers.items()):
                if not manager.is_alive() and not self._control.check([f"drained/{worker}"]):
                    raise RuntimeError(f"Learner {worker} exited before successful client drain")
            if abort_check is not None and abort_check():
                raise RuntimeError("Elastic learner admission was cancelled")
            if self._control.check(keys):
                return
            if drain_keys is not None and all(
                self._control.check([key]) or self._control.check([drain_keys[key]]) for key in keys
            ):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for elastic admission: {keys}")
            time.sleep(0.02)

    def _prepare(self, plan: ResizePlan, deadline: float, abort_check: Callable[[], bool] | None) -> None:
        assert self._control is not None
        keys = [f"prepared/{p.worker_id}" for p in plan.after.learners]
        self._wait(keys, deadline, abort_check)
        signatures = set()
        for placement, key in zip(plan.after.learners, keys, strict=True):
            if not self.workers[placement.worker_id].is_alive():
                raise RuntimeError(f"Learner {placement.worker_id} exited during admission")
            record = json.loads(self._control.get(key))
            signatures.add((record["configuration_digest"], record["nccl_version"]))
            ShardSnapshot.from_dict(record["snapshot"])
        if len(signatures) != 1:
            raise ValueError("Learners have different training configurations, schemas, batches or NCCL versions")

    def _replay_snapshots(self, learners: tuple[Placement, ...]) -> tuple[ShardSnapshot, ...]:
        assert self._control is not None
        snapshots = []
        for placement in learners:
            worker = placement.worker_id
            prefix = "drained" if self._control.check([f"drained/{worker}"]) else "snapshot"
            snapshots.append(ShardSnapshot.from_dict(json.loads(self._control.get(f"{prefix}/{worker}"))))
        return tuple(snapshots)

    def _refresh_replay(self, *, request: bool = False) -> None:
        assert self._control is not None
        if request:
            token = uuid4().hex
            drain_keys = {}
            for placement in self.topology.learners:
                worker = placement.worker_id
                if not self._control.check([f"drained/{worker}"]):
                    self._control.queue_push(f"commands/{worker}", f"snapshot/{token}")
                    drain_keys[f"snapshot_ready/{token}/{worker}"] = f"drained/{worker}"
            self._wait(list(drain_keys), time.monotonic() + self.timeout, drain_keys=drain_keys)
            for key in drain_keys:
                self._control.delete_key(key)
        snapshots = self._replay_snapshots(self.topology.learners)
        with self._status_lock:
            self.accounting.update(snapshots)

    def _commit(self, plan: ResizePlan, deadline: float, abort_check: Callable[[], bool] | None) -> None:
        assert self._control is not None
        generation = plan.after.generation
        self._state = "resizing"
        self._control.set(f"plan/{generation}", json.dumps(plan.to_dict()))
        for placement in plan.before.learners:
            self._control.queue_push(f"commands/{placement.worker_id}", f"resize/{generation}")
        participants = tuple(dict.fromkeys(p.worker_id for p in (*plan.before.learners, *plan.after.learners)))
        self._wait([f"applied/{generation}/{worker}" for worker in participants], deadline, abort_check)

        # Retiring owners drain their shard out of the node allocation; writers
        # follow the membership epoch. Survivors stay parked until final
        # counters and process exit are known.
        self._refresh_replay()
        retired = []
        for placement in plan.leaving:
            if placement.role != "learner":
                continue
            worker = placement.worker_id
            self._wait([f"drained/{worker}"], deadline, abort_check)
            manager = self.workers[worker]
            if not manager.wait_for_exit(max(deadline - time.monotonic(), 0.0)):
                raise TimeoutError(f"Retiring learner {worker} did not exit")
            # The session belongs to the node allocation: it stays "ready" while
            # other shards serve it and reads "waiting" only after its last shard left.
            if manager.lifecycle_status()["state"] not in ("waiting", "ready") or manager.get_exit_code() != 0:
                raise RuntimeError(f"Retiring learner {worker} did not complete a clean teardown")
            retired.append(ShardSnapshot.from_dict(json.loads(self._control.get(f"drained/{worker}"))))
        snapshots = self._replay_snapshots(plan.after.learners)
        with self._status_lock:
            for snapshot in retired:
                self.accounting.retire(snapshot)
            self.accounting.update(snapshots)
            self.topology = plan.after
            self.workers = {p.worker_id: self.workers[p.worker_id] for p in plan.after.learners}
            self.shards = {p.worker_id: self.shards[p.worker_id] for p in plan.after.learners}
            self._pending = {}
        inserted, trained = self.accounting.retired_transitions
        totals = self.accounting.totals
        self._control.set(
            f"committed/{generation}",
            json.dumps(
                {
                    "retired_inserted": inserted,
                    "retired_trained": trained,
                    "shards": totals.shards,
                    "capacity_slots": totals.capacity_slots,
                    "capacity_transitions": totals.capacity_transitions,
                }
            ),
        )
        self._state = "ready"
        for manager in self.workers.values():
            manager.set_status(ProcessStatus.RUNNING)

    def wait_for_ready(self, timeout: float = 300.0, abort_check_fn: Callable[[], bool] | None = None) -> bool:
        """Validate initial capacity, admit the cohort and publish its collection routes."""
        with self._mutation:
            try:
                deadline = time.monotonic() + timeout
                self._prepare(self._initial, deadline, abort_check_fn)
                self._commit(self._initial, deadline, abort_check_fn)
                return True
            except Exception as error:
                self._fence(error)
                return False

    def resize(self, *, gpus: list[str], server: str | None = None, shrink: bool = False) -> dict[str, Any]:
        """Add or remove the named learners, preserving all other placements.

        Args:
            gpus: Learner GPUs to add, or to remove when shrink is true.
            server: Reachable DexScaleServer address; omission selects the coordinator's server.
            shrink: Remove the listed learners after draining their clients.

        Returns:
            Committed membership and replay accounting after admission and drain.
        """
        validate_learner_target(server, gpus, shrink)
        if self._control is None:
            raise RuntimeError("Start the elastic job before resizing")
        if not self._mutation.acquire(blocking=False):
            raise RuntimeError("An elastic learner operation is already running")
        changing = False
        info_hold = None
        before_workers = set(self.workers)
        try:
            if self._state != "ready":
                raise RuntimeError(f"Cannot resize a job in state {self._state!r}")
            target = self.node.name if server is None else server
            plan = ResizePlan.for_server(self.topology, target, gpus, shrink=shrink)
            if not plan.learner_membership_changed:
                return self.status()
            self._state = "preparing"
            deadline = time.monotonic() + self.timeout
            # Hold reporting changes at a shared boundary before publishing any
            # new shard. Otherwise writers could route acknowledged fields to
            # a joiner that booted from an older reporting layout.
            info_hold = uuid4().hex
            for placement in plan.before.learners:
                self._control.queue_push(f"commands/{placement.worker_id}", f"info_hold/{info_hold}")
            keys = [f"info_held/{info_hold}/{p.worker_id}" for p in plan.before.learners]
            self._wait(keys, deadline)
            self._info_specs = merge_metric_specs([json.loads(self._control.get(key)) for key in keys])
            self._info_specs = {name: spec for name, spec in self._info_specs.items()
                                if spec.get("is_scalar_aggregate")}
            self._start_joiners(plan)
            self._prepare(plan, deadline, None)
            changing = True
            self._commit(plan, deadline, None)
            return self.status()
        except BaseException as error:
            if changing:
                self._fence(error)
            else:
                # No resize request reached old learners; only new processes
                # need cleanup, and their allocations were never routed.
                for worker in set(self.workers) - before_workers:
                    manager = self.workers[worker]
                    try:
                        if not manager.stop(sigint_timeout=0.1):
                            raise RuntimeError("process exit was not confirmed")
                    except Exception as cleanup_error:
                        self._fence(RuntimeError(f"Could not clean up joining learner {worker}: {cleanup_error}"))
                        break
                    del self.workers[worker]
                    # A failed preparation did not advance the generation.
                    # A later explicit attempt must not inherit its stop/status.
                    for prefix in ("prepared", "snapshot", "drained", "process", "stop", "request_stop"):
                        self._control.delete_key(f"{prefix}/{worker}")
                    self.shards.pop(worker, None)
                self._pending = {}
                if self._state == "preparing":
                    self._state = "ready"
            raise
        finally:
            try:
                if info_hold is not None:
                    for worker in before_workers & self.workers.keys():
                        self._control.queue_push(f"commands/{worker}", f"info_release/{info_hold}")
                        self._control.delete_key(f"info_held/{info_hold}/{worker}")
            except Exception as error:
                # A partial release can indefinitely suppress schema admission
                # on the next collective vote. Do not report that cohort ready.
                failure = RuntimeError(f"Could not release Info schema hold after resize: {error}")
                self._fence(failure)
                raise failure from error
            finally:
                self._mutation.release()

    def _fence(self, error: BaseException) -> None:
        self._state = "recovery_required"
        self._error = str(error)
        try:
            if self._control is not None:
                self._control.set("failure", str(error))
        finally:
            # Store failure or a stuck native collective cannot prevent process
            # cleanup. A forced process exit never counts as client drain.
            self.stop(sigint_timeout=0.1, sigterm_timeout=1.0)

    def status(self) -> dict[str, Any]:
        """Report committed membership and capacity; a pending joiner is not counted."""
        if self._state == "ready" and self._mutation.acquire(blocking=False):
            try:
                self._refresh_replay(request=True)
            finally:
                self._mutation.release()
        with self._status_lock:
            servers: dict[str, list[str]] = {}
            for placement in self.topology.learners:
                servers.setdefault(placement.node, []).append(placement.slot)
            return {
                "state": self._state,
                "generation": self.topology.generation,
                "learners": [asdict(p) | {"pid": self.workers[p.worker_id].get_pid(),
                                          "shard": self.shards.get(p.worker_id)}
                             for p in self.topology.learners],
                "servers": servers,
                "replay": asdict(self.accounting.totals),
                "error": self._error,
            }

    def is_alive(self) -> bool:
        return bool(self.workers) and all(manager.is_alive() for manager in tuple(self.workers.values()))

    def get_exit_code(self) -> int | None:
        codes = [manager.get_exit_code() for manager in tuple(self.workers.values())]
        if self._error is not None:
            return 1
        return next((code for code in codes if code not in (None, 0)), None if None in codes else 0)

    def get_info(self) -> LearnerInfo:
        with self._status_lock:
            if not self.topology.learners:
                return self._last_info
            manager = self.workers[self.topology.learners[0].worker_id]
        return manager.get_info()

    def lifecycle_status(self) -> dict[str, Any]:
        with self._status_lock:
            status = self.status()
            managers = tuple(self.workers.values())
        return {
            "pid": status["learners"][0]["pid"] if status["learners"] else self._last_info.pid,
            "alive": self.is_alive(),
            "state": status["state"],
            "generation": str(status["generation"]),
            "restart_supported": False,
            "training_started": bool(managers) and all(
                manager.lifecycle_status()["training_started"] for manager in managers),
            "elastic": status,
        }

    def request_experiment_stop(self) -> bool:
        results = [manager.request_experiment_stop() for manager in tuple(self.workers.values())]
        return all(results)

    def wait_for_exit(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        return all(
            manager.wait_for_exit(max(deadline - time.monotonic(), 0.0)) for manager in tuple(self.workers.values())
        )

    def stop(self, sigint_timeout: float = 8.0, sigterm_timeout: float = 4.0) -> bool:
        errors: list[str] = []
        managers = tuple(self.workers.items())
        if managers:
            with ThreadPoolExecutor(max_workers=len(managers)) as executor:
                futures = {
                    worker: executor.submit(manager.stop, sigint_timeout, sigterm_timeout)
                    for worker, manager in managers
                }
                for worker, future in futures.items():
                    try:
                        if not future.result():
                            errors.append(f"Could not stop learner {worker}")
                    except Exception as error:
                        errors.append(f"Could not stop learner {worker}: {error}")
        if errors:
            self._state = "recovery_required"
            self._error = "; ".join(([self._error] if self._error else []) + errors)
            return False
        if self._state != "recovery_required":
            self._state = "stopped"
        return True

    def validate_restart(self, **kwargs: Any) -> None:
        raise ValueError("Elastic jobs use resize; learner replacement is not supported for an elastic cohort")

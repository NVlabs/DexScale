"""Iteration-boundary admission for ordinary dex-rl learner processes."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING
from urllib.parse import quote

import torch
import torch.distributed as dist
from torch.distributed import PrefixStore, Store, TCPStore  # pyright: ignore[reportPrivateImportUsage]

from dex_scale.elastic.collectives import ElasticCollectives
from dex_scale.elastic.membership import LearnerMembership
from dex_scale.elastic.replay import ReplayTotals, ShardSnapshot
from dex_scale.elastic.topology import ResizePlan

if TYPE_CHECKING:
    from dex_rl.core.algorithm import Algorithm

    from dex_scale.lifecycle.info_schema import LearnerInfoSchema
    from dex_scale.replay_buffers import SharedGPUStorage
    from dex_scale.replay_buffers.slot_buffer import AcquireReport, DrawReport


@dataclass(frozen=True)
class LearnerConnection:
    """Job-owned rendezvous and the joining process's stable identity."""

    host: str
    port: int
    run_id: str
    worker_id: str
    generation: int
    env_info_name: str
    rank: int
    library: str = "libnccl.so.2"
    timeout: float = 120.0
    info_specs: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all((self.host, self.run_id, self.worker_id, self.env_info_name, self.library)):
            raise ValueError("Elastic admission requires rendezvous, identity and environment discovery")
        if type(self.port) is not int or not 0 < self.port < 65536:
            raise ValueError("Rendezvous port must be in 1..65535")
        if type(self.generation) is not int or self.generation < 1 or self.timeout <= 0:
            raise ValueError("Admission requires a positive generation and timeout")
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError("Initial rank must be nonnegative")


def job_store(store: Store, run_id: str) -> Store:
    """Isolate host control from NCCL rendezvous and other jobs."""
    return PrefixStore(f"job/{quote(run_id, safe='')}", store)


class ElasticWorker:
    """Apply coordinator requests only after the previous update releases its reads.

    Startup registers this owner's replay shard in its node's allocation before
    announcing capacity. A joining process restores training state before it
    trains. Surviving processes never reload that state or their buffers.
    """

    def __init__(
        self,
        connection: LearnerConnection,
        algorithm: Algorithm,
        storage: SharedGPUStorage,
        *,
        configuration_digest: str,
        release_leadership: Callable[[], bytes],
        assume_leadership: Callable[[bytes], None],
        info_schema: LearnerInfoSchema | None = None,
    ) -> None:
        self.connection = connection
        self.storage = storage
        self.algorithm = algorithm
        self.release_leadership = release_leadership
        self.assume_leadership = assume_leadership
        self.info_schema = info_schema
        self.retired = False
        timeout = timedelta(seconds=connection.timeout)
        store = TCPStore(connection.host, connection.port, is_master=False, timeout=timeout)
        self.control = job_store(store, connection.run_id)
        if info_schema is not None:
            info_schema.acknowledge_hold = lambda token, specs: self.control.set(
                f"info_held/{token}/{connection.worker_id}", json.dumps(specs))
        self.collectives = ElasticCollectives(
            store=store,
            run_id=connection.run_id,
            worker_id=connection.worker_id,
            device=algorithm.dist.device,
            library=connection.library,
            timeout=timeout,
        )
        self.membership = LearnerMembership(
            algorithm,
            self.collectives,
            configuration_digest=configuration_digest,
            timeout=timeout,
        )
        self.generation = connection.generation
        self._requested = self.generation
        self._request_error: Exception | None = None
        self._requests: threading.Thread | None = None
        self._retired_inserted = self._retired_trained = 0
        self._capacity: tuple[int, int, int]
        snapshot = ShardSnapshot.capture(connection.worker_id, storage)
        self.start_requests()
        self.control.set(
            f"prepared/{connection.worker_id}",
            json.dumps(
                {
                    "configuration_digest": configuration_digest,
                    "nccl_version": self.collectives.nccl_version,
                    "snapshot": asdict(snapshot),
                }
            ),
        )

    def start_requests(self) -> None:
        """Block on coordinator commands on a separate connection, outside training."""
        connection = self.connection
        inbox = job_store(
            TCPStore(connection.host, connection.port, is_master=False, timeout=timedelta(seconds=connection.timeout)),
            connection.run_id,
        )
        # Idle jobs have no command traffic. Shutdown wakes the blocked receiver.
        inbox.set_timeout(timedelta(days=365))
        receive_command = inbox.queue_pop

        def receive() -> None:
            try:
                while True:
                    command = receive_command(f"commands/{connection.worker_id}").decode()
                    if command == "close":
                        return
                    action, value = command.split("/", 1)
                    if action == "resize":
                        self._requested = int(value)
                    elif action == "snapshot":
                        self.publish_snapshot()
                        inbox.set(f"snapshot_ready/{value}/{connection.worker_id}", "1")
                    elif action == "info_hold":
                        if self.info_schema is None:
                            inbox.set(f"info_held/{value}/{connection.worker_id}", "{}")
                        else:
                            self.info_schema.hold = value
                    elif action == "info_release":
                        if self.info_schema is not None and self.info_schema.hold == value:
                            self.info_schema.hold = None
                    else:
                        raise ValueError(f"Unknown learner command {action!r}")
            except Exception as error:
                self._request_error = error
                logging.getLogger(__name__).exception("Elastic control listener failed")

        self._requests = threading.Thread(target=receive, name="elastic-control", daemon=True)
        self._requests.start()

    def stop_requests(self) -> None:
        """Stop CPU metadata reads before the storage owner tears down its mappings."""
        thread = self._requests
        if thread is not None:
            if thread.is_alive():
                self.control.queue_push(f"commands/{self.connection.worker_id}", "close")
                thread.join(timeout=self.connection.timeout)
                if thread.is_alive():
                    raise TimeoutError("Elastic control listener did not stop")
            self._requests = None

    def _wait(self, key: str) -> bytes:
        deadline = time.monotonic() + self.connection.timeout
        while not self.control.check([key]):
            self.check_health()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Elastic learner timed out waiting for {key}")
            time.sleep(0.01)
        self.check_health()
        return self.control.get(key)

    def check_health(self) -> None:
        """Refuse continued training after the supervisor fences this job."""
        if self.control.check(["failure"]):
            self.collectives.fence()
            raise RuntimeError(self.control.get("failure").decode())

    def apply(self, generation: int) -> bool:
        """Join or leave the requested membership with no outstanding batch lease."""
        changing = False
        try:
            plan = ResizePlan.from_dict(json.loads(self._wait(f"plan/{generation}")))
            if plan.after.generation != generation:
                raise ValueError("Admission generation does not match its plan")
            changing = True
            transfer = bool(plan.before.learners and plan.before.learners[0] != plan.after.learners[0])
            ownership_key = f"leadership/{generation}"
            if transfer and self.connection.worker_id == plan.before.learners[0].worker_id:
                # Store accepts bytes; PyTorch's stub only declares str.
                self.control.set(ownership_key, self.release_leadership())  # pyright: ignore[reportArgumentType]
            admitted = self.membership.apply(plan)
            self.generation = generation
            self.retired = not admitted
            if transfer and self.connection.worker_id == plan.after.learners[0].worker_id:
                self.assume_leadership(self._wait(ownership_key))
                self.control.delete_key(ownership_key)
            if self.retired:
                self.control.set(f"applied/{generation}/{self.connection.worker_id}", "retired")
            return admitted
        except BaseException as error:
            if changing:
                self.control.set("failure", f"Learner {self.connection.worker_id}: {error}")
            self.collectives.fence()
            raise

    def pending(self) -> int:
        """Read the notified generation; the existing boundary vote agrees it."""
        return self._requested if self._request_error is None else -1

    def ready(self) -> None:
        """Acknowledge published IPC, then wait for routing and departing client drain."""
        self.publish_snapshot()
        self.control.set(f"applied/{self.generation}/{self.connection.worker_id}", "ready")
        committed = json.loads(self._wait(f"committed/{self.generation}"))
        self._retired_inserted = committed["retired_inserted"]
        self._retired_trained = committed["retired_trained"]
        self._capacity = (committed["shards"], committed["capacity_slots"], committed["capacity_transitions"])

    def publish_snapshot(self, *, final: bool = False) -> ShardSnapshot:
        """Publish final counters before releasing a successfully drained allocation."""
        snapshot = ShardSnapshot.capture(self.connection.worker_id, self.storage)
        key = f"{'drained' if final else 'snapshot'}/{self.connection.worker_id}"
        self.control.set(key, json.dumps(asdict(snapshot)))
        return snapshot

    def replay_totals(self, report: AcquireReport | DrawReport) -> ReplayTotals:
        """Sum actual counters; a resize never rescales earlier work.

        Shards of one node allocation share its intake/training counters, so
        only the lowest present shard on each node contributes them.
        """
        md = self.storage.metadata
        reports_counters = self.storage.shard_index == min(md.present_shards(), default=self.storage.shard_index)
        complete = report.complete_by_shard[self.storage.shard_index]
        values = torch.tensor(
            [
                report.inserted_transitions if reports_counters else 0,
                report.trained_transitions if reports_counters else 0,
                complete,
                report.filling_slots if reports_counters else 0,
            ],
            dtype=torch.int64,
        )
        self.algorithm.dist.all_reduce(values, dist.ReduceOp.SUM)
        totals = values.tolist()
        totals[0] += self._retired_inserted
        totals[1] += self._retired_trained
        return ReplayTotals(*self._capacity, *totals)

    def close(self) -> None:
        """Drop communication handles after the owner finishes its storage lifecycle."""
        self.stop_requests()
        self.collectives.close()

"""CPU coordination at learner iteration and batch boundaries."""

from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist

from dex_scale.lifecycle.learner_session import LearnerSession

if TYPE_CHECKING:
    from dex_rl.utils.distributed import DistributedContext

    from dex_scale.lifecycle.info_schema import LearnerInfoSchema, SchemaMessage


class LearnerStop:
    """Coordinate a stop without interrupting another rank's training collective.

    One Gloo group serves iteration-stop and batch-ready votes after process-group
    initialization. The CPU integer keeps these waits off the CUDA streams used
    by training and IPC exports. No GPU tensor is read by the control vote.
    """

    def __init__(self, session: LearnerSession, generation: str, *, distributed: bool,
                 context: "DistributedContext | None" = None) -> None:
        self.session = session
        self.generation = generation
        self._vote = torch.zeros(2 if context is None else 3,
                                 dtype=torch.int32 if context is None else torch.int64, device="cpu")
        self._context = context
        self.resize_request: Callable[[], int] | None = None
        self.resize_generation = 0
        self._group = (cast(dist.ProcessGroup, dist.new_group(backend="gloo", timeout=timedelta(minutes=15)))
                       if distributed and context is None else None)
        self.modification = None
        self.info_schema: LearnerInfoSchema | None = None

    def requested(self, *, local_stop: bool = False) -> bool:
        """Vote at a shared host boundary on every rank, before training collectives."""
        endpoint = self.session.read()
        stop = local_stop or (endpoint is not None and endpoint.generation == self.generation
                              and (endpoint.stop_requested or endpoint.state == "stopped"))
        pending = (self.modification is not None and endpoint is not None
                   and endpoint.generation == self.generation and endpoint.modification_pending)
        code = 2 if stop else 1 if pending else 0
        self._vote[0] = code
        self._vote[-1] = (self.info_schema.pending(endpoint.info_revision)
                         if self.info_schema is not None and endpoint is not None else 0)
        if self._context is not None:
            generation = self.resize_request() if self.resize_request is not None else 0
            self._vote[1] = generation if generation >= 0 else torch.iinfo(torch.int64).max
            self._context.all_reduce(self._vote, op=dist.ReduceOp.MAX)
            self.resize_generation = int(self._vote[1])
            if self.resize_generation == torch.iinfo(torch.int64).max:
                raise RuntimeError("Elastic control listener failed; cohort must stop")
            code = int(self._vote[0])
        elif self._group is not None:
            dist.all_reduce(self._vote, op=dist.ReduceOp.MAX, group=self._group)
            code = int(self._vote[0])
        if code == 2:
            return True
        if code == 1:
            self.modification.process(self._group)
        if self.info_schema is not None:
            schema_action = int(self._vote[-1])
            if schema_action == 2:
                self.info_schema.hold_at_boundary()
            elif schema_action == 1:
                self.info_schema.process(self._gather_info)
        return False

    def _gather_info(self, value: "SchemaMessage") -> list["SchemaMessage"]:
        """Control traffic only when a reporting schema actually changes."""
        if self._context is not None:
            return self._context.all_gather_object(value)
        if self._group is None:
            return [value]
        gathered = [None] * dist.get_world_size(self._group)
        dist.all_gather_object(gathered, value, group=self._group)
        return gathered

    def close(self) -> None:
        """Release the control group before the training group is destroyed."""
        if self._group is not None:
            group, self._group = self._group, None
            dist.destroy_process_group(group)

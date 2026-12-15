"""One managed learner per physical GPU, independent of CUDA ordinal aliases."""

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID


@contextmanager
def learner_slot(
    device_uuid: str, run_name: str, *, directory: Path = Path("/tmp/dex_scale_learner_slots")
) -> Iterator[None]:
    """Hold a node-local slot until learner teardown or process exit.

    Files deliberately remain after release: unlinking a locked inode would let
    another opener acquire a different inode for the same GPU.
    """
    device_uuid = str(UUID(device_uuid))
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / f"{device_uuid}.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"GPU {device_uuid} already has a managed learner") from None
        try:
            handle.seek(0)
            handle.truncate()
            json.dump({"pid": os.getpid(), "run_name": run_name}, handle)
            handle.flush()
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

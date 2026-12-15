"""CPU learner executable for real torchrun lifecycle integration tests."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.lifecycle.learner_stop import LearnerStop


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer_name", required=True)
    parser.add_argument("--logdir", type=Path, required=True)
    args, _ = parser.parse_known_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    local_size = int(os.environ["LOCAL_WORLD_SIZE"])
    session = LearnerSession(args.buffer_name)
    generation = None
    stop = None
    try:
        if local_rank == 0:
            generation = session.begin(owner_count=local_size,
                                       launch_id=os.environ.get('DEX_SCALE_LEARNER_LAUNCH_ID', ''))
        else:
            deadline = time.monotonic() + 30
            while generation is None:
                endpoint = session.read()
                if endpoint is not None and endpoint.state == "starting":
                    generation = endpoint.generation
                elif time.monotonic() > deadline:
                    raise TimeoutError("local owner did not publish a starting allocation")
                else:
                    time.sleep(0.01)
        dist.init_process_group("gloo", timeout=timedelta(seconds=45))
        stop = LearnerStop(session, generation, distributed=True)
        value = torch.tensor([dist.get_rank() + 1])
        dist.all_reduce(value)
        expected = dist.get_world_size() * (dist.get_world_size() + 1) // 2
        if value.item() != expected:
            raise RuntimeError("cross-node collective did not include all learner ranks")
        for _ in range(30):
            stop.requested()
        samples = []
        for _ in range(200):
            started = time.perf_counter()
            stop.requested()
            samples.append(time.perf_counter() - started)
        args.logdir.mkdir(parents=True, exist_ok=True)
        record = {
            "pid": os.getpid(), "pgid": os.getpgid(0), "rank": dist.get_rank(),
            "local_rank": local_rank, "world_size": dist.get_world_size(),
            "generation": generation, "collective": expected,
            "vote_median_us": statistics.median(samples) * 1e6,
            "vote_p95_us": sorted(samples)[189] * 1e6,
        }
        (args.logdir / f"{args.buffer_name}_{generation}_rank{local_rank}.json").write_text(json.dumps(record))
        dist.barrier()
        if local_rank == 0:
            session.publish_ready(generation)
        iterations = 0
        votes = []
        while True:
            started = time.perf_counter()
            requested = stop.requested()
            votes.append(time.perf_counter() - started)
            if requested:
                break
            value.fill_(dist.get_rank() + 1)
            dist.all_reduce(value)
            if value.item() != expected:
                raise RuntimeError("active collective disagreed across learner ranks")
            iterations += 1
            time.sleep(0.002 * (local_rank + 1))
        record.update(iterations=iterations, stop_votes=len(votes), vote_seconds=sum(votes) / len(votes))
        (args.logdir / f"{args.buffer_name}_{generation}_rank{local_rank}.json").write_text(json.dumps(record))
    except KeyboardInterrupt:
        pass
    finally:
        if generation is not None:
            session.invalidate(generation)
            if stop is not None:
                stop.close()
            if dist.is_initialized():
                dist.destroy_process_group()
            session.finish(generation, rank=local_rank)
        session.release_owner()


if __name__ == "__main__":
    main()

"""Node-local supervision for one learner admitted by a running elastic job."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from datetime import timedelta
from typing import TextIO

from torch.distributed import TCPStore  # pyright: ignore[reportPrivateImportUsage]

from dex_scale.elastic.worker import LearnerConnection, job_store
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.utils.env_info_sharing import EnvInfoSharing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--metadata_seal", default=None)
    parser.add_argument("--dex_server_port", type=int, default=None)
    args = parser.parse_args()
    settings = json.loads(args.settings)
    connection = LearnerConnection(**settings["elastic_connection"])
    control = job_store(
        TCPStore(
            connection.host,
            connection.port,
            is_master=False,
            timeout=timedelta(seconds=connection.timeout),
        ),
        connection.run_id,
    )
    worker = connection.worker_id
    manager = LearnerManager(**settings)

    def output(stream: TextIO, label: str) -> None:
        for line in stream:
            print(f"{label}: {line}", end="", flush=True)

    def interrupted(signum: int, frame) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    metadata_seal = None
    if args.metadata_seal is not None:
        from dex_scale.utils.surgery_metadata import MetadataSeal

        metadata_seal = MetadataSeal(**json.loads(args.metadata_seal))
    environment = json.loads(args.environment)
    # Keep metadata across shard retirement, without constraining another job reusing the allocation name.
    publication_name = EnvInfoSharing.job_env_info_name(settings["buffer_name"], connection.run_id)
    EnvInfoSharing.save_env_info(publication_name, *environment, metadata_seal=metadata_seal)
    EnvInfoSharing.save_env_info(connection.env_info_name, *environment, metadata_seal=metadata_seal)

    def publish() -> None:
        status = manager.lifecycle_status()
        code = manager.get_exit_code()
        control.set(
            f"process/{worker}",
            json.dumps(
                {
                    **status,
                    "exit_code": 1 if code is None and not status["alive"] else code,
                }
            ),
        )

    try:
        if not manager.start(output):
            raise RuntimeError("Could not launch the joining learner")
        while manager.is_alive():
            publish()
            if control.check(["failure"]):
                manager.stop(sigint_timeout=0.1, sigterm_timeout=1.0)
                break
            if control.check([f"stop/{worker}"]):
                manager.stop(*json.loads(control.get(f"stop/{worker}")))
                break
            if control.check([f"request_stop/{worker}"]):
                manager.request_experiment_stop()
            time.sleep(0.1)
        code = manager.get_exit_code()
        return 1 if code is None else code
    finally:
        if manager.is_alive() and not manager.stop(sigint_timeout=0.1, sigterm_timeout=1.0):
            raise RuntimeError("Could not stop the node's learner")
        try:
            publish()
        finally:
            EnvInfoSharing.cleanup(connection.env_info_name)


if __name__ == "__main__":
    sys.exit(main())

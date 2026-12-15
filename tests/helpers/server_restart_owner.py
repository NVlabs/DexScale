"""Exercise the real serve owner and HTTP listener without Isaac Sim or GPUs."""

from dex_scale.server.server import DexScaleServer
from dex_scale.runners.worker_pool import main


def start_empty_pool(self: DexScaleServer) -> None:
    self.worker_pool.start()


if __name__ == "__main__":
    DexScaleServer.start_worker_pool = start_empty_pool
    main()

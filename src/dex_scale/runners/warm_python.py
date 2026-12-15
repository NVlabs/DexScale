"""Torchrun's ordinary child proxy for a fresh, server-preloaded Python rank."""

import os
import signal
import sys

from dex_scale.utils.warm_broker import RemoteWarmProcess
from dex_scale.utils.warm_process import WARM_ENV


def main() -> None:
    process = RemoteWarmProcess(
        [sys.executable, "-m", *sys.argv[1:]], env=dict(os.environ), address=os.environ[WARM_ENV], stdout=1, stderr=2
    )
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda received, frame: process.send_signal(received))
    code = process.wait()
    if code < 0:
        signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    raise SystemExit(code)


if __name__ == "__main__":
    main()

"""Exit abruptly after creating a warm child, exercising its lifetime fence."""

import json
import os
import sys

from dex_scale.utils.warm_broker import RemoteWarmProcess
from dex_scale.utils.warm_process import WARM_ENV


def main() -> None:
    process = RemoteWarmProcess([sys.executable, sys.argv[1]], env=dict(os.environ), address=os.environ[WARM_ENV])
    assert process.stdout.readline().strip() == "ready"
    print(json.dumps({"id": process.identity, "pid": process.pid}), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()

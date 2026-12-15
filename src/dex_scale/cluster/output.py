"""Terminal styling for human-readable CLI messages."""

import os
import re
import sys

_SGR = re.compile(r"\x1b\[[0-9;]*m")


def print_status(text: str) -> None:
    """Keep status colours on terminals; omit them in pipes or with NO_COLOR."""
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        text = _SGR.sub("", text)
    print(text)

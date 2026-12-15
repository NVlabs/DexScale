"""Utilities for script manipulation and execution."""

import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import List


def publish_script(directory: Path, name: str, content: str) -> Path:
    """Publish a complete queue file without overwriting another submission.

    Staging files stay outside the worker's ``*.py`` scan. An atomic hard link
    refuses occupied names, including concurrently published requests.
    """
    destination = directory / name
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory,
        prefix=".submission_", suffix=".pending", delete=False,
    ) as staging:
        staging_path = Path(staging.name)
        try:
            staging.write(content)
            staging.close()
            while True:
                try:
                    os.link(staging_path, destination)
                    return destination
                except FileExistsError:
                    destination = directory / f"{Path(name).stem}_{uuid.uuid4().hex}.py"
        finally:
            staging_path.unlink(missing_ok=True)


def inject_cli_args(content: str, args: List[str]) -> str:
    """
    Inject CLI arguments into Python script content.
    
    Inserts sys.argv.extend() after the last top-level import statement.
    Ensures 'sys' is imported before using it.
    
    Args:
        content: Python script content
        args: List of CLI arguments to inject
    
    Returns:
        Modified script content with arguments injected
    """
    lines = content.split('\n')
    last_import_idx = 0
    has_sys_import = False
    
    # Find last import and check if sys is already imported
    for i, line in enumerate(lines):
        stripped = line.strip()
        if line and not line[0].isspace() and stripped.startswith(('import ', 'from ')):
            last_import_idx = i
            # Check if this line imports sys
            if stripped == 'import sys' or stripped.startswith('import sys,') or stripped.startswith('import sys '):
                has_sys_import = True
            elif 'import' in stripped and 'sys' in stripped.split():
                # Handle cases like "import os, sys, time"
                parts = stripped.replace(',', ' ').split()
                if 'sys' in parts:
                    has_sys_import = True
    
    # Build the injection string
    injection = []
    if not has_sys_import:
        injection.append("import sys")
    injection.append(f"sys.argv.extend({args})")
    
    # Insert after last import
    lines.insert(last_import_idx + 1, "\n" + "\n".join(injection) + "\n")
    return '\n'.join(lines)



def finished_script_marker(directory: Path, script_path: Path, since: float | None) -> Path | None:
    """Newest ``<stem>[_<timestamp>]<suffix>`` in ``directory`` moved there at or after ``since``."""
    if not directory.is_dir():
        return None
    # Moving a script preserves mtime; inode change time records this attempt's move.
    candidates = [
        path for path in directory.glob(f"{script_path.stem}*{script_path.suffix}")
        if (path.name == script_path.name or
            re.fullmatch(re.escape(script_path.stem) + r"_\d{8}_\d{6}", path.stem))
        and (since is None or path.stat().st_ctime >= since)
    ]
    return max(candidates, key=lambda path: path.stat().st_ctime) if candidates else None


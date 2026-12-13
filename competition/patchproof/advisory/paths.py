"""Confinement of fresh advisory outputs and validation work directories."""

import os
from pathlib import Path


def confine_fresh_paths(*paths, fresh_output: Path, fresh_data: Path, workdirs=()) -> None:
    """Reject writes outside the fresh tree; the final data file is allowed only as a file output."""
    # Keep the allowed locations lexical so a symlink cannot redirect the fresh root itself.
    output = Path(os.path.abspath(fresh_output))
    data = Path(os.path.abspath(fresh_data))
    for path in (*paths, *workdirs):
        resolved = Path(path).resolve()
        if resolved.is_relative_to(output) or (path not in workdirs and resolved == data):
            continue
        raise SystemExit(
            f"refusing to write {path}: --fresh outputs and work directories must stay under {output}; "
            f"only a file output may use {data}"
        )

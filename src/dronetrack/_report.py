"""Write local reports without replacing inputs or exposing partial output."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
import tempfile


def _check_destination(path: Path, inputs: list[Path]) -> None:
    try:
        target = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(target.st_mode):
        raise ValueError("Report destination must be a regular file, not a directory or link")
    for source in inputs:
        try:
            info = source.stat()
        except FileNotFoundError:
            continue  # An optional model may not have been loaded.
        if os.path.samestat(target, info):
            raise ValueError("Report cannot replace an input file")


@contextmanager
def open_report(path: Path | None, inputs: list[Path]):
    if path is None:
        yield None
        return
    # Creating a missing parent can make a path containing '..' refer to an input.
    path.parent.mkdir(parents=True, exist_ok=True)
    _check_destination(path, inputs)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temp:
            yield temp
        _check_destination(path, inputs)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)

"""Atomic local JSON storage for completed snapshots and checkpoints."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_snapshot(path: Path, dataset: dict, *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(dataset, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
        if overwrite:
            temporary.replace(path)
        else:
            path.hardlink_to(temporary)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

"""Read active display records without blocking the TUI's Python interpreter."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def active_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.active")


def queue_version(stat: os.stat_result) -> list[int]:
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def active_state(state: dict) -> dict:
    return {**state, "tasks": [
        task for task in state.get("tasks", [])
        if task.get("status") in ("queued", "launching", "running")
    ]}


def read_active_state(path: str | Path) -> dict:
    path = Path(path)
    try:
        with path.open() as stream:
            try:
                snapshot = json.loads(active_path(path).read_bytes())
                if snapshot["version"] == queue_version(os.fstat(stream.fileno())):
                    return active_state(snapshot["state"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
            return active_state(json.load(stream))
    except FileNotFoundError:
        return {"tasks": []}


if __name__ == "__main__":
    json.dump(read_active_state(sys.argv[1]), sys.stdout, separators=(",", ":"))

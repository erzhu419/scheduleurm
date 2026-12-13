"""Durable pending pulls outside queue.json. All mutations own the scheduler lock."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable, Iterator


def backlog_path(archive_file: Path) -> Path:
    return archive_file.with_suffix(".result_sync.sqlite3")


def _path_key(value) -> str:
    return os.path.normpath(os.path.expanduser(str(value).rstrip("/"))) if value else ""


def result_destinations(task: dict) -> set[str]:
    """Mirror the executor's per-directory mapping, including a local base."""
    paths = set(task.get("local_result_dirs") or [])
    base = task.get("local_result_dir")
    if base:
        paths.add(base)
    local = task.get("local_result_dirs") or []
    for i, remote in enumerate(task.get("result_dirs") or []):
        if i < len(local) and local[i]:
            continue
        paths.add(os.path.join(base, os.path.basename(remote.rstrip("/"))) if base else remote)
    if not paths and task.get("result_dir"):
        paths.add(task["result_dir"])
    return {_path_key(path) for path in paths if path}


def append_history(archive_file: Path, tasks: list[dict]) -> None:
    if not tasks:
        return
    archive_file.parent.mkdir(parents=True, exist_ok=True)
    with archive_file.open("a+b") as stream:
        # Isolate a torn last line so a retry cannot invalidate the first new record.
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        for task in tasks:
            stream.write(json.dumps(task, default=str).encode("utf-8") + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def store_records(archive_file: Path, *, pending: list[dict], history: list[dict],
                  create: bool = False) -> None:
    """Commit full records before removing hot rows, or before dropping a cold claim.

    If interrupted after the JSONL append, a retry can repeat a history record.
    A surviving queue row takes precedence over its pending copy until the next
    successful compaction. Never recreate a missing active database.
    """
    path = backlog_path(archive_file)
    if create and not pending and not path.exists():
        append_history(archive_file, history)
        return
    if not create and not path.is_file():
        raise FileNotFoundError(f"Missing result-sync backlog: {path}")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = "rwc" if create else "rw"
    with closing(sqlite3.connect(f"{path.absolute().as_uri()}?mode={mode}", uri=True)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA synchronous = FULL")
        if create:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS pending (
                    task_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS destinations (
                    task_id TEXT REFERENCES pending(task_id) ON DELETE CASCADE,
                    path TEXT NOT NULL, PRIMARY KEY (task_id, path));
                CREATE INDEX IF NOT EXISTS by_path ON destinations (path, task_id);
            """)
        for task in pending:
            key = task["id"]
            db.execute(
                "INSERT INTO pending VALUES (?, ?) ON CONFLICT(task_id) "
                "DO UPDATE SET payload = excluded.payload",
                (key, json.dumps(task, default=str, separators=(",", ":"))),
            )
            db.execute("DELETE FROM destinations WHERE task_id = ?", (key,))
            db.executemany("INSERT INTO destinations VALUES (?, ?)",
                           ((key, dest) for dest in result_destinations(task)))
        append_history(archive_file, history)
        db.executemany("DELETE FROM pending WHERE task_id = ?",
                       ((task.get("id"),) for task in history))


def _read(archive_file: Path):
    path = backlog_path(archive_file)
    if not path.is_file():
        raise FileNotFoundError(f"Missing result-sync backlog: {path}")
    return closing(sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True))


def pending_task(archive_file: Path, task_id: str) -> dict | None:
    with _read(archive_file) as db:
        row = db.execute("SELECT payload FROM pending WHERE task_id = ?", (task_id,)).fetchone()
        return json.loads(row[0]) if row else None


def _matching_ids(db, paths: Iterable[str]) -> set[str]:
    return {
        task_id
        for path in paths
        for (task_id,) in db.execute("SELECT task_id FROM destinations WHERE path = ?", (path,))
    }


def conflict_id(state: dict, archive_file: Path, destinations: Iterable[str]) -> str | None:
    if not state.get("result_sync_backlog"):
        return None
    with _read(archive_file) as db:
        matches = _matching_ids(db, {_path_key(path) for path in destinations if path})
        matches.difference_update(task.get("id") for task in state.get("tasks", []))
        return min(matches, default=None)


def pending_tasks(archive_file: Path, *, exclude: set[str] | None = None,
                  dependencies: set[str] | None = None) -> Iterator[dict]:
    """Use the destination index for dependencies and a streaming cursor otherwise."""
    with _read(archive_file) as db:
        if dependencies is None:
            rows = db.execute("SELECT task_id, payload FROM pending ORDER BY rowid")
        else:
            ids = _matching_ids(db, dependencies)
            rows = (db.execute("SELECT task_id, payload FROM pending WHERE task_id = ?",
                               (key,)).fetchone() for key in sorted(ids))
        for task_id, payload in rows:
            if not exclude or task_id not in exclude:
                yield json.loads(payload)

"""Queue archive helpers for scheduleurm.

Hot tasks live in queue.json. Older records move to JSONL history, except
pending remote pulls kept in a companion SQLite database until committed.
"""
from __future__ import annotations

import json
import mmap
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Optional


try:
    from scheduler_result_sync import backlog
    from scheduler_result_sync.state import _dependency_priority, _dependency_result_paths
except ModuleNotFoundError:
    from ..scheduler_result_sync import backlog
    from ..scheduler_result_sync.state import _dependency_priority, _dependency_result_paths


TERMINAL_ARCHIVE_STATUSES = frozenset({"done", "failed", "cancelled", "forgotten"})


def _archive_plan(
    state: dict, age_days: float, max_hot_terminal: Optional[int],
    extra_archive_predicate, now_fn, node_configs, result_sync_max_attempts,
):
    """Use exactly the same selection for dry runs and durable compaction."""
    cutoff = now_fn() - max(0.0, float(age_days)) * 86400
    tasks = state.get("tasks", [])
    dependencies = _dependency_result_paths(tasks)
    ids = Counter(task.get("id") for task in tasks)
    terminal = [task for task in tasks if task.get("status") in TERMINAL_ARCHIVE_STATUSES]
    reasons, pending, remaining = {}, set(), []
    for task in terminal:
        if (task.get("status") == "done" and not task.get("result_synced_at")
                and (task.get("result_dir") or task.get("result_dirs"))):
            node = task.get("node")
            info = (node_configs or {}).get(node)
            if task.get("result_syncing_at") or _dependency_priority(task, dependencies) == 0:
                pending.add(id(task))
                continue
            exhausted = (result_sync_max_attempts is not None and
                         int(task.get("result_sync_attempts") or 0) >= result_sync_max_attempts)
            if not exhausted and node != "local":
                pending.add(id(task))
                # Unknown, retired, or ambiguous records remain protected in the hot queue.
                if (not info or not info.get("host") or info.get("retired")
                        or not task.get("id") or ids[task["id"]] != 1):
                    continue
        try:
            ts = float(task.get("finished_at") or task.get("cancelled_at") or task.get("submitted_at") or 0)
        except (ValueError, TypeError):
            ts = 0.0
        if ts and ts < cutoff:
            reasons[id(task)] = "age"
            continue
        if extra_archive_predicate is not None:
            try:
                if extra_archive_predicate(task):
                    reasons[id(task)] = "extra"
                    continue
            except Exception:
                pass
        remaining.append((ts, task))
    if max_hot_terminal is not None:
        try:
            keep_limit = max(0, int(max_hot_terminal))
        except (ValueError, TypeError):
            keep_limit = 0
        excess = len(remaining) - keep_limit
        if excess > 0:
            remaining.sort(key=lambda item: (item[0], str(item[1].get("id") or "")))
            for _, task in remaining[:excess]:
                reasons[id(task)] = "excess"
    return terminal, reasons, pending


def archive_terminal_tasks(
    state: dict,
    *,
    archive_file: Path,
    age_days: float,
    max_hot_terminal: Optional[int] = None,
    extra_archive_predicate: Optional[Callable[[dict], bool]] = None,
    now_fn: Callable[[], float] = time.time,
    node_configs: Optional[dict] = None,
    result_sync_max_attempts: Optional[int] = None,
) -> int:
    """Persist history and any pending pulls before pruning caller-owned state."""
    terminal, reasons, pending = _archive_plan(
        state, age_days, max_hot_terminal, extra_archive_predicate, now_fn,
        node_configs, result_sync_max_attempts,
    )
    if not reasons:
        return 0
    cold, history = [], []
    for task in terminal:
        if id(task) in reasons:
            (cold if id(task) in pending else history).append(task)
    try:
        backlog.store_records(archive_file, pending=cold, history=history,
                              create=not state.get("result_sync_backlog"))
    except Exception as exc:
        warnings.warn(f"Task compaction failed, retaining hot records: {exc}", RuntimeWarning)
        return 0
    if cold:
        state["result_sync_backlog"] = backlog.backlog_path(archive_file).name
    state["tasks"] = [task for task in state["tasks"] if id(task) not in reasons]
    return len(reasons)


def compact_age_days_from_args(args, *, default_age_days: float) -> float:
    if getattr(args, "all_terminal", False):
        return 0.0
    if getattr(args, "age_hours", None) is not None:
        return max(0.0, float(args.age_hours)) / 24.0
    if getattr(args, "age_days", None) is not None:
        return max(0.0, float(args.age_days))
    return max(0.0, float(default_age_days))


def terminal_archive_stats(
    state: dict,
    age_days: float,
    *,
    max_hot_terminal: Optional[int] = None,
    extra_archive_predicate: Optional[Callable[[dict], bool]] = None,
    now_fn: Callable[[], float] = time.time,
    node_configs: Optional[dict] = None,
    result_sync_max_attempts: Optional[int] = None,
) -> dict:
    terminal, reasons, pending = _archive_plan(
        state, age_days, max_hot_terminal, extra_archive_predicate, now_fn,
        node_configs, result_sync_max_attempts,
    )
    selected = [task for task in terminal if id(task) in reasons]
    counts = Counter(reasons.values())
    return {
        "count": len(selected),
        "age_count": counts["age"],
        "extra_count": counts["extra"],
        "excess_count": counts["excess"],
        "terminal_total": len(terminal),
        "pending_result_sync_count": len(pending),
        "result_sync_backlog_count": len(pending.intersection(reasons)),
        "max_hot_terminal": max_hot_terminal,
        "approx_bytes": sum(len(json.dumps(task, ensure_ascii=False, default=str).encode("utf-8"))
                            for task in selected),
        "by_status": dict(Counter(task["status"] for task in selected)),
    }


def load_archive_tasks(archive_file: Path, *, limit: Optional[int] = None) -> list[dict]:
    """Load JSONL history and pending pulls.

    Bad lines are skipped so one torn archival write does not break diagnostics.
    A positive ``limit`` returns the most recent records.
    """
    tasks: list[dict] = []
    try:
        with open(archive_file, "rb") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if isinstance(record, dict):
                    tasks.append(record)
    except Exception:
        pass
    if backlog.backlog_path(archive_file).exists():
        tasks.extend(backlog.pending_tasks(archive_file))
    if limit and len(tasks) > limit:
        return tasks[-limit:]
    return tasks


def _archived_by_id(archive_file: Path, task_id: str, expect_backlog: bool) -> Optional[dict]:
    """Search newest first without decoding a multi-gigabyte history into RAM."""
    if expect_backlog or backlog.backlog_path(archive_file).exists():
        task = backlog.pending_task(archive_file, task_id)
        if task is not None:
            return task
    if not archive_file.exists() or not archive_file.stat().st_size:
        return None
    needle = json.dumps(task_id).encode()
    with archive_file.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        end = len(data)
        while end:
            pos = data.rfind(needle, 0, end)
            if pos < 0:
                break
            start = data.rfind(b"\n", 0, pos) + 1
            data.seek(start)
            end = start
            try:
                task = json.loads(data.readline())
            except (ValueError, UnicodeError):
                continue
            if isinstance(task, dict) and task.get("id") == task_id:
                return task
    return None


def find_task_record(
    task_id: str,
    state: dict,
    *,
    include_archive: bool = True,
    archive_loader: Optional[Callable[[], Iterable[dict]]] = None,
    archive_file: Optional[Path] = None,
) -> tuple[Optional[dict], str]:
    """Find a task in hot state first, then archive.

    If multiple archived records share an id, the newest appended record wins,
    matching the legacy JSONL scan behavior.
    """
    for task in state.get("tasks", []):
        if task.get("id") == task_id:
            return task, "queue"
    if include_archive and archive_file is not None:
        task = _archived_by_id(archive_file, task_id, bool(state.get("result_sync_backlog")))
        return (task, "archive") if task is not None else (None, "")
    if include_archive and archive_loader is not None:
        found = None
        for task in archive_loader():
            if task.get("id") == task_id:
                found = task
        if found is not None:
            return found, "archive"
    return None, ""

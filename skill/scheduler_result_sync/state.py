from __future__ import annotations

try:
    from scheduler_transport.budget import transport_waiting
except ModuleNotFoundError:
    from ..scheduler_transport.budget import transport_waiting

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .backlog import pending_task, pending_tasks, result_destinations, store_records
from .disk_guard import check_local_disk_space, low_disk_waiting


def _sync_waiting(msg: str) -> bool:
    return transport_waiting(msg) or low_disk_waiting(msg)


@dataclass(frozen=True)
class ResultSyncDeps:
    state_lock: Callable[..., Any]
    load_state: Callable[[], dict]
    save_state: Callable[[dict], Any]
    notify: Callable[..., Any]
    node_configs: dict
    infer_bapr_result_dirs_from_cmd: Callable[[str, str], list]
    sync_one_result: Callable[[dict], tuple[bool, str]]
    result_sync_timeout_s: int
    result_sync_stale_grace_s: int
    result_sync_max_per_cycle: int
    result_sync_dependency_max_per_cycle: int
    result_sync_max_attempts: int
    now: Callable[[], float]
    getpid: Callable[[], int] = lambda: 0
    pid_alive: Callable[[int], bool] = lambda _pid: False
    archive_file: Optional[Path] = None
    result_sync_min_free_gb: float = 0.0
    result_sync_host_check_paths: tuple[str, ...] = ()
    result_sync_disk_check: Optional[Callable[[Optional[str]], tuple[bool, str]]] = None


def _notify(deps: ResultSyncDeps, event_type: str, payload: dict) -> None:
    try:
        deps.notify(event_type, payload, feishu_enabled=False)
    except Exception:
        pass


def _candidate_from_task(task: dict, result_dir, result_dirs: list, host) -> dict:
    candidate = {
        "id": task["id"],
        "node": task.get("node"),
        "host": host,
        "result_dir": result_dir,
        "local_result_dir": task.get("local_result_dir") or result_dir,
    }
    if result_dirs:
        candidate["result_dirs"] = result_dirs
        if task.get("local_result_dirs"):
            candidate["local_result_dirs"] = list(task.get("local_result_dirs") or [])
        elif task.get("local_result_dir"):
            candidate["local_result_dir_base"] = task.get("local_result_dir")
        candidate["result_dir"] = result_dirs[0]
        candidate["local_result_dir"] = task.get("local_result_dir") or result_dirs[0]
    return candidate


def _dependency_result_paths(tasks: list[dict]) -> set[str]:
    paths = set()
    for waiter in tasks:
        if waiter.get("status") not in {"queued", "launching"}:
            continue
        waits = waiter.get("wait_for_files") or []
        if isinstance(waits, str):
            waits = [waits]
        for wait_file in waits:
            path = str(wait_file).rstrip("/")
            if path in paths:
                continue
            # A producer directory may contain the prerequisite several levels down.
            while path:
                paths.add(path)
                path = path.rpartition("/")[0]
            if str(wait_file).startswith("/"):
                paths.add("")
    return paths


def _dependency_priority(task: dict, dependency_paths: set[str]) -> int:
    return 0 if dependency_paths and result_destinations(task) & dependency_paths else 1


def _ordered_tasks(tasks, dependency_paths, archive_file):
    """Prefer prerequisites in either store, then the hot queue, then old pulls."""
    hot_ids = {task.get("id") for task in tasks}
    hot = [(task, _dependency_priority(task, dependency_paths))
           for task in tasks if task.get("status") == "done" and not task.get("result_synced_at")]
    for priority in (0, 1):
        for task, rank in hot:
            if rank == priority:
                yield priority, task, False
        if archive_file is None or (priority == 0 and not dependency_paths):
            continue
        for task in pending_tasks(
            archive_file, exclude=hot_ids, dependencies=dependency_paths if priority == 0 else None
        ):
            if priority == 0:
                hot_ids.add(task["id"])  # Do not retry dependencies in the ordinary pass.
            yield priority, task, True


def _snapshot_candidates(
    limit: int,
    dependency_limit: int,
    deps: ResultSyncDeps,
) -> list[dict]:
    stale_threshold = deps.result_sync_timeout_s + deps.result_sync_stale_grace_s
    candidates = []
    dependency_candidates = 0
    with deps.state_lock(purpose="result-sync:claim"):
        state = deps.load_state()
        now = deps.now()
        tasks = list(state.get("tasks", []))
        dependency_paths = _dependency_result_paths(tasks)
        archive_file = deps.archive_file if state.get("result_sync_backlog") else None
        claims = []
        for priority, task, cold in _ordered_tasks(tasks, dependency_paths, archive_file):
            is_dependency = priority == 0
            if is_dependency:
                if dependency_candidates >= dependency_limit:
                    continue
            elif len(candidates) >= limit:
                break
            if task.get("status") != "done":
                continue
            result_dir = task.get("result_dir")
            result_dirs = list(task.get("result_dirs") or [])
            if not result_dir and not result_dirs:
                result_dirs = deps.infer_bapr_result_dirs_from_cmd(
                    task.get("cmd", ""),
                    task.get("cwd", ""),
                )
            if not result_dir and not result_dirs:
                continue
            if task.get("result_synced_at"):
                continue
            if int(task.get("result_sync_attempts") or 0) >= deps.result_sync_max_attempts:
                continue
            node = task.get("node")
            if not node:
                continue
            node_info = deps.node_configs.get(node, {}) or {}
            if node_info.get("retired"):
                continue
            host = node_info.get("host")
            if not host:
                continue
            syncing_at = task.get("result_syncing_at")
            if syncing_at:
                age = now - float(syncing_at)
                owner_pid = int(task.get("result_syncing_pid") or 0)
                owner_dead = owner_pid > 0 and not deps.pid_alive(owner_pid)
                if age < stale_threshold and not owner_dead:
                    continue
                _notify(
                    deps,
                    "result_sync_claim_reclaimed",
                    {
                        "task_id": task["id"],
                        "stale_age_s": int(age),
                        "owner_pid": owner_pid or None,
                        "owner_dead": owner_dead,
                    },
                )
            task["result_syncing_at"] = now
            task["result_syncing_pid"] = deps.getpid()
            candidates.append(_candidate_from_task(task, result_dir, result_dirs, host))
            if cold:
                claims.append(task)
            if is_dependency:
                dependency_candidates += 1
                if dependency_candidates >= dependency_limit and len(candidates) >= limit:
                    break
            elif len(candidates) >= limit:
                break
        if claims:
            store_records(archive_file, pending=claims, history=[])
        if len(candidates) > len(claims):
            deps.save_state(state)
    return candidates


def _commit_results(results: list[tuple[str, bool, str]], deps: ResultSyncDeps) -> None:
    with deps.state_lock():
        state = deps.load_state()
        by_id = {task["id"]: task for task in state.get("tasks", [])}
        archive_file = deps.archive_file if state.get("result_sync_backlog") else None
        pending, history = [], []
        changed_hot = False
        for task_id, ok, msg in results:
            cold = task_id not in by_id and archive_file is not None
            task = pending_task(archive_file, task_id) if cold else by_id.get(task_id)
            if not task:
                continue
            if cold and task.get("result_syncing_pid") != deps.getpid():
                continue
            changed_hot |= not cold
            task.pop("result_syncing_at", None)
            task.pop("result_syncing_pid", None)
            if task.get("status") != "done":
                continue
            if ok:
                task["result_synced_at"] = deps.now()
                task["result_sync_error"] = None
            else:
                task["result_sync_error"] = msg[:300]
                if not _sync_waiting(msg):
                    task["result_sync_attempts"] = int(task.get("result_sync_attempts") or 0) + 1
            if cold:
                if ok or int(task.get("result_sync_attempts") or 0) >= deps.result_sync_max_attempts:
                    history.append(task)
                else:
                    pending.append(task)
        if pending or history:
            store_records(archive_file, pending=pending, history=history)
        if changed_hot:
            deps.save_state(state)


def sync_completed_results_outside_lock(
    max_candidates: Optional[int] = None,
    *,
    deps: ResultSyncDeps,
) -> None:
    if deps.result_sync_disk_check is not None:
        ok_disk, disk_msg = deps.result_sync_disk_check(None)
    elif float(deps.result_sync_min_free_gb or 0.0) > 0.0:
        ok_disk, disk_msg = check_local_disk_space(
            None,
            min_free_gb=deps.result_sync_min_free_gb,
            extra_check_paths=deps.result_sync_host_check_paths,
        )
    else:
        ok_disk, disk_msg = True, ""
    if not ok_disk:
        _notify(
            deps,
            "result_sync_waiting",
            {"reason": "low_disk", "msg": disk_msg[:200]},
        )
        return

    limit = (
        deps.result_sync_max_per_cycle
        if max_candidates is None
        else max(1, int(max_candidates))
    )
    dependency_limit = limit
    if max_candidates is None:
        dependency_limit = max(
            limit,
            int(deps.result_sync_dependency_max_per_cycle or 1),
        )
    try:
        candidates = _snapshot_candidates(limit, dependency_limit, deps)
    except Exception as exc:
        _notify(deps, "result_sync_snapshot_error", {"error": str(exc)[:200]})
        return

    if not candidates:
        return

    results = []
    for candidate in candidates:
        ok, msg = deps.sync_one_result(candidate)
        results.append((candidate["id"], ok, msg))
        _notify(
            deps,
            ("result_sync_done" if ok else "result_sync_waiting"
             if _sync_waiting(msg) else "result_sync_failed"),
            {
                "task_id": candidate["id"],
                "result_dir": candidate["result_dir"],
                "local_result_dir": candidate["local_result_dir"],
                "msg": msg[:200],
            },
        )

    try:
        _commit_results(results, deps)
    except Exception as exc:
        _notify(deps, "result_sync_commit_error", {"error": str(exc)[:200]})

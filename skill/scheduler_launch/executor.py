"""Deferred launch-intent execution helpers."""

from __future__ import annotations

import copy
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable


def execute_launch_intents(
    events: list,
    *,
    max_workers: int,
    launch_fn: Callable,
    commit_fn: Callable,
    batch_commit_fn: Callable | None = None,
    slot_lock_factory: Callable,
    notify_fn: Callable,
    progress_fn: Callable[[dict], None] | None = None,
    commit_batch_size: int = 48,
    commit_max_delay_s: float = 2.0,
    max_workers_per_node: int | None = None,
) -> list:
    """Execute launch_intent events, commit their results, and preserve event order.

    The scheduler writes durable launch leases while holding the state lock.
    This helper runs the slow launch calls outside that lock and replaces each
    launch_intent with the commit events produced by commit_fn.
    """
    if not any(ev.get("type") == "launch_intent" for ev in events):
        return events
    launch_intents = [
        (idx, ev) for idx, ev in enumerate(events)
        if ev.get("type") == "launch_intent"
    ]

    def _intent_node(ev: dict) -> str:
        return str((ev.get("task") or {}).get("node")
                   or (ev.get("node_state") or {}).get("name") or "")

    def _launch_one(idx: int, ev: dict):
        task = copy.deepcopy(ev.get("task") or {})
        node_state = copy.deepcopy(ev.get("node_state"))
        node = _intent_node(ev)
        try:
            with slot_lock_factory(str(node)):
                ok, msg = launch_fn(task, node_state=node_state)
        except Exception as e:
            ok, msg = False, f"launch exception: {e}"
        return {
            "idx": idx,
            "intent": ev,
            "task": task,
            "ok": ok,
            "msg": msg,
            "node": node,
            "completed_at": time.monotonic(),
        }

    def _commit_one(record: dict):
        idx = record["idx"]
        ev = record["intent"]
        task = record["task"]
        ok = record["ok"]
        msg = record["msg"]
        node = record["node"]
        try:
            committed = commit_fn(ev, task, ok, msg)
        except Exception as e:
            notify_fn(
                "deferred_launch_commit_error",
                {
                    "task_id": (task or {}).get("id"),
                    "node": node,
                    "error": str(e)[:300],
                },
                feishu_enabled=False,
            )
            committed = [{
                "type": "launch_commit_error",
                "task_id": (task or {}).get("id"),
                "task": task,
                "error": str(e)[:300],
            }]
        return idx, committed

    results_by_idx: dict[int, list] = {}
    completed_count = 0

    def _commit_records(records: list[dict]) -> None:
        nonlocal completed_count
        if not records:
            return
        records.sort(key=lambda r: r["idx"])
        if batch_commit_fn is not None:
            try:
                committed = batch_commit_fn(records)
            except Exception as e:
                notify_fn(
                    "deferred_launch_commit_error",
                    {
                        "count": len(records),
                        "error": str(e)[:300],
                    },
                    feishu_enabled=False,
                )
                committed = {
                    record["idx"]: [{
                        "type": "launch_commit_error",
                        "task_id": ((record.get("task") or {}).get("id")),
                        "task": record.get("task"),
                        "error": str(e)[:300],
                    }]
                    for record in records
                }
            results_by_idx.update(committed)
        else:
            for record in records:
                out_idx, committed = _commit_one(record)
                results_by_idx[out_idx] = committed
        completed_count += len(records)
        if progress_fn is not None:
            try:
                progress_fn({
                    "completed": completed_count,
                    "total": len(launch_intents),
                })
            except Exception:
                pass

    workers = max(1, min(int(max_workers or 1), len(launch_intents)))
    if workers <= 1:
        for idx, ev in launch_intents:
            _commit_records([_launch_one(idx, ev)])
    else:
        batch_size = max(1, int(commit_batch_size or 1))
        max_delay = max(0.05, float(commit_max_delay_s or 0.0))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            node_limit = workers if max_workers_per_node is None else max(
                1, min(workers, int(max_workers_per_node or 1))
            )
            waiting = list(launch_intents)
            pending = {}
            active_by_node: dict[str, int] = {}

            def _submit_ready() -> None:
                while waiting and len(pending) < workers:
                    for offset, (idx, ev) in enumerate(waiting):
                        node = _intent_node(ev)
                        if active_by_node.get(node, 0) < node_limit:
                            break
                    else:
                        return
                    waiting.pop(offset)
                    pending[pool.submit(_launch_one, idx, ev)] = node
                    active_by_node[node] = active_by_node.get(node, 0) + 1

            _submit_ready()
            buffered: list[dict] = []
            buffered_since_at: float | None = None
            while pending:
                wait_timeout = max_delay
                if buffered_since_at is not None:
                    wait_timeout = max(
                        0.01,
                        max_delay - (time.monotonic() - buffered_since_at),
                    )
                done, _ = wait(
                    pending,
                    timeout=wait_timeout,
                    return_when=FIRST_COMPLETED,
                )
                ready = [future.result() for future in done]
                for future in done:
                    node = pending.pop(future)
                    active_by_node[node] -= 1
                _submit_ready()
                if ready:
                    earliest = min(record["completed_at"] for record in ready)
                    buffered_since_at = (
                        earliest if buffered_since_at is None
                        else min(buffered_since_at, earliest)
                    )
                    buffered.extend(ready)
                # A commit rewrites the entire queue. Flush everything already
                # ready together instead of splitting an accumulated backlog.
                if buffered and (
                    len(buffered) >= batch_size
                    or not pending
                    or (
                        buffered_since_at is not None
                        and time.monotonic() - buffered_since_at >= max_delay
                    )
                ):
                    _commit_records(buffered)
                    buffered = []
                    buffered_since_at = None
            _commit_records(buffered)

    final_events: list = []
    for idx, ev in enumerate(events):
        if ev.get("type") == "launch_intent":
            final_events.extend(results_by_idx.get(idx) or [])
        else:
            final_events.append(ev)
    return final_events

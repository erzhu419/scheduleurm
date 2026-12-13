"""Temporary queues only. No result transport or real scheduler writes."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _task(task_id, **attrs):
    return {
        "id": task_id, "status": "done", "finished_at": 1,
        "node": "remote", "result_dir": f"/remote/{task_id}",
        "local_result_dir": f"/local/{task_id}", "result_sync_attempts": 0,
        "result_synced_at": None, "metadata": {"key": [1, "完整"]},
        **attrs,
    }


@pytest.fixture
def runtime(sch, monkeypatch):
    calls, notices = [], []
    monkeypatch.setattr(sch, "NODES", {
        "local": {"host": None}, "remote": {"host": "remote"},
        "retired": {"host": "old", "retired": True},
    })
    monkeypatch.setattr(sch, "RESULT_SYNC_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(sch, "RESULT_SYNC_MAX_PER_CYCLE", 1)
    monkeypatch.setattr(sch, "RESULT_SYNC_DEPENDENCY_MAX_PER_CYCLE", 3)
    monkeypatch.setattr(sch, "_sync_one_result", lambda c: (calls.append(c) is None, "mock"))
    monkeypatch.setattr(sch, "notify", lambda event, data, **kw: notices.append((event, data)))
    return sch, calls, notices


def _compact(sch, state):
    stats = sch._terminal_archive_stats(state, age_days=1)
    count = sch.archive_terminal_tasks(state, age_days=1)
    assert count == stats["count"]
    sch.save_state(state)
    return stats


def test_partition_keeps_claims_and_active_dependency_producers_hot(runtime):
    sch, calls, _ = runtime
    items = [
        _task("local", node="local"), _task("exhausted", result_sync_attempts=2),
        _task("cold"), _task("active", result_syncing_at=sch.time.time()),
        _task("dep"), _task("retired", node="retired"), _task("unconfigured", node="unknown"),
        _task("consumer", status="queued", wait_for_files=["/local/dep/sub/file"]),
    ]
    state = {"tasks": list(items)}
    stats = _compact(sch, state)
    assert stats["count"] == 3
    assert stats["result_sync_backlog_count"] == 1
    assert state["tasks"] == items[3:]
    assert [json.loads(line) for line in sch.ARCHIVE_FILE.read_text().splitlines()] == items[:2]
    assert sch.load_archive_tasks() == items[:3]
    assert sch._find_task_record("cold", include_archive=False) == (None, "")
    assert sch._find_task_record("cold") == (items[2], "archive")
    assert sch._find_task_record("exhausted") == (items[1], "archive")
    sch._sync_completed_results_outside_lock()
    assert [c["id"] for c in calls] == ["dep"]


def test_second_batch_paths_block_submits_and_preempt_hot_tasks(runtime):
    from scheduler_submit.task_validation import _validate_result_conflict

    sch, calls, _ = runtime
    state = {"tasks": [_task("first")]}
    _compact(sch, state)
    second = _task("second", result_dir=None, result_dirs=["/r/a", "/r/b"],
                   local_result_dirs=["/l/a", "/l/b"], local_result_dir=None)
    state["tasks"].append(second)
    _compact(sch, state)
    assert sch._find_task_record("second") == (second, "archive")
    args = SimpleNamespace(local_result_dir="/l/../l/b/", allow_shared_result_dir=False)
    with pytest.raises(sch._SubmitTaskRefusal, match="second"):
        _validate_result_conflict(state, args, sch._submit_task_deps())
    with pytest.raises(SystemExit, match="second"):
        sch._validate_bulk_submit_result_conflicts(
            state, [{"result_dir": "/l/a"}], allow_shared_result_dir=False)
    args.allow_shared_result_dir = True
    _validate_result_conflict(state, args, sch._submit_task_deps())
    state["tasks"].extend([
        _task("hot", finished_at=sch.time.time()),
        _task("consumer", status="launching", wait_for_files=["/l/b/file", "/l/a/sub/file"]),
    ])
    sch.save_state(state)
    sch._sync_completed_results_outside_lock()
    assert [c["id"] for c in calls] == ["second"]
    assert calls[0]["local_result_dirs"] == ["/l/a", "/l/b"]
    task, source = sch._find_task_record("second")
    assert source == "archive" and task["result_synced_at"]
    assert task["metadata"] == second["metadata"]
    assert "result_syncing_at" not in task
    assert sch._pending_result_conflict(state, ["/l/a"]) is None
    assert sch._pending_result_conflict(state, ["/local/first"]) == "first"
    assert len(sch.load_archive_tasks()) == 2


def test_retry_budget_and_transport_wait_survive_cold_commits(runtime, monkeypatch):
    sch, _, _ = runtime
    state = {"tasks": [_task("retry")]}
    _compact(sch, state)
    failures = iter(["TRANSPORT_WAIT: gpu2", "rsync failure", "last failure"])
    monkeypatch.setattr(sch, "_sync_one_result", lambda c: (False, next(failures)))
    for attempts in [0, 1, 2]:
        sch._sync_completed_results_outside_lock()
        task, source = sch._find_task_record("retry")
        assert source == "archive"
        assert task["result_sync_attempts"] == attempts
        assert not task["result_synced_at"]
        assert "result_syncing_pid" not in task
        assert sch.ARCHIVE_FILE.exists() == (attempts == 2)
    assert task["result_sync_error"] == "last failure"
    assert sch._pending_result_conflict(state, ["/local/retry"]) is None
    sch._sync_completed_results_outside_lock()  # Nothing left to claim.


def test_interrupted_save_prefers_hot_record_and_repeated_move_is_idempotent(runtime):
    sch, calls, _ = runtime
    state = {"tasks": [_task("first")]}
    _compact(sch, state)
    state["tasks"].append(_task("next"))
    sch.save_state(state)
    assert sch.archive_terminal_tasks(state) == 1  # Simulate exit before save_state.
    restored = sch.load_state()
    assert sch._find_task_record("next")[1] == "queue"
    assert sch.archive_terminal_tasks(restored) == 1
    sch.save_state(restored)
    assert len(sch.load_archive_tasks()) == 2
    sch._sync_completed_results_outside_lock(max_candidates=5)
    assert sorted(c["id"] for c in calls) == ["first", "next"]


def test_missing_backlog_fails_closed(runtime):
    sch, calls, notices = runtime
    state = {"tasks": [_task("cold")]}
    _compact(sch, state)
    store = sch.ARCHIVE_FILE.parent / state["result_sync_backlog"]
    store.rename(store.with_suffix(".moved"))
    state["tasks"].append(_task("new"))
    with pytest.warns(RuntimeWarning, match="Missing result-sync backlog"):
        assert sch.archive_terminal_tasks(state) == 0
    assert state["tasks"][0]["id"] == "new"
    with pytest.raises(FileNotFoundError):
        sch._find_task_record("cold")
    with pytest.raises(FileNotFoundError):
        sch.load_archive_tasks()
    with pytest.raises(FileNotFoundError):
        sch._pending_result_conflict(state, ["/local/cold"])
    sch._sync_completed_results_outside_lock()
    assert any(event == "result_sync_snapshot_error" for event, _ in notices)
    assert not calls and not store.exists()


def test_torn_history_write_retains_pending_claim_and_reclaims_dead_owner(runtime, monkeypatch):
    sch, calls, notices = runtime
    state = {"tasks": [_task("cold")]}
    _compact(sch, state)
    sch.ARCHIVE_FILE.mkdir()  # The durable history append must fail.
    sch._sync_completed_results_outside_lock()
    assert any(event == "result_sync_commit_error" for event, _ in notices)
    assert sch._find_task_record("cold")[0]["result_syncing_at"]
    sch.ARCHIVE_FILE.rmdir()
    sch._sync_completed_results_outside_lock()
    assert len(calls) == 1
    monkeypatch.setattr(sch, "_pid_alive_local", lambda pid: False)
    sch._sync_completed_results_outside_lock()
    assert len(calls) == 2
    assert sch._find_task_record("cold")[0]["result_synced_at"]
    assert any(event == "result_sync_claim_reclaimed" for event, _ in notices)


def test_history_retry_isolated_from_partial_tail_and_results_by_id(runtime, monkeypatch, capsys):
    sch, _, _ = runtime
    state = {"tasks": [_task("cold"), _task("local", node="local")]}
    sch.ARCHIVE_FILE.write_bytes(b'{"id": "torn", ')
    _compact(sch, state)
    assert sch._find_task_record("local")[0]["node"] == "local"
    assert len(sch.load_archive_tasks()) == 2

    def no_scan():
        pytest.fail("A targeted results query must not load the full history")

    monkeypatch.setattr(sch, "load_archive_tasks", no_scan)
    monkeypatch.setattr(sch, "_task_result_artifacts_for_display", lambda *a, **kw: [])
    sch.cmd_results(SimpleNamespace(
        task_ids=["cold", "local"], no_archive=False, scan_logs=False, no_log_scan=True,
        status=[], project=None, signature=None, limit=None, include_empty=True, json=True,
    ))
    result = json.loads(capsys.readouterr().out)
    assert {task["id"] for task in result["results"]} == {"cold", "local"}

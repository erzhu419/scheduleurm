from __future__ import annotations

from skill.scheduler_failure.crash_requeue import CrashRequeueDeps, requeue_after_crash


def _task(task_id="tParent", **overrides):
    task = {
        "id": task_id,
        "status": "failed",
        "signature": "proj/exp/s1",
        "cmd": "python train.py --seed 1",
        "submitted_at": 10.0,
        "priority": "normal",
        "retry_count": 0,
        "_diagnosis": {"is_crash": True, "reason": "RuntimeError", "tail": "Traceback", "lifetime_s": 100},
    }
    task.update(overrides)
    return task


def _deps(
    *,
    safety=("dead", "no recorded launch artifacts"),
    category="UNKNOWN",
    cancelled_descendant=False,
    max_auto_retry=3,
    escalations=None,
    cleared=None,
):
    escalations = escalations if escalations is not None else []
    cleared = cleared if cleared is not None else []

    def allocate(state):
        next_id = int(state.get("next_id", 1))
        state["next_id"] = next_id + 1
        return f"t{next_id:04d}"

    def identity(task):
        sig = task.get("signature")
        if not sig:
            return None
        return (sig, task.get("cmd") or "", task.get("cwd") or "")

    def classify(diag):
        return category

    def write_escalation(task, cat, diag):
        escalations.append((task["id"], cat, diag))

    def clear_eta(task, *, clear_runtime_projection=False):
        cleared.append((task["id"], clear_runtime_projection))
        for key in (
            "eta_seconds",
            "eta_source",
            "eta_confidence",
            "last_progress_line",
            "runtime_total_s_est",
            "runtime_eta_s_est",
            "runtime_est_source",
            "runtime_current_unit",
            "runtime_total_units",
            "runtime_unit_s_est",
        ):
            task.pop(key, None)
        return True

    return CrashRequeueDeps(
        max_auto_retry=max_auto_retry,
        allocate_task_id=allocate,
        recorded_launch_safety_state=lambda task: safety,
        task_run_identity=identity,
        has_user_cancelled_retry_descendant=lambda parent, state, key: cancelled_descendant,
        classify_failure=classify,
        write_escalation=write_escalation,
        clear_live_eta_fields=clear_eta,
        local_user=lambda: "tester",
        local_host_short=lambda: "host",
        scheduler_id=lambda: "sched-1",
        now=lambda: 1234.0,
    )


def test_retry_clone_clears_runtime_artifacts_and_becomes_scheduler_owned():
    parent = _task(
        node="n1",
        gpu_idx=0,
        remote_pids=[111],
        log_path="/tmp/old.log",
        started_at=1.0,
        finished_at=2.0,
        slurm_job_id=42,
        slurm_state="FAILED",
        actual_started_at=1.5,
        container_name="old-container",
        container_main_pid=222,
        adopted=True,
        auto_adopted=True,
        process_group=333,
        exit_status_path="/tmp/old.status",
        exit_status_token="old-token",
        remote_pid_start_ticks={"111": 999},
        exit_code=1,
        backend_finished_at=1.9,
        requeued_as="old-child",
        migrated_from="n0",
        resume_locations=["stale"],
        eta_seconds=999,
        runtime_total_s_est=999,
    )
    state = {"tasks": [parent], "next_id": 7}
    cleared = []

    new_id = requeue_after_crash(parent, state, deps=_deps(cleared=cleared))

    assert new_id == "t0007"
    clone = state["tasks"][-1]
    assert clone["id"] == "t0007"
    assert clone["status"] == "queued"
    assert clone["parent_id"] == "tParent"
    assert clone["retry_count"] == 1
    assert clone["submitted_at"] == parent["submitted_at"]
    assert clone["node"] is None
    assert clone["gpu_idx"] is None
    assert clone["remote_pids"] == []
    assert clone["log_path"] is None
    assert clone["started_at"] is None
    assert clone["finished_at"] is None
    assert clone["slurm_job_id"] is None
    assert clone["slurm_state"] is None
    assert clone["actual_started_at"] is None
    assert clone["container_name"] is None
    assert clone["container_main_pid"] is None
    assert clone["adopted"] is False
    assert clone["auto_adopted"] is False
    assert clone["origin"] == "scheduleurm"
    assert clone["submitted_by"] == "tester"
    assert clone["submitted_host"] == "host"
    assert clone["scheduler_id"] == "sched-1"
    assert clone["process_group"] is None
    assert "exit_status_path" not in clone
    assert "exit_status_token" not in clone
    assert "remote_pid_start_ticks" not in clone
    assert "exit_code" not in clone
    assert "backend_finished_at" not in clone
    assert clone["_diagnosis"] is None
    assert "requeued_as" not in clone
    assert "migrated_from" not in clone
    assert "resume_locations" not in clone
    assert "eta_seconds" not in clone
    assert "runtime_total_s_est" not in clone
    assert cleared == [("t0007", True)]


def test_retry_clone_restores_explicit_declared_cpu_contract():
    parent = _task(
        cpu_cores=13,
        cpu_declared_cores=12,
        cpu_cores_explicit=True,
    )
    state = {"tasks": [parent], "next_id": 7}

    new_id = requeue_after_crash(parent, state, deps=_deps())

    assert new_id == "t0007"
    clone = state["tasks"][-1]
    assert clone["cpu_cores"] == 12
    assert clone["cpu_declared_cores"] == 12
    assert clone["cpu_cores_explicit"] is True


def test_no_auto_requeue_keeps_failed_build_and_fees_without_retry_clones():
    parent = _task(
        signature="KG_op/current_mainline_lean_20261020/proof-check",
        cmd="python run_current_mainline_lean_cluster.py --phase proof-check",
        no_auto_requeue=True,
        resolved_environment_retry=True,
        retry_count=1,
        finished_at=40.0,
        exit_code=1,
        cpu_seconds=12.5,
        recovery_cpu_seconds=3.0,
    )
    original = dict(parent)
    state = {"tasks": [parent], "next_id": 7}
    escalations = []
    deps = _deps(escalations=escalations)

    for _ in range(3):
        assert requeue_after_crash(parent, state, deps=deps) is None

    assert state["tasks"] == [parent]
    assert state["next_id"] == 7
    assert "disabled for this task" in parent["last_block_reason"]
    assert {key: value for key, value in parent.items() if key != "last_block_reason"} == original
    assert escalations == []


def test_completed_retry_syncs_new_completion_after_parent_partial_sync(tmp_path):
    from skill.scheduler_result_sync import sync_completed_results_outside_lock
    from skill.tests.test_scheduler_result_sync import _deps as sync_deps

    result = tmp_path / "results"
    completion = result / "completion.json"
    parent = _task(
        node="remote",
        result_dir="/remote/results",
        local_result_dir=str(result),
        result_synced_at=20.0,
        result_sync_error="old transfer failure",
        result_sync_attempts=3,
        result_syncing_at=500.0,
        result_syncing_pid=99,
    )
    consumer = _task(
        "eval", status="queued", signature="proj/eval/s1", cmd="python eval.py",
        wait_for_files=[str(completion)],
    )
    state = {"tasks": [parent, consumer], "next_id": 7}
    requeue_after_crash(parent, state, deps=_deps())
    clone = state["tasks"][-1]
    clone.update(status="done", node="remote", started_at=100.0, finished_at=200.0)

    def sync(candidate):
        assert candidate["id"] == clone["id"]
        assert candidate["result_dir"] == parent["result_dir"]
        assert candidate["local_result_dir"] == str(result)
        result.mkdir()
        completion.write_text('{"training_days": 500}\n')
        return True, "ok"

    sync_completed_results_outside_lock(deps=sync_deps(state=state, sync_results=[sync], now=300.0))

    assert completion.is_file()
    assert clone["result_synced_at"] == 300.0
    assert clone["result_sync_attempts"] == 0
    assert clone["result_sync_error"] is None
    assert "result_syncing_pid" not in clone
    assert parent["result_synced_at"] == 20.0


def test_active_duplicate_identity_returns_existing_task_without_appending():
    parent = _task("failed")
    duplicate = _task("queued", status="queued")
    state = {"tasks": [parent, duplicate], "next_id": 10}

    new_id = requeue_after_crash(parent, state, deps=_deps())

    assert new_id == "queued"
    assert len(state["tasks"]) == 2


def test_alive_launch_artifact_blocks_duplicate_retry():
    parent = _task(remote_pids=[123], node="n1")
    state = {"tasks": [parent], "next_id": 10}

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(safety=("alive", "backend probe reports recorded pid/job alive")),
    )

    assert new_id is None
    assert len(state["tasks"]) == 1
    assert "recorded launch artifact is alive" in parent["last_block_reason"]
    assert parent["status"] == "failed"


def test_unknown_launch_artifact_defers_terminal_transition_instead_of_failing():
    parent = _task(
        remote_pids=[123],
        node="n1",
        finished_at=120.0,
        probe_unknown_since=90.0,
    )
    state = {"tasks": [parent], "next_id": 10}

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(safety=("unknown", "backend probe returned unknown")),
    )

    assert new_id is None
    assert len(state["tasks"]) == 1
    assert parent["status"] == "running"
    assert "finished_at" not in parent
    assert parent["node_probe_state"] == "unknown"
    assert parent["probe_unknown_since"] == 90.0
    assert parent["probe_unknown_count"] == 1
    assert "auto-requeue deferred" in parent["last_block_reason"]
    assert "backend probe returned unknown" in parent["last_probe_unknown_reason"]


def test_hard_fail_escalates_without_retry():
    parent = _task()
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(category="DISK_FULL", escalations=escalations),
    )

    assert new_id is None
    assert parent["failure_category"] == "DISK_FULL"
    assert escalations == [("tParent", "DISK_FULL", parent["_diagnosis"])]
    assert len(state["tasks"]) == 1


def test_deterministic_app_bug_escalates_without_retry():
    parent = _task()
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(
            category="DETERMINISTIC_APP_BUG", escalations=escalations),
    )

    assert new_id is None
    assert parent["failure_category"] == "DETERMINISTIC_APP_BUG"
    assert escalations == [
        ("tParent", "DETERMINISTIC_APP_BUG", parent["_diagnosis"]),
    ]
    assert len(state["tasks"]) == 1


def test_protocol_source_mismatch_escalates_without_retry():
    parent = _task(_diagnosis={
        "is_crash": True,
        "reason": "RuntimeError",
        "tail": (
            "RuntimeError: source snapshot changed during/re-entering the "
            "paired protocol; refusing to mix sources"
        ),
        "lifetime_s": 14_000,
    })
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(category="APP_BUG", escalations=escalations),
    )

    assert new_id is None
    assert parent["failure_category"] == "PROTOCOL_INTEGRITY"
    assert escalations == [
        ("tParent", "PROTOCOL_INTEGRITY", parent["_diagnosis"]),
    ]
    assert len(state["tasks"]) == 1


def test_protocol_rollout_mismatch_escalates_without_retry():
    parent = _task(_diagnosis={
        "is_crash": True,
        "reason": "RuntimeError",
        "tail": (
            "RuntimeError: the two common-restart physical rollouts differ "
            "at iter 700"
        ),
        "lifetime_s": 8_000,
    })
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(category="APP_BUG", escalations=escalations),
    )

    assert new_id is None
    assert parent["failure_category"] == "PROTOCOL_INTEGRITY"
    assert escalations == [
        ("tParent", "PROTOCOL_INTEGRITY", parent["_diagnosis"]),
    ]
    assert len(state["tasks"]) == 1


def test_missing_frozen_protocol_escalates_without_retry():
    parent = _task(_diagnosis={
        "is_crash": True,
        "reason": "err_pattern: Traceback, RuntimeError",
        "tail": "ValueError: few-shot policy lacks its frozen protocol",
        "lifetime_s": 140,
    })
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(category="UNKNOWN", escalations=escalations),
    )

    assert new_id is None
    assert parent["failure_category"] == "PROTOCOL_INTEGRITY"
    assert escalations == [
        ("tParent", "PROTOCOL_INTEGRITY", parent["_diagnosis"]),
    ]
    assert len(state["tasks"]) == 1


def test_resolved_environment_failure_gets_one_recovery_retry():
    parent = _task(
        retry_count=3,
        resolved_environment_retry={
            "ts": 123.0,
            "node": "node001",
            "resolution": "staging_success",
        },
    )
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(category="ENV_MISSING", escalations=escalations),
    )

    assert new_id == "t0010"
    assert escalations == []
    clone = state["tasks"][-1]
    assert clone["status"] == "queued"
    assert "resolved_environment_retry" not in clone
    assert clone["recovered_from_environment_resolution"]["node"] == "node001"
    assert "environment-recovery requeue" in clone["last_block_reason"]


def test_retry_cap_escalates_app_bug_cap():
    parent = _task(retry_count=3)
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(parent, state, deps=_deps(escalations=escalations))

    assert new_id is None
    assert escalations == [("tParent", "APP_BUG_CAP", parent["_diagnosis"])]
    assert len(state["tasks"]) == 1


def test_freqduet_keyerr25_gets_one_bugfix_retry_past_cap():
    parent = _task(
        retry_count=3,
        signature="FreqDuet/paper_route_day_policy_v1b_ep100_wu10_20seed/s42",
        cmd="python run_freqduet_ablation.py --seed 42",
        _diagnosis={
            "is_crash": True,
            "reason": "KeyError: 25",
            "tail": "KeyError: 25\nx = action[bus.bus_id]",
        },
    )
    state = {"tasks": [parent], "next_id": 10}

    new_id = requeue_after_crash(parent, state, deps=_deps())

    assert new_id == "t0010"
    clone = state["tasks"][-1]
    assert clone["retry_count"] == 4
    assert clone["bugfix_requeue_reason"] == "FreqDuet KeyError:25 max_agent_num/action slot fix"
    assert clone["bugfix_requeue_at"] == 1234.0
    assert "bugfix-requeue" in clone["last_block_reason"]


def test_placeholder_auto_adopted_cmd_is_not_requeued():
    parent = _task(cmd="(auto-adopted pid 123)")
    state = {"tasks": [parent], "next_id": 10}

    assert requeue_after_crash(parent, state, deps=_deps()) is None
    assert len(state["tasks"]) == 1


def test_cancelled_retry_descendant_suppresses_new_retry():
    parent = _task()
    state = {"tasks": [parent], "next_id": 10}

    assert requeue_after_crash(parent, state, deps=_deps(cancelled_descendant=True)) is None
    assert len(state["tasks"]) == 1
    assert "cancelled by the user" in parent["last_block_reason"]


def test_long_running_app_nonzero_exit_unknown_escalates_without_retry():
    parent = _task(
        exit_code=1,
        started_at=100.0,
        finished_at=35631.0,
        _diagnosis={
            "is_crash": True,
            "reason": "Slurm lease task exit-status sentinel recorded rc=1; execution progress observed",
            "tail": '{"sheets": 1}',
            "lifetime_s": 35531,
        },
    )
    state = {"tasks": [parent], "next_id": 10}
    escalations = []

    new_id = requeue_after_crash(
        parent,
        state,
        deps=_deps(category="UNKNOWN", escalations=escalations),
    )

    assert new_id is None
    assert parent["failure_category"] == "APP_NONZERO_EXIT"
    assert escalations == [("tParent", "APP_NONZERO_EXIT", parent["_diagnosis"])]
    assert len(state["tasks"]) == 1


def test_long_running_signal_kill_or_missing_exit_code_still_requeues():
    for exit_code in (137, 143, None):
        parent = _task(
            exit_code=exit_code,
            started_at=100.0,
            finished_at=35631.0,
            _diagnosis={
                "is_crash": True,
                "reason": "terminated mid-execution",
                "tail": "running",
                "lifetime_s": 35531,
            },
        )
        state = {"tasks": [parent], "next_id": 10}
        new_id = requeue_after_crash(parent, state, deps=_deps(category="UNKNOWN"))
        assert new_id == "t0010", f"expected retry for exit_code={exit_code}"
        assert len(state["tasks"]) == 2

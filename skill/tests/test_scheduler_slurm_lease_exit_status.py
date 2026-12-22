"""Lease exits must reach both the watcher and direct running checks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skill.scheduler_backend.hybrid import HybridBackend, HybridBackendDeps
from skill.scheduler_failure.terminal_snapshot import (
    TerminalDiagnosticsSnapshotDeps,
    terminal_diagnostic_matches,
    terminal_diagnostics_snapshot_outside_lock,
)
from skill.scheduler_running.lifecycle import handle_dead_probe_result, handle_unknown_probe_result
from skill.scheduler_running.snapshots import pending_terminal_retries
from skill.scheduler_slurm_lease import backend


@pytest.fixture
def task():
    return {
        "id": "t1", "node": "node002", "status": "running", "started_at": 101.0,
        "lease_id": "lease1", "lease_slurm_job_id": "19801", "lease_task_key": "client:t1",
        "remote_pids": [123], "log_path": "/test/t1.log", "remote_clock_offset_s": -1.25,
        "exit_status_path": "/test/t1.status", "exit_status_token": "attempt-1",
    }


@pytest.fixture
def probe(monkeypatch):
    def run(task, status, state="dead"):
        def invoke(node, root, bin_dir, args, *, payload, **kwargs):
            assert args == ["task-probe"]
            spec, = payload["tasks"]
            assert spec["exit_status_path"] == task["exit_status_path"]
            assert spec["exit_status_token"] == (task.get("exit_status_token") or "")
            row = {"state": state, "exit_status": status}
            return True, {"ok": True, "results": {"t1": row}}, ""

        monkeypatch.setattr(backend, "_invoke_broker", invoke)
        deps = SimpleNamespace(node_configs={}, running_probe_timeout_s=30, run_on=None)
        # Existing leases still route through this backend after node config changes.
        hybrid = HybridBackend(HybridBackendDeps(
            node_is_windows=lambda _: False,
            local_backend_factory=object,
            legacy_backend_factory=object,
            windows_backend_factory=object,
            slurm_lease_backend_factory=lambda: backend.SlurmLeaseBackend(deps),
        ))
        return hybrid.batch_probe({"tasks": [task]})["t1"]

    return run


@pytest.mark.parametrize("rc", [0, 17])
@pytest.mark.parametrize("watcher", [False, True])
@pytest.mark.parametrize("step_id", [None, 0])
def test_lease_exit_reaches_lifecycle(task, probe, rc, watcher, step_id):
    task["lease_slurm_step_id"] = step_id
    status = {"exit_code": rc, "finished_at": 150.5, "token": "attempt-1"}
    result = probe(task, status)
    assert result["exit_status"] == status
    assert result["terminal_ok"] is (rc == 0)
    assert result["exit_code"] == rc
    assert result["backend_finished_at"] == 149.25
    assert result["backend_state"] == "SLURM_LEASE_EXIT_STATUS"
    state = {"tasks": [task]}
    deps = Mock()
    deps.local_launch_transport_alive.return_value = False
    deps.terminal_diagnostic_matches = terminal_diagnostic_matches
    deps.annotate_diag_after_unknown.side_effect = lambda diag, _: diag
    deps.untrusted_startup_oom_sample.return_value = False
    deps.requeue_after_crash.return_value = None
    deps.scan_completed_log_for_crash.return_value = (False, "")
    # A short successful job has no DONE marker. Conversely a nonzero exit
    # must override a success marker written before an error.
    deps.diagnose_terminal.return_value = {"is_crash": rc == 0, "reason": "heuristic"}
    diagnostics = None
    if watcher:
        diagnostics = terminal_diagnostics_snapshot_outside_lock(
            {"t1": result}, {"t1"}, snapshot=state,
            deps=TerminalDiagnosticsSnapshotDeps(
                state_lock=None, load_state=None, now=lambda: 300.0, notify=Mock(),
                scan_completed_log_for_crash=deps.scan_completed_log_for_crash,
                diagnose_terminal=deps.diagnose_terminal,
                discover_result_artifacts=lambda *a, **kw: [],
            ),
        )
    handle_dead_probe_result(task, state, result, None, diagnostics, deps=deps)
    assert task["status"] == ("done" if rc == 0 else "failed")
    assert task["finished_at"] == 149.25
    assert task["exit_code"] == rc
    if rc == 0:
        deps.requeue_after_crash.assert_not_called()
        deps.runtime_history_record.assert_called_once_with(task, duration_s=48)
    else:
        assert "rc=17" in task["last_block_reason"]


@pytest.mark.parametrize("token,rc,finished", [
    ("previous-attempt", 0, 150.5), ("", 0, 150.5), (None, 0, 150.5),
    ("attempt-1", False, 150.5), ("attempt-1", 0.5, 150.5),
    ("attempt-1", 0, None), ("attempt-1", 0, "nan"), ("attempt-1", 0, "inf"),
])
def test_invalid_sentinel_never_confirms_exit(task, probe, token, rc, finished):
    result = probe(task, {"token": token, "exit_code": rc, "finished_at": finished})
    assert result["state"] == "dead"
    assert "terminal_ok" not in result
    assert "exit_code" not in result
    assert "backend_finished_at" not in result


def test_missing_launch_token_or_status_preserves_fallback(task, probe):
    assert "terminal_ok" not in probe(task, None)
    task.pop("exit_status_token")
    assert "terminal_ok" not in probe(task, {"token": "", "exit_code": 0, "finished_at": 150.5})


def test_trusted_exit_resolves_stale_heartbeat_but_not_live_process(task, probe):
    status = {"token": "attempt-1", "exit_code": 0, "finished_at": 150.5}
    live = probe(task, status, "alive")
    assert live["state"] == "alive" and "terminal_ok" not in live
    assert probe(task, None, "unknown")["state"] == "unknown"
    result = probe(task, status, "unknown")
    assert result["state"] == "dead"
    state = {"tasks": [task]}
    deps = Mock()
    deps.local_launch_transport_alive.return_value = False
    deps.terminal_diagnostic_matches = terminal_diagnostic_matches
    handle_dead_probe_result(task, state, result, None, {}, deps=deps)
    retry = pending_terminal_retries(state)["t1"]
    assert retry["terminal_ok"] is True
    assert retry["backend_finished_at"] == 149.25


@pytest.mark.parametrize("step_id", [None, 0, "12"])
@pytest.mark.parametrize("deferred", [False, True])
def test_guarded_worker_without_exit_status_requeues_only_after_dead_probe(task, probe, deferred, step_id):
    from skill.scheduler_failure.crash_requeue import requeue_after_crash

    if step_id is None:
        task.update(gpu_phase_group="pair", gpu_phase_peer_mb=600)
    elif step_id == "12":
        task.pop("exit_status_token")
    task.update(lease_slurm_step_id=step_id, lease_reserved_slots=2, cmd="run-chunk",
                require_node="node007", node="node007", cpu_cores=6, cpu_declared_cores=6,
                gpu_step_cpu_cores=2,
                lease_slurm_job_id="20_0", lease_id="step", signature="paired/c04")
    result = probe(task, None)
    retry = Mock(max_auto_retry=2)
    retry.recorded_launch_safety_state.return_value = ("dead", "job gone")
    retry.task_run_identity.return_value = "paired/c04"
    retry.has_user_cancelled_retry_descendant.return_value = False
    retry.classify_failure.return_value = "UNKNOWN"
    retry.allocate_task_id.return_value = "t2"
    deps = Mock()
    deps.local_launch_transport_alive.return_value = False
    deps.terminal_diagnostic_matches = terminal_diagnostic_matches
    deps.annotate_diag_after_unknown.side_effect = lambda d, _: d
    deps.diagnose_terminal.return_value = dict(is_crash=False, reason="ambiguous; assumed normal")
    deps.requeue_after_crash.side_effect = lambda t, s: requeue_after_crash(t, s, deps=retry)
    deps.now.return_value = 3500.0
    state = {"tasks": [task]}
    if deferred:
        handle_dead_probe_result(task, state, result, None, {}, deps=deps)
        assert task["status"] == "running" and task["terminal_transition_deferred"]
        result = pending_terminal_retries(state)["t1"]
    diag = terminal_diagnostics_snapshot_outside_lock(
        {"t1": result}, {"t1"}, snapshot=state,
        deps=TerminalDiagnosticsSnapshotDeps(
            state_lock=None, load_state=None, notify=Mock(), now=lambda: 3500,
            scan_completed_log_for_crash=lambda _: (False, ""),
            diagnose_terminal=deps.diagnose_terminal, discover_result_artifacts=lambda *a, **kw: []))
    handle_dead_probe_result(task, state, result, None, diag, deps=deps)
    assert task["status"] == "failed" and task["requeued_as"] == "t2"
    assert "without a verified worker exit" in task["last_block_reason"]
    child = state["tasks"][1]
    assert child["status"] == "queued" and child["require_node"] == "node007"
    assert child["cmd"] == task["cmd"] and not child.get("lease_id") and not child["remote_pids"]
    assert child.get("gpu_phase_group") == task.get("gpu_phase_group")
    assert child["gpu_step_cpu_cores"] == 2 and child["cpu_cores"] == 6
    assert task["lease_slurm_step_id"] == step_id and task["lease_reserved_slots"] == 2
    assert not ({"lease_reserved_slots", "lease_slurm_step_id", "lease_slurm_job_id",
                 "lease_task_key", "exit_status_token", "exit_status_path"} & child.keys())
    retry.recorded_launch_safety_state.assert_called_once()


@pytest.mark.parametrize("lease", [{"lease_slurm_step_id": 0}, {"gpu_phase_group": "pair"}])
def test_inconclusive_worker_probe_does_not_finish_or_duplicate_work(task, probe, lease):
    task.update(lease, reroute_on_node_down=True, probe_unknown_since=150.0,
                node_down_requeue_s=1, terminal_transition_deferred=True,
                terminal_transition_deferred_at=149.0)
    result = probe(task, None, "unknown")
    assert result["state"] == "unknown"
    deps = Mock()
    deps.now.return_value = 1000.0
    deps.cached_task_success_marker.return_value = "partial stage complete"
    state = {"tasks": [task]}
    handle_unknown_probe_result(task, state, result, deps=deps)
    deps.mark_probe_unknown.assert_called_once_with(task, result)
    assert task["status"] == "running" and "finished_at" not in task
    assert pending_terminal_retries(state) == {}
    deps.cached_task_success_marker.assert_not_called()
    deps.release_task_claims_and_intents.assert_not_called()
    deps.requeue_after_crash.assert_not_called()

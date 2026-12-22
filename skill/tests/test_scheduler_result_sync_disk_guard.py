from __future__ import annotations

from collections import namedtuple
from pathlib import Path

from skill.scheduler_config import build_scheduler_config_exports
from skill.scheduler_result_sync import ResultSyncDeps, sync_completed_results_outside_lock
from skill.scheduler_result_sync.disk_guard import (
    LOW_DISK_WAIT_MARKER,
    check_local_disk_space,
    low_disk_waiting,
)
from skill.scheduler_result_sync.executor import ResultSyncExecutorDeps, sync_one_result


_Usage = namedtuple("_Usage", ["total", "used", "free"])


def _gb(val: float) -> int:
    return int(val * (1024 ** 3))


def test_check_local_disk_space_blocks_when_wsl_host_mount_low(tmp_path):
    host_mount = tmp_path / "host_e"
    host_mount.mkdir()
    local_dir = tmp_path / "local_dst"
    local_dir.mkdir()

    def fake_usage(path):
        if Path(path) == host_mount:
            return _Usage(_gb(934), _gb(929), _gb(5.2))
        return _Usage(_gb(1007), _gb(822), _gb(135.0))

    ok_low, msg_low = check_local_disk_space(
        host_mount,
        min_free_gb=20.0,
        disk_usage=fake_usage,
        wsl_host_mounts=(),
    )
    assert ok_low is False
    assert low_disk_waiting(msg_low)
    assert LOW_DISK_WAIT_MARKER in msg_low

    ok_high, msg_high = check_local_disk_space(
        local_dir,
        min_free_gb=20.0,
        disk_usage=fake_usage,
        wsl_host_mounts=(),
    )
    assert (ok_high, msg_high) == (True, "")

    ok_disabled, _ = check_local_disk_space(
        host_mount,
        min_free_gb=0.0,
        disk_usage=fake_usage,
        wsl_host_mounts=(),
    )
    assert ok_disabled is True


def test_sync_pauses_before_claim_when_disk_is_low():
    calls = []
    state = {
        "tasks": [
            {
                "id": "t1",
                "status": "done",
                "node": "remote",
                "result_dir": "/remote/t1",
                "local_result_dir": "/local/t1",
                "result_synced_at": None,
                "result_sync_attempts": 0,
            }
        ]
    }
    deps = ResultSyncDeps(
        state_lock=lambda **kw: (_ for _ in ()).throw(AssertionError("should not acquire lock")),
        load_state=lambda: state,
        save_state=lambda s: calls.append(("save", s)),
        notify=lambda event, payload, **kw: calls.append(("notify", event, payload)),
        node_configs={"remote": {"host": "user@host"}},
        infer_bapr_result_dirs_from_cmd=lambda cmd, cwd: [],
        sync_one_result=lambda cand: (_ for _ in ()).throw(AssertionError("should not sync")),
        result_sync_timeout_s=60,
        result_sync_stale_grace_s=60,
        result_sync_max_per_cycle=1,
        result_sync_dependency_max_per_cycle=1,
        result_sync_max_attempts=3,
        now=lambda: 1000.0,
        result_sync_disk_check=lambda _p: (False, "DISK_LOW_WAIT: /mnt/e free=5.10GB < min=20.0GB"),
    )

    sync_completed_results_outside_lock(deps=deps)

    assert len(calls) == 1
    assert calls[0][0] == "notify"
    assert calls[0][1] == "result_sync_waiting"
    assert calls[0][2]["reason"] == "low_disk"
    assert state["tasks"][0]["result_sync_attempts"] == 0


def test_mid_sync_low_disk_does_not_burn_retry_attempts():
    calls = []
    task = {
        "id": "t1",
        "status": "done",
        "node": "remote",
        "result_dir": "/remote/t1",
        "local_result_dir": "/local/t1",
        "result_synced_at": None,
        "result_sync_attempts": 2,
    }
    state = {"tasks": [task]}

    class _NoopLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    deps = ResultSyncDeps(
        state_lock=lambda **kw: _NoopLock(),
        load_state=lambda: state,
        save_state=lambda s: calls.append("save"),
        notify=lambda event, payload, **kw: calls.append((event, payload)),
        node_configs={"remote": {"host": "user@host"}},
        infer_bapr_result_dirs_from_cmd=lambda cmd, cwd: [],
        sync_one_result=lambda cand: (False, "DISK_LOW_WAIT: /mnt/e free=4.80GB < min=20.0GB"),
        result_sync_timeout_s=60,
        result_sync_stale_grace_s=60,
        result_sync_max_per_cycle=1,
        result_sync_dependency_max_per_cycle=1,
        result_sync_max_attempts=3,
        now=lambda: 1000.0,
    )

    sync_completed_results_outside_lock(deps=deps)

    assert task["result_sync_attempts"] == 2
    assert "DISK_LOW_WAIT:" in task["result_sync_error"]
    assert any(isinstance(c, tuple) and c[0] == "result_sync_waiting" for c in calls)


def test_executor_adds_exclude_patterns_and_honors_disk_guard(tmp_path):
    captured = []

    class _Done:
        returncode = 0
        stderr = ""

    def fake_run(args, **kwargs):
        captured.append(list(args))
        return _Done()

    deps = ResultSyncExecutorDeps(
        node_is_windows=lambda n: False,
        sync_windows_result=lambda c: (True, "win"),
        remote_path_for_node=lambda n, p: p,
        relay_node_for_node=lambda n: None,
        relay_path_for_node=lambda n, p: p,
        relay_ssh_target_for_node=lambda n: n,
        run_on=lambda *a, **kw: (0, "", ""),
        ssh_rsync_shell_for_node=lambda n: "ssh",
        rsync_path_for_node=lambda n, p: f"{n}:{p}",
        ssh_target_for_node=lambda n: n,
        result_sync_timeout_s=60,
        subprocess_run=fake_run,
        exclude_patterns=("replay_buffer*.npz", "*.replay_buffer.npz*"),
        disk_check=lambda _dst: (True, ""),
    )

    dst = tmp_path / "run1"
    ok, msg = sync_one_result(
        {"node": "gpu1", "result_dir": "/remote/run1", "local_result_dir": str(dst)},
        deps=deps,
    )
    assert (ok, msg) == (True, "ok")
    assert captured[0] == [
        "rsync", "-az", "--partial",
        "--exclude", "replay_buffer*.npz",
        "--exclude", "*.replay_buffer.npz*",
        "-e", "ssh",
        "gpu1:/remote/run1/",
        str(dst) + "/",
    ]

    blocked_deps = ResultSyncExecutorDeps(
        node_is_windows=lambda n: False,
        sync_windows_result=lambda c: (True, "win"),
        remote_path_for_node=lambda n, p: p,
        relay_node_for_node=lambda n: None,
        relay_path_for_node=lambda n, p: p,
        relay_ssh_target_for_node=lambda n: n,
        run_on=lambda *a, **kw: (0, "", ""),
        ssh_rsync_shell_for_node=lambda n: "ssh",
        rsync_path_for_node=lambda n, p: f"{n}:{p}",
        ssh_target_for_node=lambda n: n,
        result_sync_timeout_s=60,
        subprocess_run=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("rsync should not run")),
        disk_check=lambda _dst: (False, "DISK_LOW_WAIT: /mnt/e free=5.00GB < min=20.0GB"),
    )
    ok2, msg2 = sync_one_result(
        {"node": "gpu1", "result_dir": "/remote/run1", "local_result_dir": str(dst)},
        deps=blocked_deps,
    )
    assert ok2 is False
    assert low_disk_waiting(msg2)


def test_config_exports_disk_guard_and_exclude_defaults():
    cfg = build_scheduler_config_exports(environ={})
    assert cfg["RESULT_SYNC_MIN_FREE_GB"] == 20.0
    assert "replay_buffer*.npz" in cfg["RESULT_SYNC_EXCLUDE_PATTERNS"]

    cfg_off = build_scheduler_config_exports(
        environ={
            "SCHEDULEURM_RESULT_SYNC_MIN_FREE_GB": "0",
            "SCHEDULEURM_RESULT_SYNC_EXCLUDE_PATTERNS": "none",
        }
    )
    assert cfg_off["RESULT_SYNC_MIN_FREE_GB"] == 0.0
    assert cfg_off["RESULT_SYNC_EXCLUDE_PATTERNS"] == ()

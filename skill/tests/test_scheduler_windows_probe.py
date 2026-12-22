from dataclasses import replace
from contextlib import ExitStack
from types import SimpleNamespace
import ctypes
import json
import subprocess

import pytest

from scheduler_transport.budget import TransportBusy, transport_guard
from skill.scheduler_windows import monitor
from skill.scheduler_windows_probe import (
    WindowsNodeProbeDeps,
    collect_windows_probe_targets,
    normalize_windows_json_rows,
    probe_windows_node,
    schedulable_windows_cpu_from_logical,
    windows_log_exit_results_from_rows,
    windows_process_results_from_rows,
    windows_queue_accounting_fallback_result,
    windows_terminal_log_result,
)


class _Proc:
    def __init__(self, returncode=0, stdout=b"OK\r\n"):
        self.returncode = returncode
        self.stdout = stdout


def _node_probe_deps(
    *,
    nodes=None,
    tasks=None,
    ps_results=None,
    subprocess_result=None,
    env_cpu_load_source=None,
):
    nodes = nodes or {"win": {"cpu_cores": 128, "ram_mb": 524288}}
    tasks = tasks or []
    ps_results = list(ps_results or [(0, "500000|524288|256\n", "")])
    calls = []

    def run_windows_ps(node, script, **kwargs):
        calls.append(("ps", node, script, kwargs))
        if ps_results:
            return ps_results.pop(0)
        return 0, "500000|524288|256\n", ""

    def run_subprocess(args, **kwargs):
        calls.append(("subprocess", args, kwargs))
        return subprocess_result if subprocess_result is not None else _Proc()

    deps = WindowsNodeProbeDeps(
        node_configs=nodes,
        queue_tasks=lambda: list(tasks),
        run_windows_ps=run_windows_ps,
        run_subprocess=run_subprocess,
        ssh_base_args=lambda node: ["ssh", node],
        windows_probe_error_hint=lambda node, msg: f"hint:{node}:{msg}",
        env_cpu_load_source=env_cpu_load_source,
    )
    return deps, calls


def test_collect_windows_probe_targets_filters_running_windows_with_pids():
    state = {"tasks": [
        {"id": "w1", "status": "running", "node": "win", "remote_pids": [11]},
        {"id": "l1", "status": "running", "node": "linux", "remote_pids": [12]},
        {"id": "w2", "status": "done", "node": "win", "remote_pids": [13]},
        {"id": "w3", "status": "running", "node": "win", "remote_pids": []},
    ]}
    out = collect_windows_probe_targets(
        state,
        node_is_windows=lambda node: node == "win",
        task_pids=lambda task: task.get("remote_pids") or [],
    )

    assert list(out) == ["win"]
    assert [task["id"] for task, _pids in out["win"]] == ["w1"]


def test_schedulable_windows_cpu_from_logical_honors_declared_cap_and_ht_skip():
    assert schedulable_windows_cpu_from_logical(256, {"cpu_cores": 128}) == 128
    assert schedulable_windows_cpu_from_logical(64, {"cpu_cores": 128}) == 32
    assert schedulable_windows_cpu_from_logical(
        64,
        {"cpu_cores": 128, "windows_skip_ht_pair": False},
    ) == 64


def test_probe_windows_node_queue_mode_uses_live_ram_and_queue_cpu():
    deps, calls = _node_probe_deps(
        tasks=[
            {"id": "t1", "status": "running", "node": "win", "cpu_cores": 20, "ram_mb": 1000},
            {"id": "t2", "status": "running", "node": "win", "cpu_cores": 12, "current_ram_mb": 2000},
            {"id": "t3", "status": "running", "node": "other", "cpu_cores": 99},
        ],
        ps_results=[(0, "#< CLIXML noise\n500000|524288|256\n", "")],
    )

    out = probe_windows_node("win", deps=deps)

    assert out["alive"] is True
    assert out["probe_fallback"] == "queue_cpu_live_ram"
    assert out["total_cpu"] == 128
    assert out["free_cpu"] == 96
    assert out["cpu_load_pct"] == 25
    assert out.get("windows_host_cpu_pct") is None
    assert out["free_ram_mb"] == 500000
    assert out["actual_free_ram_mb"] == 500000
    assert out["total_ram_mb"] == 524288
    assert len([call for call in calls if call[0] == "ps"]) == 1


@pytest.mark.parametrize("sample,expected", [
    ("0", 0), ("73", 73), ("100", 100), ("101", None), ("", None), ("N/A", None),
])
def test_windows_host_cpu_is_display_only_and_optional(sample, expected):
    deps, calls = _node_probe_deps(
        tasks=[{"status": "running", "node": "win", "cpu_cores": 16}],
        ps_results=[(0, f"500000|524288|256|{sample}\r\n", "")],
    )
    out = probe_windows_node("win", deps=deps)
    assert len(calls) == 1
    script = calls[0][2]
    assert "Get-CimInstance" not in script and "Get-WmiObject" not in script
    assert out.get("windows_host_cpu_pct") == expected
    assert out["probe_fallback"] == "queue_cpu_live_ram"
    assert out["free_ram_mb"] == 500000
    assert out["free_cpu"] == 112
    assert out["loadavg"] == 16.0
    assert out["cpu_load_pct"] == 12


def test_host_cpu_sample_weights_all_groups_and_rejects_partial_results(monkeypatch):
    selected = []
    # A saturated 64-processor group and an idle 32-processor group. The
    # second sample is delayed on the busy group, which must not raise its weight.
    times = iter([(0, 0, 0), (0, 0, 0), (0, 50, 150), (50, 50, 0)])

    def select(thread, affinity, previous):
        selected.append(affinity._obj.group)
        return True

    def sample(*pointers):
        for ptr, value in zip(pointers, next(times)):
            ptr._obj.value = value
        return True

    kernel = SimpleNamespace(
        GetCurrentThread=lambda: -2, GetActiveProcessorGroupCount=lambda: 2,
        GetActiveProcessorCount=lambda i: [64, 32][i], SetThreadGroupAffinity=select,
        GetSystemTimes=sample,
    )
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    assert monitor.cpu_percent(monitor._group_times(96), monitor._group_times(96)) == 67
    assert selected == [0, 1, 0, 1]
    with pytest.raises(OSError):
        monitor._group_times(128)
    assert monitor.cpu_percent([(64, 0, 0)], [(64, 1, 0)]) is None


def test_workload_groups_mpi_workers_skips_reused_pids_and_retains_ancestors(monkeypatch):
    monkeypatch.setattr(monitor, "_owner", lambda pid: "unknown")
    monkeypatch.setattr(monitor.os, "getpid", lambda: 10000)
    monkeypatch.setattr(monitor.os, "getppid", lambda: 10001)
    table = {
        1: (0, "mpiexec.exe", 100, 0, 3, 1),
        2: (1, "smpd.exe", 200, 0, 8, 1),
        3: (2, "explicit.exe", 210, 0, 90, 1),
        4: (2, "explicit.exe", 210, 0, 110, 1),
        5: (2, "python.exe", 220, 0, 140, 1),
        10000: (10001, "python.exe", 230, 0, 400, 1),
    }
    after = {**table, 3: (2, "explicit.exe", 210, 5000000, 90, 1),
             5: (2, "python.exe", 240, 4000000, 140, 1)}
    rows = monitor.workload_rows(table, after, 1, 1)
    assert [(p["pid"], p["pgid"], p["pcpu"]) for p in rows] == [(3, 1, 50), (4, 1, 0)]
    assert all(p["ancestors"] == [2, 1] and "cmdline" not in p for p in rows)


def test_monitor_cpu_ram_gpu_and_processes_are_separate_from_dispatch_capacity():
    gpu = dict(idx=0, name="NVIDIA T1000", used_mb=651, total_mb=4096, free_mb=3285, util_pct=5)
    row = dict(pid=42, pgid=20, owner="unknown", comm="explicit.exe",
               ancestors=[20], pcpu=50, elapsed_s=600, rss_mb=100)
    data = json.dumps({"monitor_gpus": [gpu], "processes": [row], "free_cpu": 0, "gpus": [gpu]})
    deps, calls = _node_probe_deps(
        nodes={"win": {"windows_python": r"F:\v\Scripts\python.exe", "windows_monitor": True}},
        subprocess_result=_Proc(stdout=("454000|524141|256|4\r\nWINDOWS_MONITOR " + data).encode()),
    )
    out = probe_windows_node("win", deps=deps)
    assert len(calls) == 1 and calls[0][0] == "subprocess"
    assert calls[0][1][-3:] == ["-I", "-B", "-"]
    assert b"GetSystemTimes" in calls[0][2]["input"]
    assert out["monitor_gpus"] == [gpu] and out["gpus"] == []
    assert out["free_cpu"] == 128 and out["windows_host_cpu_pct"] == 4
    assert out["process_snapshot"]["processes"] == [row]
    assert out["process_snapshot"]["received_at"] > 0


def test_windows_monitor_gpus_false_suppresses_gpu_fields_and_passes_no_gpu():
    gpu = dict(idx=0, name="NVIDIA T1000", used_mb=651, total_mb=4096, free_mb=3285, util_pct=5)
    row = dict(pid=42, pgid=20, owner="unknown", comm="python.exe",
               ancestors=[20], pcpu=50, elapsed_s=600, rss_mb=100)
    data = json.dumps({"monitor_gpus": [gpu], "processes": [row]})
    deps, calls = _node_probe_deps(
        nodes={"win": {
            "windows_python": r"F:\v\Scripts\python.exe",
            "windows_monitor": True,
            "windows_monitor_gpus": False,
        }},
        subprocess_result=_Proc(stdout=("454000|524141|256|12\r\nWINDOWS_MONITOR " + data).encode()),
    )
    out = probe_windows_node("win", deps=deps)
    assert calls[0][1][-4:] == ["-I", "-B", "-", "--no-gpu"]
    assert out["gpus"] == []
    assert "monitor_gpus" not in out
    assert "gpu_probe_error" not in out
    assert out["windows_host_cpu_pct"] == 12
    assert out["process_snapshot"]["processes"] == [row]


@pytest.mark.parametrize("raw", [b"", b"WINDOWS_MONITOR {", b'WINDOWS_MONITOR {"processes":[{}]}'])
def test_partial_windows_monitor_output_preserves_capacity(raw):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 12, output=b"480000|524141|128|51\n" + raw)
    deps, calls = _node_probe_deps(
        nodes={"win": {"windows_python": r"F:\v\Scripts\python.exe", "windows_monitor": True}},
    )
    out = probe_windows_node("win", deps=replace(deps, run_subprocess=timeout))
    assert not calls and out["alive"] and out["windows_host_cpu_pct"] == 51
    assert out["actual_free_ram_mb"] == 480000 and out["gpus"] == []
    assert out["gpu_probe_error"] and out["process_probe_error"]


def test_windows_monitor_unavailable_still_reads_powershell_ram():
    deps, calls = _node_probe_deps(
        nodes={"win": {"windows_python": r"F:\v\Scripts\python.exe", "windows_monitor": True}},
        subprocess_result=_Proc(returncode=1, stdout=b""),
    )
    out = probe_windows_node("win", deps=deps)
    assert [c[0] for c in calls] == ["subprocess", "ps"]
    assert out["alive"] and out["actual_free_ram_mb"] == 500000
    assert out["gpus"] == [] and "monitor_gpus" not in out


def test_probe_windows_node_live_mode_uses_full_probe_load_pct():
    deps, _calls = _node_probe_deps(
        nodes={"win": {"cpu_cores": 8, "ram_mb": 1000, "windows_cpu_load_source": "live"}},
        ps_results=[(0, "noise\n700|1200|16|25\n", "")],
    )

    out = probe_windows_node("win", deps=deps)

    assert out["alive"] is True
    assert "probe_fallback" not in out
    assert out["total_cpu"] == 8
    assert out["free_cpu"] == 6
    assert out["loadavg"] == 2.0
    assert out["free_ram_mb"] == 700
    assert out["total_ram_mb"] == 1000


def test_probe_windows_node_full_probe_parse_failure_falls_back_to_queue_accounting():
    deps, calls = _node_probe_deps(
        nodes={"win": {"cpu_cores": 128, "ram_mb": 524288, "windows_cpu_load_source": "live"}},
        tasks=[{"id": "t1", "status": "running", "node": "win", "cpu_cores": 40, "current_ram_mb": 1000}],
        ps_results=[
            (0, "not-a-probe-row\n", ""),
            (0, "400000|524288|256\n", ""),
            (0, "400000|524288|256|85\n", ""),
        ],
    )

    out = probe_windows_node("win", deps=deps)

    assert out["alive"] is True
    assert out["probe_fallback"] == "queue_accounting"
    assert out["windows_host_cpu_pct"] == 85
    assert out["free_cpu"] == 88
    assert out["free_ram_mb"] == 400000
    assert out["probe_fallback_reason"] == "not-a-probe-row"
    assert any(call[0] == "subprocess" for call in calls)


def test_probe_windows_node_fallback_marks_down_when_ping_fails():
    deps, _calls = _node_probe_deps(
        nodes={"win": {"cpu_cores": 128, "ram_mb": 524288, "windows_cpu_load_source": "live"}},
        ps_results=[(0, "bad\n", "")],
        subprocess_result=_Proc(returncode=255, stdout=b""),
    )

    out = probe_windows_node("win", deps=deps)

    assert out == {
        "name": "win",
        "alive": False,
        "error": "hint:win:bad",
    }


@pytest.mark.parametrize("mode", ["queue", "live", "fallback"])
def test_windows_capacity_wait_does_not_mark_node_down(mode):
    def waiting(*args, **kwargs):
        raise TransportBusy(["win"])

    deps, _ = _node_probe_deps(env_cpu_load_source="queue" if mode == "queue" else "live")
    deps = replace(deps, run_subprocess=waiting,
                   run_windows_ps=(lambda *args, **kwargs: (0, "bad", ""))
                   if mode == "fallback" else waiting)
    out = probe_windows_node("win", deps=deps)
    assert out["alive"] is None
    assert out["transport_waiting"] is True
    assert "TRANSPORT_WAIT:" in out["error"]


def test_windows_node_probe_uses_reserved_transport_capacity(tmp_path):
    def probe(*args, **kwargs):
        with transport_guard(["ssh", "win"], root=tmp_path, wait_s=0):
            return 0, "500000|524288|256\n", ""

    deps, _ = _node_probe_deps()
    with ExitStack() as active:
        for _ in range(6):
            active.enter_context(transport_guard(["ssh", "win"], root=tmp_path, wait_s=0))
        assert probe_windows_node("win", deps=replace(deps, run_windows_ps=probe))["alive"] is True


def test_windows_terminal_log_result_marks_rc_and_reason():
    result = windows_terminal_log_result(2)

    assert result["state"] == "dead"
    assert result["terminal_ok"] is False
    assert result["backend_state"] == "WINDOWS_LOG_RC_2"
    assert result["exit_code"] == 2


def test_windows_log_exit_results_from_rows_handles_exit_alive_and_dead_candidates():
    rows = [
        {"id": "exit", "log_exit": True, "exit_code": 0},
        {"id": "alive", "alive": [10, 11], "ram_mb": 2048, "candidate_count": 2},
        {"id": "dead", "alive": [], "candidate_count": 1},
    ]
    out = windows_log_exit_results_from_rows(rows)

    assert out["exit"]["terminal_ok"] is True
    assert out["alive"] == {
        "state": "alive",
        "alive_pids": [10, 11],
        "vram_mb": 0,
        "ram_mb": 2048,
        "pcpu": 0.0,
        "probe_fallback": "windows_log_pid_liveness",
    }
    assert out["dead"]["state"] == "dead"
    assert out["dead"]["probe_fallback"] == "windows_log_pid_liveness"


def test_windows_queue_accounting_fallback_result_uses_known_and_declared_usage():
    task = {
        "id": "t",
        "alive_pids": [21],
        "current_ram_mb": 3000,
        "peak_ram_mb": 2000,
        "ram_mb": 1000,
        "cpu_cores": 4,
    }
    out = windows_queue_accounting_fallback_result(
        task, [20, 21], "windows_queue_accounting")

    assert out["state"] == "alive"
    assert out["alive_pids"] == [20, 21]
    assert out["ram_mb"] == 3000
    assert out["pcpu"] == 400.0
    assert out["probe_fallback"] == "windows_queue_accounting"


def test_windows_process_results_from_rows_maps_alive_log_exit_unknown_and_dead():
    tasks = [
        ({"id": "alive", "cpu_cores": 2}, [100]),
        ({"id": "exit"}, [200]),
        ({"id": "unknown"}, [300]),
        ({"id": "dead"}, [400]),
    ]
    rows = [
        {"root": 100, "alive": [100, 101], "ram_mb": 1024, "pcpu": 0.0},
        {"root": 200, "log_exit": True, "exit_code": 7},
    ]
    out = windows_process_results_from_rows(
        tasks,
        rows,
        local_launch_transport_alive=lambda task: task.get("id") == "unknown",
    )

    assert out["alive"] == {
        "state": "alive",
        "alive_pids": [100, 101],
        "vram_mb": 0,
        "ram_mb": 1024,
        "pcpu": 200.0,
    }
    assert out["exit"]["backend_state"] == "WINDOWS_LOG_RC_7"
    assert out["unknown"]["state"] == "unknown"
    assert out["dead"]["state"] == "dead"


def test_normalize_windows_json_rows_accepts_object_and_rejects_empty_when_required():
    assert normalize_windows_json_rows('{"root": 1}', require_nonempty=True) == [{"root": 1}]
    assert normalize_windows_json_rows("[]", require_nonempty=False) == []
    try:
        normalize_windows_json_rows("[]", require_nonempty=True)
    except ValueError as exc:
        assert "no rows" in str(exc)
    else:
        raise AssertionError("expected empty list rejection")

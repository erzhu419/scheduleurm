from __future__ import annotations

import subprocess

from skill.scheduler_node import inventory as scheduler_nodes
from skill.scheduler_probe.node import ProbeNodeDeps, _probe_command, parse_probe_output, probe_node


def _sample_output(*, loadavg="4.0", cores=16, threads="20 4096 30 1000"):
    return (
        "0, 1000, 24000, 23000, 10\n"
        "1, 2000, 24000, 22000, 20\n"
        "===SEP===\n"
        "30000\n"
        "64000\n"
        "===SEP===\n"
        f"{cores}\n"
        "===SEP===\n"
        f"{loadavg}\n"
        "===SEP===\n"
        "0, 40\n"
        "1, 90\n"
        "---SAMPLE---\n"
        "0, 70\n"
        "1, 30\n"
        "---SAMPLE---\n"
        "===SEP===\n"
        f"{threads}\n"
    )


def _deps(
    *,
    nodes=None,
    run_calls=None,
    run_results=None,
    path_exists=False,
    windows_extras=None,
    sleep_calls=None,
):
    nodes = nodes or {}
    run_calls = run_calls if run_calls is not None else []
    run_results = list(run_results or [(0, _sample_output(), "")])
    sleep_calls = sleep_calls if sleep_calls is not None else []

    def run_on(node, cmd, **kwargs):
        run_calls.append((node, cmd, kwargs))
        if run_results:
            return run_results.pop(0)
        return 0, _sample_output(), ""

    return ProbeNodeDeps(
        node_configs=nodes,
        canonical_node_name=lambda name: {"alias": "node001"}.get(name, name),
        node_is_windows=lambda name: name == "win",
        probe_windows_node=lambda name: {"name": name, "alive": True, "windows": True},
        path_exists=lambda path: path_exists,
        run_on=run_on,
        probe_windows_host_extras=lambda: windows_extras,
        sleep=lambda seconds: sleep_calls.append(seconds),
    )


def test_parse_probe_output_uses_memavailable_first_caps_declared_ram_and_averages_gpu_util():
    deps = _deps()

    result = parse_probe_output(
        "node001",
        {"ram_mb": 56000, "cpu_cores": 12},
        _sample_output(loadavg="4.0"),
        deps=deps,
    )

    assert result["name"] == "node001"
    assert result["alive"] is True
    assert result["actual_free_ram_mb"] == 30000
    assert result["total_ram_mb"] == 56000
    assert result["free_ram_mb"] == 30000
    assert result["total_cpu"] == 12
    assert result["free_cpu"] == 8
    assert result["cores"] == 16
    assert result["user_threads"] == 20
    assert result["user_thread_limit"] == 4096
    assert result["free_user_threads"] == 4076
    assert result["cgroup_pids_current"] == 30
    assert result["cgroup_pids_max"] == 1000
    assert result["free_cgroup_pids"] == 970
    assert result["gpus"][0]["util_pct"] == 40
    assert result["gpus"][1]["util_pct"] == 46


def test_short_nonzero_gpu_pulse_is_visible_without_changing_saturation_input():
    out = _sample_output().replace("23000, 10", "23000, 0").replace("0, 40", "0, 1").replace("0, 70", "0, 0")
    first = parse_probe_output("gpu", {}, out, deps=_deps())["gpus"][0]
    assert first["util_pct"] == 0
    assert first["util_short_pct"] == 1 / 3


def test_hpc_individual_probe_budgets_physical_cores_not_smt_threads():
    for idx in range(1, 7):
        name = f"node{idx:03d}"
        result = parse_probe_output(
            name, scheduler_nodes.NODES[name],
            _sample_output(cores=192, loadavg="20.0"), deps=_deps(),
        )
        assert result["cores"] == 192
        assert result["total_cpu"] == 96
        assert result["free_cpu"] == 76


def test_node007_probe_does_not_count_64_smt_threads_as_physical_capacity():
    for loadavg, expected_free in (("20.0", 12), ("32.0", 0), ("35.05", 0)):
        result = parse_probe_output(
            "node007", scheduler_nodes.NODES["node007"],
            _sample_output(cores=64, loadavg=loadavg), deps=_deps(),
        )
        assert result["cores"] == 64
        assert result["total_cpu"] == 32
        assert result["free_cpu"] == expected_free


def test_nvml_fallback_is_display_only_and_tracks_running_driver(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    driver = tmp_path / "version"
    driver.write_text("535.261.03\n")
    private = tmp_path / ".local/lib/scheduleurm/nvidia/535.261.03"
    private.mkdir(parents=True)
    (private / "libnvidia-ml.so.1").touch()
    smi = private / "nvidia-smi"
    smi.write_text(
        '#!/bin/sh\n[ "${LD_LIBRARY_PATH%%:*}" = "${0%/*}" ] || exit 1\n'
        'case "$1" in *memory.total*) echo "0, 750, 8192, 7200, 10";; '
        '*) echo "0, 40";; esac\n'
    )
    smi.chmod(0o700)
    # Keep the test independent of local graphics drivers and user processes.
    command = _probe_command("/missing/nvidia-smi").replace("/sys/module/nvidia/version", str(driver))
    command = command.partition("u=$(id -un")[0] + 'echo "$_sched_smi"'
    def sample():
        return subprocess.check_output(["bash", "-c", command], timeout=5, text=True)

    out = sample()
    assert out.strip().endswith(str(smi))
    info = scheduler_nodes.NODES["node007"]
    node = parse_probe_output("node007", info, out, deps=_deps())
    assert node["alive"] and node["gpus"] == []
    assert node["monitor_gpus"][0]["util_pct"] == 30
    assert node["monitor_gpus"][0]["free_mb"] == 7200
    assert "gpu_probe_error" not in node

    driver.write_text("535.999.00\n")
    node = parse_probe_output("node007", info, sample(), deps=_deps())
    assert node["alive"] and node["gpus"] == []
    assert "monitor_gpus" not in node and "nvidia-smi" in node["gpu_probe_error"]


def test_nvml_error_keeps_cpu_and_memory_and_is_not_a_cpu_only_node():
    out = "Failed to initialize NVML: Driver/library version mismatch\n===SEP===\n" + _sample_output().split("===SEP===\n", 1)[1]
    node = parse_probe_output("gpu_b", scheduler_nodes.NODES["gpu_b"], out, deps=_deps())
    assert not node["gpus"] and "mismatch" in node["gpu_probe_error"]
    assert node["alive"] and node["free_ram_mb"] == 30000 and node["cores"] == 16
    assert "gpu_probe_error" not in parse_probe_output("cpu", {}, out, deps=_deps())


def test_local_probe_prefers_windows_nvidia_smi_and_folds_host_extras():
    run_calls = []
    deps = _deps(
        nodes={"local": {"cpu_cores": 16, "ram_mb": 64000}},
        run_calls=run_calls,
        path_exists=True,
        windows_extras={
            "host_free_ram_mb": 20000,
            "host_total_ram_mb": 128000,
            "host_cpu_load_pct": 75,
            "gpu_compute_util_pct": 88,
        },
    )

    result = probe_node("local", deps=deps)

    assert "/mnt/c/WINDOWS/system32/nvidia-smi.exe" in run_calls[0][1]
    assert result["wsl_free_ram_mb"] == 30000
    assert result["host_free_ram_mb"] == 20000
    assert result["free_ram_mb"] == 20000
    assert result["host_total_ram_mb"] == 128000
    assert result["host_cpu_load_pct"] == 75
    assert result["host_cpu_used_cores"] == 12
    assert result["wsl_free_cpu"] == 12
    assert result["free_cpu"] == 4
    assert result["gpus"][0]["util_pct_compute"] == 88


def test_probe_node_retries_sudo_route_failures_then_succeeds():
    run_calls = []
    sleep_calls = []
    deps = _deps(
        nodes={"node001": {"sudo_ssh_host": "jump", "probe_attempts": 3}},
        run_calls=run_calls,
        run_results=[
            (255, "", "temporary ssh error"),
            (0, _sample_output(loadavg="1.0"), ""),
        ],
        sleep_calls=sleep_calls,
    )

    result = probe_node("alias", deps=deps)

    assert result["name"] == "node001"
    assert result["alive"] is True
    assert len(run_calls) == 2
    assert sleep_calls == [0.4]


def test_probe_node_ignores_removed_cluster_probe_config():
    run_calls = []
    deps = _deps(
        nodes={"node001": {"probe_slurm_cluster": True}},
        run_calls=run_calls,
    )

    result = probe_node("node001", deps=deps)

    assert result["name"] == "node001"
    assert result["alive"] is True
    assert run_calls and run_calls[0][0] == "node001"


def test_probe_node_reports_down_after_all_attempts_fail():
    deps = _deps(
        nodes={"node001": {"probe_attempts": 2}},
        run_results=[
            (1, "", "bad route"),
            (1, "", "still bad"),
        ],
        sleep_calls=[],
    )

    result = probe_node("node001", deps=deps)

    assert result == {
        "name": "node001",
        "alive": False,
        "error": "ssh/cmd failed: still bad",
    }


def test_probe_node_delegates_windows_but_ignores_removed_cluster_probe():
    run_calls = []
    deps = _deps(
        nodes={
            "win": {},
            "old-probe": {"probe_slurm_cluster": True},
        },
        run_calls=run_calls,
    )

    assert probe_node("win", deps=deps) == {"name": "win", "alive": True, "windows": True}
    result = probe_node("old-probe", deps=deps)
    assert result["name"] == "old-probe"
    assert result["alive"] is True
    assert "gpus" in result
    assert run_calls and run_calls[0][0] == "old-probe"


def test_probe_node_removed_backend_config_uses_normal_resource_probe():
    run_calls = []
    deps = _deps(
        nodes={"old-login": {"slurm_backend": "slurm"}},
        run_calls=run_calls,
    )

    result = probe_node("old-login", deps=deps)

    assert result["name"] == "old-login"
    assert result["alive"] is True
    assert "gpus" in result
    assert len(run_calls) == 1

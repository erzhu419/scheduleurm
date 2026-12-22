from __future__ import annotations

import subprocess
from types import SimpleNamespace
from dataclasses import replace

import pytest

from skill.scheduler_node import inventory as scheduler_nodes
from skill.scheduler_probe import sudo_cpu as sudo_probe


def test_parse_cpu_only_sudo_probe_uses_declared_caps_and_thread_limits():
    body = "90000\n128000\n__SEP__\n64\n__SEP__\n5.4\n__SEP__\n100 200 50 300\n"

    got = sudo_probe.parse_cpu_only_sudo_probe(
        "node001",
        body,
        node_configs={"node001": {"ram_mb": 100000, "cpu_cores": 32}},
    )

    assert got["alive"] is True
    assert got["free_ram_mb"] == 90000
    assert got["total_ram_mb"] == 100000
    assert got["free_cpu"] == 27
    assert got["cores"] == 64
    assert got["user_threads"] == 100
    assert got["free_user_threads"] == 100
    assert got["cgroup_pids_current"] == 50
    assert got["free_cgroup_pids"] == 250
    assert got["probe_source"] == "sudo_batch"


@pytest.mark.parametrize("loadavg,free_cpu", [(0, 96), (20, 76), (120, 0)])
def test_hpc_batch_probe_budgets_physical_cores_not_smt_threads(loadavg, free_cpu):
    body = (
        f"90000\n128000\n__SEP__\n192\n__SEP__\n{loadavg}\n"
        "__SEP__\n100 4096 50 1000\n"
    )
    for idx in range(1, 7):
        got = sudo_probe.parse_cpu_only_sudo_probe(
            f"node{idx:03d}", body, node_configs=scheduler_nodes.NODES,
        )
        assert got["cores"] == 192
        assert got["total_cpu"] == 96
        assert got["free_cpu"] == free_cpu


def _deps(stdout, *, probe_jump=True):
    route_jump_cache = {}
    outer_route_cache = {}
    return sudo_probe.SudoCpuBatchProbeDeps(
        node_configs={
            "login_hpc": {},
            "node001": {"sudo_ssh_host": "node001", "max_vram_per_task": 0, "ram_mb": 100000, "cpu_cores": 32},
            "gpu-node": {"sudo_ssh_host": "gpu", "max_vram_per_task": 12000},
        },
        route_jump_cache=route_jump_cache,
        outer_route_cache=outer_route_cache,
        route_cache_ttl_s=60,
        login_prefight_timeout_s=2,
        now=lambda: 100.0,
        outer_ssh_route_key=lambda name: "route",
        configured_proxy_jumps=lambda info: ["gpu2"],
        probe_ssh_proxy_jump=lambda name, jump, timeout: probe_jump,
        remote_bash_command_for_node=lambda name, cmd, timeout=None: f"REMOTE[{name}]",
        ssh_base_args_with_proxy=lambda node, jump: ["ssh", jump, node],
        run_ssh_subprocess=lambda args, **kwargs: SimpleNamespace(returncode=0, stdout=stdout, stderr=""),
    )


def test_probe_sudo_cpu_nodes_batch_parses_success_and_missing_results():
    stdout = (
        "__SCHED_NODE_BEGIN__ node001\n"
        "90000\n128000\n__SEP__\n64\n__SEP__\n5.4\n__SEP__\n100 200 50 300\n"
        "__SCHED_NODE_END__ node001 0\n"
    )

    got = sudo_probe.probe_sudo_cpu_nodes_batch(["node001", "gpu-node"], deps=_deps(stdout))

    assert set(got) == {"node001"}
    assert got["node001"]["alive"] is True
    assert got["node001"]["free_cpu"] == 27
    assert got["node001"]["probe_source"] == "sudo_batch"


def test_probe_sudo_cpu_nodes_batch_marks_down_when_no_proxy_jump():
    got = sudo_probe.probe_sudo_cpu_nodes_batch(
        ["node001"],
        deps=_deps("", probe_jump=False),
    )

    assert got["node001"]["alive"] is False
    assert "no working sudo-hop jump" in got["node001"]["error"]


def test_batch_route_capacity_wait_is_not_node_down():
    from scheduler_transport.budget import TransportBusy

    def waiting(*args, **kwargs):
        raise TransportBusy(["gpu2"])

    deps = replace(_deps(""), probe_ssh_proxy_jump=waiting)
    got = sudo_probe.probe_sudo_cpu_nodes_batch(["node001"], deps=deps)
    assert got["node001"]["alive"] is None
    assert got["node001"]["transport_waiting"] is True
    assert deps.outer_route_cache == {}


def _lease_process_configs():
    configs = {
        "login_hpc": {"host": "192.0.2.10", "ssh_user": "hpcuser", "monitor_only": True},
    }
    for i in range(1, 7):
        name = f"node00{i}"
        configs[name] = {
            "host": "192.0.2.10",
            "ssh_user": "hpcuser",
            "slurm_lease": True,
            "slurm_lease_node": name,
            "slurm_process_probe": True,
        }
    return configs


def test_slurm_process_batch_publishes_capacity_before_collecting_display_rows(sch, monkeypatch):
    published = []
    calls = []
    rows = [
        {"name": f"node00{i}", "alive": True, "slurm_lease_active": True,
         "free_cpu": 41, "free_ram_mb": 70000, "probe_source": "slurm_lease"}
        for i in range(1, 7)
    ]

    def sweep(*, deps, publish):
        for node in rows:
            publish(node)
        return rows

    def run_on(host, cmd, *, timeout, check):
        assert published == rows
        assert host == "login_hpc" and timeout == 10 and not check
        calls.append(cmd)
        # Exercise the real Bash framing and per-host exit status locally.
        stub = r'''
        fake_probe() {
            [[ "$2" == "su hpcuser -s /bin/bash -c "* ]] || return 3
            [[ "$2" == *"# scheduleurm-process-snapshot"* ]] || return 4
            printf '===SCHEDULEURM_PROCESSES===\n{"sampled_at":123,"processes":[],"host":"%s"}\n' "$1"
            [[ "$1" != node003 ]]
        }
        '''
        prefix = "timeout -k 1s 6s sudo -n /usr/bin/ssh "
        assert cmd.count(prefix) == 6
        local = cmd.replace(prefix, "fake_probe ")
        assert "sudo" not in local and "/usr/bin/ssh" not in local
        proc = subprocess.run(["bash", "-c", stub + local], capture_output=True, text=True,
                              timeout=5, check=True)
        return proc.returncode, proc.stdout, proc.stderr

    monkeypatch.setattr(sch, "NODES", _lease_process_configs())
    monkeypatch.setattr(sch, "_probe_all_nodes_impl", sweep)
    monkeypatch.setattr(sch, "run_on", run_on)
    result = sch.probe_all(publish=published.append)
    assert len(calls) == 1
    cached = sch._load_node_probe_cache()
    for capacity, display in zip(published, result):
        name = capacity["name"]
        assert "process_probe_error" not in capacity and "process_snapshot" not in capacity
        assert all(display[k] == v for k, v in capacity.items())
        if name == "node003":
            assert display["process_probe_error"] and "process_snapshot" not in display
        else:
            assert display["process_snapshot"]["host"] == name
            assert cached[name]["process_snapshot"] == display["process_snapshot"]


def test_slurm_process_probe_skips_unconfigured_down_or_waiting_hosts():
    rows = [
        {"name": "node001", "alive": False, "slurm_lease_active": True},
        {"name": "node002", "alive": True, "slurm_lease_active": True, "transport_waiting": True},
        {"name": "node003", "alive": True},
        {"name": "node004", "alive": True, "slurm_lease_active": True},
        {"name": "node007", "alive": True, "slurm_lease_active": True},
    ]
    configs = _lease_process_configs()
    configs["node004"] = {**configs["node004"], "slurm_process_probe": False}
    configs["node007"] = {**configs["node001"], "slurm_lease_node": "node007"}
    got = sudo_probe.with_lease_process_snapshots(
        rows, node_configs=configs, run_on=lambda *a, **kw: pytest.fail("unexpected SSH"),
    )
    assert got == rows


@pytest.mark.parametrize("failure", ["timeout", "route", "invalid"])
def test_slurm_process_failure_preserves_lease_health_and_capacity(failure):
    row = {"name": "node001", "alive": True, "slurm_lease_active": True, "free_cpu": 37}

    def run_on(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("probe", 10)
        if failure == "route":
            return 255, "", "unreachable"
        return 0, ("__SCHED_NODE_BEGIN__ node001\n===SCHEDULEURM_PROCESSES===\n[]\n"
                   "__SCHED_NODE_END__ node001 0\n"), ""

    got, = sudo_probe.with_lease_process_snapshots(
        [row], node_configs=_lease_process_configs(), run_on=run_on,
    )
    assert got.pop("process_probe_error")
    assert got == row


def test_node007_lease_gpu_telemetry_enriches_monitor_gpus_without_changing_capacity():
    row = {
        "name": "node007",
        "alive": True,
        "slurm_lease_active": True,
        "gpus": [],
        "free_cpu": 8,
        "total_cpu": 32,
        "slurm_total_gpus": 4,
        "slurm_idle_gpus": 0,
    }
    captured = []

    def run_on(host, cmd, *, timeout, check):
        assert host == "login_hpc" and not check
        captured.append(cmd)
        body = (
            "__SCHED_NODE_BEGIN__ node007\n"
            "0, 387, 11264, 10623, 10\n"
            "1, 8000, 11264, 3000, 90\n"
            "2, 387, 11264, 10623, 0\n"
            "3, 5120, 11264, 6000, 60\n"
            "===SEP===\n"
            "0, 16\n1, 96\n2, 0\n3, 66\n"
            "---SAMPLE---\n"
            "0, 19\n1, 99\n2, 0\n3, 69\n"
            "---SAMPLE---\n"
            "===SEP===\n"
            "===SCHEDULEURM_PROCESSES===\n"
            '{"sampled_at": 123, "processes": [{"pid": 99, "comm": "python"}]}\n'
            "__SCHED_NODE_END__ node007 0\n"
        )
        return 0, body, ""

    configs = _lease_process_configs()
    configs["node007"] = {
        "host": "192.0.2.10",
        "ssh_user": "hpcuser",
        "slurm_lease": True,
        "slurm_lease_node": "node007",
        "slurm_process_probe": True,
        "slurm_gpu_telemetry_probe": True,
        "nvidia_smi_path": "/usr/bin/nvidia-smi",
    }
    got, = sudo_probe.with_lease_process_snapshots(
        [row], node_configs=configs, run_on=run_on,
    )
    assert len(captured) == 1 and "nvidia-smi" in captured[0]
    assert got["gpus"] == []  # Slurm capacity unchanged
    assert got["free_cpu"] == 8
    assert len(got["monitor_gpus"]) == 4
    assert [g["idx"] for g in got["monitor_gpus"]] == [0, 1, 2, 3]
    assert got["monitor_gpus"][1]["free_mb"] == 3000
    assert got["monitor_gpus"][1]["util_pct"] == 95
    assert got["process_snapshot"]["processes"][0]["pid"] == 99

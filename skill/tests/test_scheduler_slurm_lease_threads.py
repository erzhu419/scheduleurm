from __future__ import annotations

import os
from skill.scheduler_slurm_lease.agent_script import LEASE_AGENT_SOURCE
from skill.scheduler_slurm_lease.broker_script import LEASE_BROKER_SOURCE


def _exec_source(source: str) -> dict:
    ns = {"__name__": "test_embedded"}
    exec(compile(source, "<embedded>", "exec"), ns)
    return ns


def test_lease_agent_counts_user_threads_via_proc_without_fork(monkeypatch):
    ns = _exec_source(LEASE_AGENT_SOURCE)

    def _forbid_ps(*_a, **_kw):
        raise AssertionError("ps subprocess should not be forked when /proc is readable")

    monkeypatch.setattr(ns["subprocess"], "check_output", _forbid_ps)
    count = ns["_count_user_threads_proc"](os.getuid())
    assert isinstance(count, int) and count >= 1

    metrics = ns["_host_metrics"]()
    assert isinstance(metrics["user_threads"], int) and metrics["user_threads"] >= 1


def test_lease_agent_ps_tree_falls_back_to_proc_when_fork_fails(monkeypatch):
    ns = _exec_source(LEASE_AGENT_SOURCE)

    def _eagain(*_a, **_kw):
        raise OSError(11, "Resource temporarily unavailable")

    monkeypatch.setattr(ns["subprocess"], "check_output", _eagain)
    children, rss_kb, _pcpu, stat_map, pgid_map = ns["_ps_tree_snapshot"]()
    pid = os.getpid()
    assert pid in stat_map
    assert pid in pgid_map
    assert rss_kb[pid] > 0
    assert any(pid in kids for kids in children.values())


def test_lease_broker_enforces_host_thread_pressure_and_cold_wave_budget():
    ns = _exec_source(LEASE_BROKER_SOURCE)
    check = ns["_host_thread_pressure_error"]

    req = {
        "min_free_user_threads": 600,
        "max_user_thread_fraction": 0.85,
        "launch_user_thread_reserve": 420,
        "default_user_thread_limit": 4096,
    }

    ok_leases = [{
        "healthy": True,
        "pending_user_threads": 420,
        "heartbeat": {"ts": 100.0, "host": {"user_threads": 1000, "user_thread_limit": 4096}},
    }]
    assert check("node004", ok_leases, req) == ""

    full_leases = [{
        "healthy": True,
        "pending_user_threads": 420,
        "heartbeat": {"ts": 100.0, "host": {"user_threads": 3100, "user_thread_limit": 4096}},
    }]
    err = check("node004", full_leases, req)
    assert err.startswith("slurm_lease_capacity: user thread pressure on node004")

    blind_leases = [{
        "healthy": True,
        "pending_user_threads": 0,
        "heartbeat": {"ts": 100.0, "host": {"user_threads": None, "user_thread_limit": 4096}},
    }]
    err = check("node004", blind_leases, req)
    assert err.startswith("slurm_lease_capacity: user thread telemetry unavailable on node004")

    cold_leases = [{"healthy": False, "pending_user_threads": 3360, "heartbeat": None}]
    err = check("node004", cold_leases, req)
    assert err.startswith("slurm_lease_capacity: cold-wave user thread budget on node004")


def test_cold_wave_heavy_cpu_debit_caps_single_node_before_4096(sch, monkeypatch):
    monkeypatch.setattr(sch, "NODES", {
        "node004": {
            "host": "hpc",
            "cpu_cores": 96,
            "physical_cores": 96,
            "reserved_cpu_cores": 1,
            "max_vram_per_task": 0,
            "ram_headroom_frac": 0.10,
            "default_user_thread_limit": 4096,
            "min_free_user_threads_for_cpu_task": 512,
            "min_free_user_threads_for_heavy_cpu_task": 600,
            "max_user_thread_fraction_for_cpu_task": 0.85,
            "cpu_launch_user_thread_reserve": 16,
            "heavy_cpu_launch_user_thread_reserve": 420,
        }
    })
    node_state = {
        "name": "node004",
        "alive": True,
        "total_cpu": 96,
        "free_cpu": 95,
        "observed_free_cpu": 95,
        "cpu_hard_free": 95,
        "free_ram_mb": 180000,
        "total_ram_mb": 192000,
        "running_count": 0,
        "gpus": [],
        "slurm_lease_active": True,
        "slurm_lease_pool": "hpc",
        "slurm_qos": "normal",
        "slurm_lease_count": 0,
        "slurm_lease_max_cpus": 96,
        "slurm_lease_chunk_cpus": 8,
        "slurm_cpus_per_slot": 1,
        "slurm_user_jobs": 0,
        "slurm_max_jobs": 0,
        "slurm_qos_remaining_cpus": None,
        "slurm_lease_expandable_slots": 95,
        "slurm_lease_free_by_job": [],
    }
    placed = 0
    for idx in range(25):
        task = {
            "id": f"t_heavy_{idx}",
            "status": "queued",
            "project": "sim_cpu",
            "cpu_cores": 4,
            "ram_mb": 4096,
            "est_vram_mb": 0,
            "cmd": "/work/sim/run_carla_hpc_cpu.sh --roots 0",
            "allowed_nodes": ["node004"],
        }
        p = sch.pick_placement(task, [node_state])
        if p is None:
            break
        task["node"], task["gpu_idx"] = p
        sch._debit_node_resources_for_launch([node_state], task)
        placed += 1
    assert 7 <= placed <= 9, f"expected 7..9 heavy CPU tasks on cold node, got {placed}"
    assert "user thread pressure" in sch._build_no_fit_reason(task, [node_state])

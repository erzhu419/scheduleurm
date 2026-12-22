"""Paired GPU stages must pass the same checks locally and at reservation."""
import os
import subprocess
import time

import pytest

from skill.scheduler_slurm_lease.agent_script import LEASE_AGENT_SOURCE
from skill.scheduler_slurm_lease.broker_script import LEASE_BROKER_SOURCE


def test_pair_is_scoped_to_the_selected_card_and_respects_live_headroom(sch):
    pytest.importorskip("fcntl")
    task = dict(id="queued", project="unit", status="queued", cpu_cores=6, ram_mb=16000,
                est_vram_mb=10500, gpu_phase_group="guarded", gpu_phase_peer_mb=600,
                allowed_nodes=["node007"])
    node = dict(name="node007", alive=True, free_cpu=8, total_cpu=32, user_threads=512, user_thread_limit=4096,
                total_ram_mb=192793, free_ram_mb=85000, slurm_lease_active=True,
                slurm_lease_free_by_job=[], slurm_gpu_lease_free_by_job=[6],
                slurm_lease_expandable_slots=0, slurm_expandable_gpus=0,
                slurm_cpus_per_slot=1, slurm_lease_max_cpus=32, slurm_user_jobs=10,
                slurm_max_jobs=10)
    gpu = dict(idx=2, util_pct=22, total_mb=11264, used_mb=10754, free_mb=510,
               observed_free_mb=10210, observed_used_mb=800, lease_slots_free=6,
               lease_task_count=1, lease_id="one", lease_phase_group="guarded",
               lease_phase_peak_mb=10500, lease_phase_peer_mb=600)
    broker = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, broker)

    def fits(item, count=1, free=10210):
        node["gpus"] = [dict(gpu, lease_task_count=count, observed_free_mb=free)]
        lease = dict(gpu, physical_gpus=[2], active_keys={str(i): 6 for i in range(count)},
                     gpu_cards=[dict(gpu, free_mb=free)])
        local = sch.pick_placement(item, [node]) == ("node007", 2)
        remote = broker["_gpu_memory_fits"](lease, dict(item, target_gpu_idx=2, vram_margin_mb=500))
        assert local == remote, sch._explain_node_fit(item, node)
        return local

    assert fits(task)
    assert not fits(task, count=2)
    assert not fits(task, free=1099)
    assert not fits(dict(task, gpu_phase_group=""))
    assert not fits(dict(task, gpu_phase_group="unrelated"))
    assert not fits(dict(task, gpu_phase_peer_mb=100))
    assert not fits(dict(task, est_vram_mb=2600))
    assert not fits(dict(task, est_vram_mb=300, gpu_phase_group=""))
    node["gpus"] = [dict(gpu, lease_task_count=0, lease_phase_group="", free_mb=11010,
                         used_mb=0, lease_slots_free=12)]
    assert sch.pick_placement(task, [node]) == ("node007", 2)


def test_lease_nvml_limits_metrics_to_allocated_cards(tmp_path):
    pytest.importorskip("fcntl")
    agent = {"__name__": "test_agent"}
    exec(LEASE_AGENT_SOURCE, agent)
    smi = tmp_path / "nvidia-smi"
    smi.touch(mode=0o700)
    rows = ["0, GPU-a, 9000, 11264, 2000, 90", "1, GPU-b, 2000, 11264, 9000, 20"]

    def query(path, env, args):
        if "--query-gpu=" in args[0]:
            return "\n".join(rows)
        return "GPU-a, 100, 9000\nGPU-b, 101, 2000"
    agent["_query_nvidia_smi"] = query
    cards, pids, _ = agent["_gpu_metrics"](str(smi), "", [1])
    assert [(g["idx"], g["util_pct"]) for g in cards] == [(1, 20)]
    assert pids == {101: 2000}
    rows[:] = ["0, GPU-b, 2000, 11264, 9000, 20"]
    cards, _, _ = agent["_gpu_metrics"](str(smi), "", [1])
    assert cards[0]["idx"] == 1 and cards[0]["logical_idx"] == 0


def test_first_gpu_lease_verifies_thread_pressure_on_the_agent(sch, monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.setitem(
        sch.NODES,
        "node007",
        dict(sch.NODES["node007"], slurm_lease=True, slurm_lease_gpus_enabled=True),
    )
    task = dict(id="first", project="unit", status="queued", cpu_cores=6, ram_mb=16000,
                est_vram_mb=10500, allowed_nodes=["node007"])
    card = dict(idx=2, free_mb=11010, total_mb=11264, used_mb=0, util_pct=0, slurm_lease_expandable=True)
    node = dict(name="node007", alive=True, free_cpu=14, total_cpu=32, free_ram_mb=85000,
                total_ram_mb=192793, slurm_lease_active=True, slurm_lease_free_by_job=[],
                slurm_gpu_lease_free_by_job=[], slurm_lease_expandable_slots=46, slurm_expandable_gpus=1,
                slurm_cpus_per_slot=1, slurm_lease_max_cpus=32, slurm_user_jobs=4,
                slurm_max_jobs=10, gpus=[card])
    assert sch.pick_placement(task, [node]) == ("node007", 2)
    assert "4/4 allocated outside lease pool" in sch._explain_node_fit(
        task, dict(node, slurm_total_gpus=4, slurm_alloc_gpus=4, gpus=[]))
    broker = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, broker)
    check = broker["_gpu_memory_fits"]
    req = dict(task, vram_margin_mb=500, min_free_user_threads=256, max_user_thread_fraction=.92)
    first = dict(physical_gpus=[2], gpu_cards=[card])
    assert not check(first, req)
    first["host"] = dict(user_threads=3900, user_thread_limit=4096)
    assert not check(first, req)
    first["host"]["user_threads"] = 292
    assert check(first, req)
    assert check(dict(first, heartbeat={"host": first["host"]}), req)


def test_lease_snapshot_excludes_other_workers_even_when_gpu_is_busy():
    from skill.scheduler_resource.accounting import AggregateVramReconcileDeps, reconcile_aggregate_only_vram

    task = dict(status="running", node="node007", gpu_idx=1, remote_pids=[17], lease_id="step",
                gpu_phase_group="test", current_vram_mb=0, peak_vram_mb=82)
    original = dict(pid=100, pgid=90, ancestors=[90], pcpu=350, rss_mb=1902,
                    gpus=[dict(idx=1, used_mb=9500)])
    worker = dict(pid=20, pgid=17, ancestors=[19, 17], pcpu=32, pss_kb=8192, gpus=[])
    snapshot = dict(received_at=time.time(), processes=[original, worker])
    node = dict(name="node007", alive=True, process_snapshot=snapshot,
                gpus=[dict(idx=1, used_mb=9500)])
    deps = AggregateVramReconcileDeps(is_slurm_managed=lambda t: False)

    from skill.scheduler_slurm_lease.backend import _recover_lease_usage

    assert reconcile_aggregate_only_vram({"tasks": [task]}, [node], deps=deps) == 0
    assert task["current_vram_mb"] == 0 and task["peak_vram_mb"] == 82
    info = dict(state="alive", ram_mb=0, pcpu=0, vram_mb=0)
    assert _recover_lease_usage(task, info, snapshot)
    assert info == dict(state="alive", ram_mb=8, pcpu=32, vram_mb=0)
    worker.update(gpus=[dict(idx=1, used_mb=395), dict(idx=2, used_mb=640)])
    assert not _recover_lease_usage(task, info, snapshot)
    info.update(ram_mb=0, pcpu=0)
    assert not _recover_lease_usage(task, dict(info, state="dead"), snapshot)
    assert _recover_lease_usage(task, info, snapshot) and info["vram_mb"] == 395
    snapshot["received_at"] -= 120
    assert not _recover_lease_usage(task, dict(info, ram_mb=0, pcpu=0, vram_mb=0), snapshot)


@pytest.mark.skipif(os.name == "nt", reason="POSIX ps process tree test")
def test_slurm_ps_snapshot_finds_child_with_separate_columns():
    agent = {"__name__": "test_agent"}
    exec(LEASE_AGENT_SOURCE, agent)
    with subprocess.Popen(["sleep", "5"], start_new_session=True) as child:
        try:
            children, _, _, states, groups = agent["_ps_tree_snapshot"]()
            assert child.pid in children[os.getpid()]
            assert groups[child.pid] == child.pid and states[child.pid]
        finally:
            child.terminate()


def test_existing_agent_missing_columns_uses_fresh_cache_only_for_usage(monkeypatch):
    from types import SimpleNamespace
    from skill.scheduler_slurm_lease import backend

    row = dict(state="alive", alive_pids=[200])
    monkeypatch.setattr(backend, "_invoke_broker",
                        lambda *a, **kw: (True, dict(ok=True, results={"t": row}), ""))
    snapshot = dict(received_at=time.time(), processes=[
        dict(pid=201, pgid=200, ancestors=[200], pcpu=45, rss_mb=234, gpus=[dict(idx=0, used_mb=387)])])
    deps = SimpleNamespace(node_configs={}, run_on=None, running_probe_timeout_s=10,
                           load_probe_cache=lambda **kw: dict(node007=dict(process_snapshot=snapshot)))
    task = dict(id="t", status="running", node="node007", gpu_idx=0, lease_id="existing", remote_pids=[200])
    probe = backend.SlurmLeaseBackend(deps).batch_probe
    assert probe({"tasks": [task]})["t"] == dict(row, vram_mb=387, ram_mb=234, pcpu=45)
    row.update(state="unknown", alive_pids=[])
    assert probe({"tasks": [task]})["t"] == dict(row, vram_mb=0, ram_mb=0, pcpu=0.0)

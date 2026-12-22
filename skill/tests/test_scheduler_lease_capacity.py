from __future__ import annotations

import copy
import io
import json
from types import SimpleNamespace

from skill.scheduler_cpu.batch_plan import cpu_batch_plan
from skill.scheduler_cpu.lease_capacity import debit_lease, lease_fit
from skill.scheduler_slurm_lease.backend import SlurmLeaseProbeDeps, probe_slurm_lease_nodes_batch
from skill.scheduler_slurm_lease.broker_script import LEASE_BROKER_SOURCE


def _sample(tmp_path, *, remaining=48, jobs_left=10, allocations=(48, 48, 48, 48, 48, 48)):
    configs = {}
    rows = {}
    for i, allocated in enumerate(allocations, start=1):
        name = f"node{i:03d}"
        configs[name] = dict(slurm_lease=True, cpu_cores=96, physical_cores=96,
                             reserved_cpu_cores=1, slurm_lease_max_lease_cpus=96,
                             slurm_lease_root=str(tmp_path), slurm_lease_qos="normal" if remaining is None else "research")
        expand = min(192 - allocated, 192 if remaining is None else remaining)
        rows[name] = dict(alive=True, free_slots=expand, expandable_slots=expand,
                          slurm_alloc_cpus=allocated, slurm_idle_cpus=192-allocated)
    def run_on(node, cmd, **kw):
        if ".scripts_version" in cmd:
            return 0, "", ""
        return 0, json.dumps(dict(ok=True, nodes=rows, qos_remaining_cpus=remaining,
                                  user_slurm_jobs=10-jobs_left, max_slurm_jobs=10)), ""
    return probe_slurm_lease_nodes_batch(
        list(configs), deps=SlurmLeaseProbeDeps(node_configs=configs, run_on=run_on, now=lambda: 1.0))


def test_smt_threads_do_not_restore_saturated_physical_cores(tmp_path):
    states = _sample(tmp_path, remaining=None, allocations=(48,58,48,96,48,128))
    assert [n["free_cpu"] for n in states.values()] == [47,37,47,0,47,0]
    plan = cpu_batch_plan(192, list(states), node_states=states)
    assert [r["node"] for r in plan] == ["node001","node002","node003","node005"]
    assert sum(r["items"] for r in plan) == 192
    assert max(r["global_waves"] for r in plan) == 2


def test_one_shared_qos_limits_planning_and_debits_without_mutating_samples(tmp_path):
    states = _sample(tmp_path)
    saved = copy.deepcopy(states)
    plan = cpu_batch_plan(192, list(states), node_states=states)
    assert states == saved
    assert [s["workers"] for s in plan] == [8]*6
    assert all(s["global_waves"] == 4 for s in plan)
    peers = list(states.values())
    debit_lease(peers, peers[0], 32)
    debit_lease(peers, peers[1], 10)
    assert all(lease_fit(n) == 6 for n in peers)


def test_lease_chunk_best_fit_and_job_limit(tmp_path):
    peers = list(_sample(tmp_path, jobs_left=1).values())
    debit_lease(peers, peers[0], 2)
    assert peers[1]["slurm_qos_remaining_cpus"] == 40
    assert lease_fit(peers[1]) == 0 and lease_fit(peers[0]) == 6
    peers[0]["slurm_lease_free_by_job"] = [6, 4]
    assert lease_fit(peers[0]) == 6
    debit_lease(peers, peers[0], 3)
    assert peers[0]["slurm_lease_free_by_job"] == [6, 1]
    assert peers[0]["slurm_qos_remaining_cpus"] == 40


def test_broker_rechecks_physical_slots_before_reusing_idle_allocation(tmp_path, monkeypatch, capsys):
    broker = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, broker)
    req = dict(node="node006", task_key="fresh", reserved_slots=32, physical_worker_limit=95)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(req)))
    broker.update(_query_user_jobs=lambda *a: {},
                  _scan_leases=lambda *a, **kw: [dict(node="node006", healthy=True,
                      active_keys={}, slots_free=32, slurm_state="RUNNING")],
                  _query_slurm_nodes=lambda *a: {"node006": dict(up=True, slurm_alloc_cpus=128)})
    broker["cmd_launch"](SimpleNamespace(lease_root=str(tmp_path), slurm_bin_dir=""))
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert "slurm_lease_capacity:" in result["error"] and "physical_free=0" in result["error"]


def test_full_job_budget_keeps_gpu_lease_slots_without_lending_them_to_cpu(
        sch, tmp_path, monkeypatch, capsys):
    broker = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, broker)
    raw = dict(up=True, state="MIXED", slurm_total_cpus=64, slurm_alloc_cpus=32,
               slurm_idle_cpus=32, slurm_total_gpus=4, slurm_alloc_gpus=4,
               slurm_idle_gpus=0, free_ram_mb=85000, total_ram_mb=190000,
               loadavg=5, cores=64)
    jobs = {str(i): dict(cpus=8, gpus=1, qos="normal") for i in (0, 1)}
    leases = [dict(node="node007", lease_id=f"lease-{i}", slurm_job_id=str(i), healthy=True,
                   slots_total=8, slots_free=slots, slots_used=8-slots,
                   slurm_gpus=1, active_keys={"peer": 8-slots},
                   gpu_cards=[dict(idx=i, used_mb=i*1000, free_mb=11264-i*1000,
                                   total_mb=11264, util_pct=2)])
              for i, slots in enumerate((2, 5))]
    broker.update(_query_user_jobs=lambda *a: jobs,
                  _scan_leases=lambda *a, **kw: leases,
                  _query_slurm_nodes=lambda *a: {"node007": raw})
    broker["cmd_probe"](SimpleNamespace(slurm_bin_dir="", lease_root=str(tmp_path), nodes=["node007"],
                                        qos="normal", max_jobs=2, max_total_cpus=16, cpus_per_slot=1))
    reply = capsys.readouterr().out
    row = json.loads(reply)["nodes"]["node007"]
    assert row["free_slots"] == 7 and row["expandable_slots"] == 0

    cfg = dict(slurm_lease=True, slurm_lease_root=str(tmp_path), slurm_lease_qos="normal",
               cpu_cores=32, physical_cores=32, slurm_lease_gpus_enabled=True,
               max_tasks_per_gpu=2, allow_gpu_over_one_third=True)
    monkeypatch.setattr(sch, "NODES", {"node007": cfg})
    deps = SlurmLeaseProbeDeps(node_configs=sch.NODES, run_on=lambda *a, **kw: (0, reply, ""))
    node = probe_slurm_lease_nodes_batch(["node007"], deps=deps)["node007"]
    task = dict(id="pack", project="unit", status="queued", cpu_cores=3, ram_mb=8000,
                est_vram_mb=1200, allowed_nodes=["node007"])
    assert node["free_cpu"] == 7 and lease_fit(node) == 0 and lease_fit(node, gpu_task=True) == 5
    assert sch.pick_placement(task, [node]) == ("node007", 1)
    assert sch.pick_placement(dict(task, require_gpu_idx=0), [node]) is None
    node["gpus"][1]["lease_task_count"] = 2
    assert sch.pick_placement(task, [node]) is None
    node["gpus"][1]["lease_task_count"] = 1
    sch._debit_node_resources_for_launch([node], dict(task, node="node007", gpu_idx=1))
    assert node["slurm_user_jobs"] == 2 and node["slurm_lease_free_by_job"] == []
    assert node["slurm_gpu_lease_free_by_job"] == [2, 2] and node["free_cpu"] == 4
    assert sch.pick_placement(task, [node]) is None


def test_gpu_expansion_and_reuse_are_not_cpu_lease_debits(sch, tmp_path, monkeypatch):
    node = _sample(tmp_path, remaining=24, jobs_left=1, allocations=(24,))["node001"]
    monkeypatch.setattr(sch, "NODES", {"node001": dict(cpu_cores=96, max_tasks_per_gpu=4,
                                                       allow_gpu_over_one_third=True)})
    card = dict(idx=1, used_mb=1280, total_mb=11264, free_mb=9984, util_pct=10,
                lease_slots_free=4, lease_task_count=1, lease_id="warm")
    fresh = dict(idx=2, used_mb=0, total_mb=11264, free_mb=11264, util_pct=0,
                 slurm_lease_expandable=True)
    node.update(slurm_gpu_lease_free_by_job=[4], slurm_lease_free_by_job=[7],
                slurm_expandable_gpus=1, slurm_gpu_lease_cpus=12, slurm_qos_remaining_gpus=1,
                gpus=[fresh, card], free_ram_mb=100000, total_ram_mb=190000)
    task = dict(id="gpu", project="unit", status="queued", cpu_cores=3,
                ram_mb=4000, est_vram_mb=1500, allowed_nodes=["node001"])
    assert sch.pick_placement(task, [node]) == ("node001", 1)
    sch._debit_node_resources_for_launch([node], dict(task, node="node001", gpu_idx=1))
    assert node["slurm_user_jobs"] == 9 and node["slurm_qos_remaining_cpus"] == 24
    assert sch.pick_placement(task, [node]) == ("node001", 2)
    # The synchronous backend reports the physical card Slurm actually allocated.
    sch._debit_node_resources_for_launch([node], dict(task, node="node001", gpu_idx=3))
    assert fresh["idx"] == 3 and fresh["slurm_lease_pending"] is True
    assert node["slurm_user_jobs"] == 10 and node["slurm_qos_remaining_cpus"] == 12
    assert node["slurm_qos_remaining_gpus"] == 0 and node["slurm_expandable_gpus"] == 0
    assert node["slurm_lease_free_by_job"] == [7] and lease_fit(node) == 7
    assert lease_fit(node, gpu_task=True) == 1 and sch.pick_placement(task, [node]) is None


def test_broker_declines_stale_or_unverified_card_without_switching_jobs(tmp_path, monkeypatch, capsys):
    broker = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, broker)
    req = dict(node="node007", task_key="fresh", target_gpu_idx=2, target_lease_id="chosen",
               need_gpus=1, reserved_slots=3, max_tasks_per_gpu=2,
               est_vram_mb=2400, vram_margin_mb=500, gpu_util_limit=85)
    card = dict(idx=2, free_mb=3000, used_mb=8264, util_pct=10)
    lease = dict(node="node007", lease_id="chosen", healthy=True, slurm_gpus=1,
                 active_keys={"peer": 3}, slots_free=5, physical_gpus=[2], gpu_cards=[card])
    other = dict(lease, lease_id="other", active_keys={}, physical_gpus=[1],
                 gpu_cards=[dict(card, idx=1)])
    assert broker["_gpu_memory_fits"](lease, req)
    for change in (dict(slots_free=2), dict(active_keys={"a": 3, "b": 3}),
                   dict(gpu_monitor_only=True), dict(gpu_cards=[]), dict(pending_vram_mb=300),
                   dict(gpu_cards=[dict(card, util_pct=90)]), dict(gpu_cards=[dict(card, free_mb=2800)])):
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(req)))
        broker.update(_query_user_jobs=lambda *a: {},
                      _scan_leases=lambda *a, **kw: [dict(lease, **change), other])
        broker["cmd_launch"](SimpleNamespace(lease_root=str(tmp_path), slurm_bin_dir=""))
        result = json.loads(capsys.readouterr().out)
        assert result["ok"] is False and result["error"].startswith("slurm_lease_capacity:")

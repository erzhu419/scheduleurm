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


def test_shadow_host_load_caps_slurm_lease_free_cpu_placement_and_batch_plan(sch, tmp_path, monkeypatch):
    configs = {
        "node001": dict(slurm_lease=True, cpu_cores=96, physical_cores=96, reserved_cpu_cores=1,
                        slurm_lease_max_lease_cpus=96, slurm_lease_root=str(tmp_path), slurm_lease_qos="normal"),
        "node004": dict(slurm_lease=True, cpu_cores=96, physical_cores=96, reserved_cpu_cores=1,
                        slurm_lease_max_lease_cpus=96, slurm_lease_root=str(tmp_path), slurm_lease_qos="normal"),
        "node007": dict(slurm_lease=True, cpu_cores=32, physical_cores=32, reserved_cpu_cores=0,
                        slurm_lease_max_lease_cpus=32, slurm_lease_root=str(tmp_path), slurm_lease_qos="normal",
                        slurm_lease_gpus_enabled=True, slurm_lease_gpu_vram_mb=11264),
    }
    rows = {
        "node001": dict(alive=True, free_slots=144, expandable_slots=144,
                        slurm_total_cpus=192, slurm_alloc_cpus=48, slurm_idle_cpus=144,
                        free_ram_mb=120000, total_ram_mb=192000, loadavg=78.14),
        "node004": dict(alive=True, free_slots=192, expandable_slots=192,
                        slurm_total_cpus=192, slurm_alloc_cpus=0, slurm_idle_cpus=192,
                        free_ram_mb=120000, total_ram_mb=192000, loadavg=29.30),
        "node007": dict(alive=True, free_slots=48, expandable_slots=48,
                        slurm_total_cpus=64, slurm_alloc_cpus=16, slurm_idle_cpus=48,
                        slurm_total_gpus=4, slurm_alloc_gpus=2, slurm_idle_gpus=2, expandable_gpus=2,
                        free_ram_mb=120000, total_ram_mb=192000, loadavg=32.74),
    }

    def run_on(node, cmd, **kw):
        if ".scripts_version" in cmd:
            return 0, "", ""
        return 0, json.dumps(dict(ok=True, nodes=rows, qos="normal", qos_remaining_cpus=None,
                                  user_slurm_jobs=2, max_slurm_jobs=0)), ""

    states = probe_slurm_lease_nodes_batch(
        list(configs), deps=SlurmLeaseProbeDeps(node_configs=configs, run_on=run_on, now=lambda: 100.0)
    )
    assert states["node001"]["free_cpu"] == 17
    assert states["node001"]["slurm_lease_expandable_slots"] == 17
    assert states["node001"]["slurm_load_capped_cpu"] is True
    assert states["node004"]["free_cpu"] == 66
    assert states["node004"]["slurm_lease_expandable_slots"] == 66
    assert states["node004"]["slurm_load_capped_cpu"] is True
    assert states["node007"]["free_cpu"] == 0
    assert states["node007"]["slurm_lease_expandable_slots"] == 0
    assert states["node007"]["slurm_expandable_gpus"] == 0
    assert states["node007"]["gpus"] == []
    assert states["node007"]["slurm_load_capped_cpu"] is True

    monkeypatch.setattr(sch, "NODES", configs)
    cpu_task = dict(id="c1", project="unit", status="queued", cpu_cores=4, ram_mb=4000,
                    est_vram_mb=0, allowed_nodes=["node007"])
    assert sch.pick_placement(cpu_task, [states["node007"]]) is None
    why = sch._explain_node_fit(cpu_task, states["node007"])
    assert "free 0/32" in why and "load=32.7" in why and "slurm_alloc=16" in why

    # Batch planning must exclude load-saturated node007 and size shards from true free cores.
    plan = cpu_batch_plan(83, ["node001", "node004", "node007"], node_states=states)
    by_node = {row["node"]: row["workers"] for row in plan}
    assert by_node == {"node001": 17, "node004": 66}


def test_shadow_load_ranking_and_qos_contenders_ignore_saturated_nodes(sch, tmp_path, monkeypatch):
    configs = {
        "node001": dict(slurm_lease=True, cpu_cores=96, physical_cores=96, reserved_cpu_cores=1,
                        slurm_lease_max_lease_cpus=96, slurm_lease_root=str(tmp_path), slurm_lease_qos="research"),
        "node002": dict(slurm_lease=True, cpu_cores=96, physical_cores=96, reserved_cpu_cores=1,
                        slurm_lease_max_lease_cpus=96, slurm_lease_root=str(tmp_path), slurm_lease_qos="research"),
        "node006": dict(slurm_lease=True, cpu_cores=96, physical_cores=96, reserved_cpu_cores=1,
                        slurm_lease_max_lease_cpus=96, slurm_lease_root=str(tmp_path), slurm_lease_qos="research"),
    }
    rows = {
        "node001": dict(alive=True, free_slots=48, expandable_slots=48, slurm_alloc_cpus=10,
                        slurm_idle_cpus=182, free_ram_mb=120000, total_ram_mb=192000, loadavg=10.0),
        "node002": dict(alive=True, free_slots=48, expandable_slots=48, slurm_alloc_cpus=0,
                        slurm_idle_cpus=192, free_ram_mb=120000, total_ram_mb=192000, loadavg=60.0),
        "node006": dict(alive=True, free_slots=48, expandable_slots=48, slurm_alloc_cpus=144,
                        slurm_idle_cpus=48, free_ram_mb=120000, total_ram_mb=192000, loadavg=144.8),
    }

    def run_on(node, cmd, **kw):
        if ".scripts_version" in cmd:
            return 0, "", ""
        return 0, json.dumps(dict(ok=True, nodes=rows, qos="research", qos_remaining_cpus=48,
                                  user_slurm_jobs=0, max_slurm_jobs=10)), ""

    states = probe_slurm_lease_nodes_batch(
        list(configs), deps=SlurmLeaseProbeDeps(node_configs=configs, run_on=run_on, now=lambda: 100.0)
    )
    assert states["node001"]["free_cpu"] == 48
    assert states["node002"]["free_cpu"] == 35
    assert states["node006"]["free_cpu"] == 0
    assert states["node006"]["slurm_lease_expandable_slots"] == 0

    monkeypatch.setattr(sch, "NODES", configs)
    task = dict(id="c2", project="unit", status="queued", cpu_cores=4, ram_mb=4000,
                est_vram_mb=0, allowed_nodes=["node001", "node002", "node006"])
    assert sch.pick_placement(task, list(states.values())) == ("node001", None)

    plan = cpu_batch_plan(48, ["node001", "node002", "node006"], node_states=states)
    assert {row["node"]: row["workers"] for row in plan} == {"node001": 24, "node002": 24}


def test_cpu_cores_only_slurm_lease_node_respects_loadavg_and_reserved(tmp_path):
    configs = {
        "hpc1": dict(slurm_lease=True, cpu_cores=32, reserved_cpu_cores=2,
                     slurm_lease_root=str(tmp_path), slurm_lease_qos="normal"),
    }
    rows = {
        "hpc1": dict(alive=True, free_slots=32, expandable_slots=32, slurm_alloc_cpus=0,
                     slurm_idle_cpus=32, free_ram_mb=64000, total_ram_mb=64000, loadavg=20.4),
    }

    def run_on(node, cmd, **kw):
        if ".scripts_version" in cmd:
            return 0, "", ""
        return 0, json.dumps(dict(ok=True, nodes=rows, qos="normal", qos_remaining_cpus=None,
                                  user_slurm_jobs=0, max_slurm_jobs=0)), ""

    states = probe_slurm_lease_nodes_batch(
        ["hpc1"], deps=SlurmLeaseProbeDeps(node_configs=configs, run_on=run_on, now=lambda: 100.0)
    )
    assert states["hpc1"]["free_cpu"] == 10
    assert states["hpc1"]["slurm_lease_expandable_slots"] == 10
    assert states["hpc1"]["slurm_load_capped_cpu"] is True


def test_broker_rechecks_host_loadavg_and_pending_startup_without_double_counting_batch(
        tmp_path, monkeypatch, capsys):
    broker = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, broker)

    req = dict(node="node007", task_key="fresh", reserved_slots=4, physical_worker_limit=32)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(req)))
    broker.update(_query_user_jobs=lambda *a: {},
                  _scan_leases=lambda *a, **kw: [],
                  _query_slurm_nodes=lambda *a: {"node007": dict(up=True, slurm_alloc_cpus=16, loadavg=32.7)})
    broker["cmd_launch"](SimpleNamespace(lease_root=str(tmp_path), slurm_bin_dir=""))
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert "physical_free=0" in result["error"] and "load=32.7" in result["error"]

    req2 = dict(node="node004", task_key="second", reserved_slots=40, physical_worker_limit=95)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(req2)))
    starting = dict(node="node004", healthy=False, starting=True, slurm_state="PENDING",
                    slots_used=40, slots_free=0, active_keys={"first": 40}, reservations={})
    broker.update(_scan_leases=lambda *a, **kw: [starting],
                  _query_slurm_nodes=lambda *a: {"node004": dict(up=True, slurm_alloc_cpus=0, loadavg=29.3)})
    broker["cmd_launch"](SimpleNamespace(lease_root=str(tmp_path), slurm_bin_dir=""))
    result2 = json.loads(capsys.readouterr().out)
    assert result2["ok"] is False
    assert "physical_free=26" in result2["error"]

    now = 1000.0
    step_lease = dict(
        node="node007", healthy=True, starting=False, slurm_state="RUNNING",
        slots_used=4, slots_free=2,
        active_keys={"35_9.batch": 4},
        heartbeat={"ts": now, "host": {"loadavg": 4.0}, "tasks": {"35_9.batch": {"external": True, "alive": True}}},
        reservations={"35_9.batch": {"task_id": "35_9.batch", "reserved_at": now - 1.0, "reserved_slots": 4}},
    )
    assert broker["_load_pending_cpus"]([step_lease], now, 1) == 0.0
    child_lease = dict(
        node="node004", healthy=True, starting=False, slurm_state="RUNNING",
        slots_used=40, slots_free=0,
        active_keys={"client:t1": 40},
        heartbeat={"ts": now, "host": {"loadavg": 29.0}, "tasks": {"client:t1": {"alive": True}}},
        reservations={"client:t1": {"task_id": "t1", "reserved_at": now - 10.0, "reserved_slots": 40}},
    )
    pending = broker["_load_pending_cpus"]([child_lease], now, 1)
    assert 33.0 <= pending <= 35.0
    child_lease["reservations"]["client:t1"]["reserved_at"] = now - 200.0
    assert broker["_load_pending_cpus"]([child_lease], now, 1) == 0.0


def test_slurm_19_05_cold_start_freemem_defers_to_broker_memavailable_and_caches(
        tmp_path, sch, monkeypatch, capsys):
    broker = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, broker)

    assert broker["_slurm_freemem_excludes_cache"]("19.05.7") is True
    assert broker["_slurm_freemem_excludes_cache"]("20.02.6") is True
    assert broker["_slurm_freemem_excludes_cache"]("20.11.0") is False
    assert broker["_slurm_freemem_excludes_cache"]("23.11.4") is False
    assert broker["_slurm_freemem_excludes_cache"]("") is False

    broker.update(
        _query_user_jobs=lambda *a: {},
        _scan_leases=lambda *a, **kw: [],
        _query_slurm_nodes=lambda *a: {
            "node004": dict(
                name="node004", state="IDLE", up=True,
                slurm_version="19.05.7", slurm_freemem_excludes_cache=True,
                slurm_total_cpus=192, slurm_alloc_cpus=0, slurm_idle_cpus=192,
                slurm_total_gpus=0, slurm_alloc_gpus=0, slurm_idle_gpus=0,
                loadavg=29.0, total_ram_mb=192793, free_ram_mb=3328,
            ),
            "node_new": dict(
                name="node_new", state="IDLE", up=True,
                slurm_version="22.05.9", slurm_freemem_excludes_cache=False,
                slurm_total_cpus=192, slurm_alloc_cpus=0, slurm_idle_cpus=192,
                slurm_total_gpus=0, slurm_alloc_gpus=0, slurm_idle_gpus=0,
                loadavg=10.0, total_ram_mb=192793, free_ram_mb=3328,
            ),
        },
    )
    broker["cmd_probe"](SimpleNamespace(
        lease_root=str(tmp_path), slurm_bin_dir="", nodes=["node004", "node_new"],
        qos="normal", max_total_cpus=0, max_total_gpus=0, max_jobs=0,
        cpus_per_slot=1, gpu_vram_mb=0, batch_steps=False,
    ))
    probed = json.loads(capsys.readouterr().out)["nodes"]
    assert probed["node004"]["free_ram_source"] == "slurm_freemem"
    assert probed["node004"]["slurm_freemem_excludes_cache"] is True
    assert probed["node_new"]["slurm_freemem_excludes_cache"] is False

    configs = {
        "node004": dict(slurm_lease=True, cpu_cores=96, physical_cores=96, reserved_cpu_cores=1,
                        max_vram_per_task=0, ram_headroom_frac=0.10, slurm_lease_root=str(tmp_path)),
        "node_new": dict(slurm_lease=True, cpu_cores=96, physical_cores=96, reserved_cpu_cores=1,
                         max_vram_per_task=0, ram_headroom_frac=0.10, slurm_lease_root=str(tmp_path)),
        "gpu_b": dict(host="gpu_b", cpu_cores=12, max_vram_per_task=None,
                      capabilities=["cpu", "cuda"], ram_headroom_frac=0.10),
    }

    def run_on(node, cmd, **kw):
        if ".scripts_version" in cmd:
            return 0, "", ""
        return 0, json.dumps(dict(ok=True, nodes=probed, qos="normal", qos_remaining_cpus=None,
                                  user_slurm_jobs=0, max_slurm_jobs=0)), ""

    states = probe_slurm_lease_nodes_batch(
        ["node004", "node_new"],
        deps=SlurmLeaseProbeDeps(node_configs=configs, run_on=run_on, now=lambda: 100.0),
    )
    monkeypatch.setattr(sch, "NODES", configs)
    small_task = dict(id="t1", project="unit", status="queued", cpu_cores=4, ram_mb=1024, est_vram_mb=0)
    huge_task = dict(id="t2", project="unit", status="queued", cpu_cores=4, ram_mb=180000, est_vram_mb=0)
    gpu_node = dict(name="gpu_b", alive=True, free_cpu=12, total_cpu=12,
                    free_ram_mb=400000, total_ram_mb=515000, running_count=0,
                    gpus=[dict(idx=0, used_mb=0, free_mb=12000, total_mb=12288, util_pct=0)])

    assert sch._node_resources_ok(small_task, states["node004"], configs["node004"])[0] is True
    assert sch._node_resources_ok(small_task, states["node_new"], configs["node_new"])[0] is False
    assert sch._node_resources_ok(huge_task, states["node004"], configs["node004"])[0] is False
    assert sch.pick_placement(small_task, [states["node004"], gpu_node]) == ("node004", None)
    assert "MemAvailable verified on lease launch" in sch._explain_node_fit(small_task, states["node004"])

    lease_dir = tmp_path / "leases" / "lease-ram-1"
    lease_dir.mkdir(parents=True)
    (lease_dir / "heartbeat.json").write_text(json.dumps({
        "ts": 1000.0,
        "host": {"free_ram_mb": 26070, "total_ram_mb": 192793, "loadavg": 29.0},
    }))
    healthy_lease = dict(
        lease_id="lease-ram-1", lease_dir=str(lease_dir), node="node004",
        slurm_job_id="777", slurm_state="RUNNING", slurm_gpus=0,
        healthy=True, starting=False, created_at=900.0,
        slots_total=16, slots_used=0, slots_free=16, active_keys={}, reservations={},
    )
    broker.update(_scan_leases=lambda *a, **kw: [healthy_lease])
    req_too_big = dict(
        node="node004", task_key="k-big", reserved_slots=4,
        needed_ram_mb=12000, ram_headroom_mb=19279,
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(req_too_big)))
    broker["cmd_launch"](SimpleNamespace(lease_root=str(tmp_path), slurm_bin_dir=""))
    resp_big = json.loads(capsys.readouterr().out)
    assert resp_big["ok"] is False
    assert "slurm_lease_capacity: ram on node004 insufficient" in resp_big["error"]
    assert "MemAvailable=26070MB" in resp_big["error"]
    assert "k-big" not in json.loads((lease_dir / "tasks.json").read_text())

    broker.update(_scan_leases=lambda *a, **kw: [])
    broker["cmd_probe"](SimpleNamespace(
        lease_root=str(tmp_path), slurm_bin_dir="", nodes=["node004"],
        qos="normal", max_total_cpus=0, max_total_gpus=0, max_jobs=0,
        cpus_per_slot=1, gpu_vram_mb=0, batch_steps=False,
    ))
    probed_cached = json.loads(capsys.readouterr().out)["nodes"]["node004"]
    assert probed_cached["free_ram_mb"] == 26070
    assert probed_cached["free_ram_source"] == "cached_mem_available"

    cached_state = dict(states["node004"], free_ram_mb=26070, free_ram_source="cached_mem_available")
    assert sch._node_resources_ok(small_task, cached_state, configs["node004"])[0] is True
    assert sch._node_resources_ok(dict(small_task, ram_mb=12000), cached_state, configs["node004"])[0] is False


def test_post_dispatch_ram_eviction_ignores_cold_slurm_freemem_only():
    from skill.scheduler_placement_engine import post_dispatch_thresholds as pdt

    evictions = []
    deps = pdt.PostDispatchThresholdDeps(
        node_configs={"node004": {"ram_headroom_frac": 0.10}},
        default_cpu_cores=1,
        gpu_evict_stable_progress_min_age_s=60,
        gpu_evict_rollback_max_age_s=300,
        local_gpu_host_cpu_evict_pct=95,
        effective_elapsed_s=lambda t: 10.0,
        task_has_progress_evidence=lambda t: False,
        task_progress_ratio=lambda t: None,
        task_ram_pressure_mb=lambda t: int(t.get("current_ram_mb") or 0),
        is_slurm_managed=lambda t: False,
        task_evict_loss_protected=lambda t: False,
        ckpt_task_evict_protected=lambda t: False,
        task_ignores_one_third_pack_rule=lambda t, info: True,
        local_cpu_pressure_high=lambda n, pct: (False, ""),
        gpu_freeze_line_mb=lambda total: total,
        gpu_threshold_snapshot=lambda g: {},
        summarize_task_for_resource_log=lambda t: {"id": t["id"]},
        node_ram_snapshot=lambda n: {"free_mb": n["free_ram_mb"], "headroom_mb": 19279,
                                     "eviction_headroom_mb": 19279, "headroom_grace_mb": 0,
                                     "below_eviction_headroom": n["free_ram_mb"] < 19279},
        format_mem_gb=lambda mb: f"{mb}MB",
        evict_to_queue=lambda victim, state, reason, kind: evictions.append(victim["id"]),
        notify=lambda *a, **kw: None,
        now=lambda: 1000.0,
    )
    state = {"tasks": [
        {"id": "a", "status": "running", "node": "node004", "started_at": 900.0, "current_ram_mb": 2000},
        {"id": "b", "status": "running", "node": "node004", "started_at": 900.0, "current_ram_mb": 4000},
    ]}
    cold_node = {
        "name": "node004", "alive": True, "gpus": [],
        "free_ram_mb": 3328, "total_ram_mb": 192793,
        "slurm_lease_active": True, "slurm_freemem_excludes_cache": True,
        "free_ram_source": "slurm_freemem",
    }
    pdt.enforce_post_dispatch_thresholds(state, [cold_node], deps=deps)
    assert evictions == []

    verified_low = dict(cold_node, free_ram_source="heartbeat_mem_available")
    pdt.enforce_post_dispatch_thresholds(state, [verified_low], deps=deps)
    assert evictions == ["b"]

from __future__ import annotations

import copy
import json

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
    import io
    from types import SimpleNamespace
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

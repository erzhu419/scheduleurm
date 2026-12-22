"""Opt-in GPU lease CPU requests must agree before and after dispatch."""

import pytest

from skill.scheduler_cpu.lease_capacity import gpu_lease_slots


def _task(**fields):
    return dict(dict(id="worker", project="unit", status="queued", cpu_cores=6,
                     cpu_declared_cores=6, gpu_step_cpu_cores=2, ram_mb=8000,
                     est_vram_mb=1400, allowed_nodes=["node007"]), **fields)


def _card(idx, *, slots=2, **fields):
    return dict(dict(idx=idx, util_pct=8, total_mb=11264, used_mb=2300, free_mb=8964,
                     lease_slots_free=slots, lease_task_count=1, lease_id=f"job-{idx}"),
                **fields)


def _node(*cards):
    return dict(name="node007", alive=True, free_cpu=8, total_cpu=32, cpu_slot_reserved=12,
                cpu_slot_free=20, user_threads=512, user_thread_limit=4096, total_ram_mb=192793,
                free_ram_mb=85000, slurm_lease_active=True, slurm_lease_free_by_job=[],
                slurm_gpu_lease_free_by_job=[card["lease_slots_free"] for card in cards],
                slurm_lease_expandable_slots=0, slurm_expandable_gpus=0,
                slurm_cpus_per_slot=1, slurm_lease_max_cpus=32, slurm_user_jobs=4,
                slurm_max_jobs=10, slurm_lease_pool="pool", gpus=list(cards))


@pytest.mark.parametrize("value,expected", [
    (None, 6), (0, 6), (-1, 6), (True, 6), (1.5, 6), ("2.5", 6), ("2", 2), (8, 6), (1, 1),
])
def test_elastic_slot_limit_is_positive_and_optional(value, expected):
    task = _task(cpu_cores=4, gpu_step_cpu_cores=value)
    assert gpu_lease_slots(task) == expected
    assert task["cpu_cores"] == 4
    assert gpu_lease_slots({}, default_cpu_cores=3) == 3


def test_gpu_lease_gate_reason_and_wave_debit_agree(sch):
    node = _node(_card(0), _card(3, slots=1))
    task = _task()
    ordinary = dict(task)
    ordinary.pop("gpu_step_cpu_cores")
    assert sch.pick_placement(ordinary, [node]) is None
    reason = sch._explain_node_fit(ordinary, node)
    assert "cpu: need 6, free 2/32" in reason and "GPU0=2 GPU3=1" in reason
    pinned = dict(task, require_gpu_idx=3)
    assert sch.pick_placement(pinned, [node]) is None
    assert "GPU3(lease slots 1<2)" in sch._explain_node_fit(pinned, node)
    assert sch.pick_placement(task, [node]) == ("node007", 0)
    assert "GPU0(free=8964MB, lease_cpu=2)" in sch._explain_node_fit(task, node)
    sch._debit_node_resources_for_launch([node], dict(task, node="node007", gpu_idx=0))
    assert node["slurm_gpu_lease_free_by_job"] == [0, 1]
    assert node["free_cpu"] == 6 and node["cpu_slot_reserved"] == 14 and node["cpu_slot_free"] == 18
    assert sch.pick_placement(task, [node]) is None
    assert task["cpu_cores"] == 6


def test_new_gpu_lease_checks_step_cpu_against_expansion_limit(sch):
    node = _node()
    node.update(gpus=[dict(idx=3, used_mb=0, free_mb=11264, total_mb=11264,
                           util_pct=0, slurm_lease_expandable=True)],
                slurm_lease_expandable_slots=2, slurm_expandable_gpus=1, free_cpu=2)
    assert sch.pick_placement(_task(gpu_step_cpu_cores=None), [node]) is None
    assert sch.pick_placement(_task(), [node]) == ("node007", 3)
    sch._debit_node_resources_for_launch([node], _task(node="node007", gpu_idx=3))
    assert node["free_cpu"] == 0 and node["slurm_lease_expandable_slots"] == 0
    assert node["gpus"][0]["slurm_lease_pending"]


def test_guarded_peers_rank_by_effective_free_and_util_on_every_card(sch):
    task = _task(est_vram_mb=10500, gpu_phase_group="guarded", gpu_phase_peer_mb=600)
    cards = [_card(idx, used_mb=10754, free_mb=510, observed_free_mb=free,
                   observed_used_mb=11264 - free, util_pct=util, lease_phase_group="guarded",
                   lease_phase_peak_mb=10500, lease_phase_peer_mb=600)
             for idx, (free, util) in enumerate([(7500, 1), (10200, 12), (9000, 3), (10200, 4)])]
    node = _node(*cards)
    assert sch.pick_placement(task, [node]) == ("node007", 3)
    assert "GPU3(free=10200MB, lease_cpu=2)" in sch._explain_node_fit(task, node)
    cards[3]["util_pct"] = 100
    assert sch.pick_placement(task, [node]) == ("node007", 1)
    cards[3].update(util_pct=1, observed_free_mb=1000)
    assert sch.pick_placement(task, [node]) == ("node007", 1)
    assert sch.pick_placement(dict(task, require_gpu_idx=3), [node]) is None


def test_running_accounting_uses_actual_cpuset_only_for_leased_gpu_tasks(sch):
    running = _task(node="node007", status="running", gpu_idx=0, lease_id="job-0")
    launched = dict(running, status="launching", gpu_idx=3, lease_reserved_slots=3)
    node = _node(_card(0), _card(3))
    sch._apply_cpu_slot_accounting_to_nodes({"tasks": [running, launched]}, [node])
    assert node["cpu_slot_reserved"] == 5
    assert sch._reserved_cpu_slots_for_task(dict(running, lease_id="", node="gpu_a")) == 6
    assert sch._reserved_cpu_slots_for_task(dict(launched, lease_id="", node="gpu_a")) == 6
    assert sch._reserved_cpu_slots_for_task(dict(running, gpu_idx=None, est_vram_mb=0)) == 6
    assert sch._reserved_cpu_slots_for_task(dict(launched, status="queued")) == 6
    assert running["cpu_cores"] == launched["cpu_cores"] == 6


def test_ordinary_hosts_and_cpu_only_lease_keep_original_request(sch):
    node = _node(_card(3))
    node["slurm_lease_free_by_job"] = [2]
    assert gpu_lease_slots(_task(est_vram_mb=0)) == 6
    assert gpu_lease_slots(_task(cpu_fallback_selected=True)) == 6
    assert sch.pick_placement(_task(est_vram_mb=0), [node]) is None
    node.update(slurm_lease_active=False, free_cpu=2)
    assert sch.pick_placement(_task(), [node]) is None
    node["free_cpu"] = 10
    sch._debit_node_resources_for_launch([node], _task(node="node007", gpu_idx=3))
    assert node["free_cpu"] == 4

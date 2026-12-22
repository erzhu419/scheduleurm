"""Check the local half of demand-driven Slurm GPU step dispatch."""
import pytest

from skill.scheduler_cpu.lease_capacity import gpu_admission_budget, gpu_task_count
from skill.scheduler_slurm_lease import backend
from skill.scheduler_slurm_lease.batch_offer import add_batch_offers


def _parent(idx, profile=None):
    return dict(job_id=str(500 + idx), slurm_job_id=f"409_{33 - idx}", gpu_idx=idx,
                slots=2, node="node007", profile=profile or {})


def _card(idx):
    return dict(idx=idx, total_mb=11264, used_mb=2300, free_mb=8710, util_pct=6)


def _sample():
    return dict(monitor_gpus=[_card(i) for i in range(4)],
                process_snapshot={"received_at": 900, "gpu_util_10s": {}})


def _task(**kwargs):
    return dict(dict(id="next", project="unrelated", cmd="python train.py", cwd="/work",
                     est_vram_mb=2500, cpu_cores=2, ram_mb=8000, status="queued",
                     allowed_nodes=["node007"]), **kwargs)


def _node007_lease_cfg(sch, **overrides):
    cfg = dict(
        sch.NODES["node007"],
        slurm_lease=True,
        slurm_lease_node="node007",
        slurm_lease_partition="gpu",
        slurm_lease_qos="normal",
        slurm_lease_gpus_enabled=True,
        slurm_lease_batch_steps=True,
        slurm_lease_gpu_monitor_only=False,
    )
    cfg.update(overrides)
    return cfg


def _probe(sch, monkeypatch, parents, sample, **info):
    nodes = {"node007": _node007_lease_cfg(sch, **info)}
    monkeypatch.setitem(sch.NODES, "node007", nodes["node007"])
    row = dict(alive=True, slurm_total_cpus=64, slurm_alloc_cpus=32, slurm_total_gpus=4,
               slurm_alloc_gpus=4, total_ram_mb=192000, free_ram_mb=154000,
               free_slots=0, expandable_slots=0, batch_parents=parents)

    def invoke(node, root, bin_dir, args, **kwargs):
        assert ("--batch-steps" in args) == (nodes[node]["slurm_lease_batch_steps"]
                                               and not nodes[node]["slurm_lease_gpu_monitor_only"])
        return True, {"ok": True, "nodes": {node: row}}, ""

    monkeypatch.setattr(backend, "_invoke_broker", invoke)
    deps = backend.SlurmLeaseProbeDeps(nodes, lambda: None, lambda: 930,
                                      lambda max_age_s: {"node007": sample})
    return backend.probe_slurm_lease_nodes_batch(["node007"], deps=deps)["node007"]


@pytest.mark.parametrize("idx", range(4))
def test_every_physical_gpu_accepts_ordinary_work_and_rejects_stale_offer(sch, monkeypatch, idx):
    parents = [_parent(i) for i in range(4)]
    sample = _sample()
    sample["process_snapshot"]["gpu_util_10s"] = {str(i): 87 for i in range(4) if i != idx}
    node = _probe(sch, monkeypatch, parents, sample)
    assert node["free_cpu"] == 8 and node["slurm_gpu_lease_free_by_job"] == [2] * 4
    assert not node["slurm_lease_free_by_job"] and not node["slurm_gpu_lease_count"]
    assert sch.pick_placement(_task(), [node]) == ("node007", idx)
    assert sch.pick_placement(_task(est_vram_mb=8211), [node]) is None
    assert sch.pick_placement(_task(cpu_cores=3), [node]) is None
    card = node["gpus"][idx]
    assert card["batch_parent"] == parents[idx]
    card["running_task_count"] = 1
    assert gpu_task_count(card) == 2
    assert sch.pick_placement(_task(), [node]) is None
    assert "waiting for new GPU step heartbeat" in sch._explain_node_fit(_task(), node)


@pytest.mark.parametrize("reason", ["stale", "missing", "unknown", "idle", "ambiguous", "occupied"])
def test_uncertain_or_already_accounted_batch_never_publishes_capacity(reason):
    row = {"batch_parents": [_parent(3)]}
    sample = _sample()
    if reason == "stale":
        sample["process_snapshot"]["received_at"] = 860
    if reason == "missing":
        sample.pop("monitor_gpus")
    if reason == "unknown":
        sample["monitor_gpus"][3]["util_pct"] = None
    if reason == "idle":
        sample["monitor_gpus"][3]["used_mb"] = 0
    if reason == "ambiguous":
        row["batch_parents"] *= 2
    if reason == "occupied":
        row["lease_gpu_cards"] = [_card(3)]
    assert add_batch_offers(row, sample, 930) is row


def test_opt_out_and_monitor_only_never_make_offers(sch, monkeypatch):
    for flags in (dict(slurm_lease_batch_steps=False), dict(slurm_lease_gpu_monitor_only=True)):
        assert not _probe(sch, monkeypatch, [_parent(0)], _sample(), **flags)["gpus"]


def test_reserved_peaks_cannot_be_double_spent():
    card = dict(_card(1), lease_id="live", reserved_peak_mb=9200)
    assert gpu_admission_budget(_task(), card) == (2500, 2064)
    assert gpu_admission_budget(_task(), dict(card, free_mb=1400)) == (2500, 1400)
    assert gpu_task_count(dict(card, lease_task_count=2, slurm_step_id=0, running_task_count=1)) == 2


def test_guarded_offer_handoff_to_backend_and_step_zero(sch, monkeypatch):
    profile = dict(group="test-group", peak_mb=10500, peer_mb=600)
    parent = _parent(3, profile)
    sample = _sample()
    sample["monitor_gpus"][3].update(used_mb=0, util_pct=85)
    node = _probe(sch, monkeypatch, [parent], sample)
    task = _task(gpu_phase_group=profile["group"], gpu_phase_peer_mb=600,
                 est_vram_mb=10500, cpu_cores=6, cpu_declared_cores=6, gpu_step_cpu_cores=2)
    assert sch.pick_placement(task, [node]) is None
    node["gpus"][0]["util_pct"] = 5
    assert sch.pick_placement(task, [node]) == ("node007", 3)

    def launch(node, root, bin_dir, args, *, payload, **kwargs):
        assert args == ["launch"] and payload["batch_parent"] == parent
        assert payload["target_gpu_idx"] == 3 and not payload["new_gpu_lease"]
        assert payload["reserved_slots"] == 2 and payload["env"]["OMP_NUM_THREADS"] == "2"
        return True, dict(ok=True, pid=987, slurm_step_id=0, slurm_job_id="409_30",
                          lease_id="step-503-new", gpu_idx=3), ""

    monkeypatch.setattr(backend, "_invoke_broker", launch)
    deps = backend.SlurmLeaseBackendDeps(
        node_configs=sch.NODES, remote_path_for_node=lambda n, p: p,
        apply_node_cmd_rewrites=lambda n, c: c, rewrite_command_paths_for_node=lambda n, c: c,
        inject_python_u=lambda c: c, maybe_wrap_docker=lambda t, c, cwd: (c, None),
        run_on=lambda *a, **k: (0, "", ""), node_launch_extra_env=lambda t: {"OMP_NUM_THREADS": 6},
        safe_extra_env_items=lambda env: env.items(), remember_last_placement=lambda t: None,
        set_current_usage=lambda *a: None, task_pids=lambda t: [], task_process_groups=lambda t: [])
    task.update(node="node007", gpu_idx=3)
    assert backend.SlurmLeaseBackend(deps).launch(task, node)[0]
    assert (task["lease_id"], task["lease_slurm_step_id"], task["lease_reserved_slots"]) == (
        "step-503-new", "0", 2)
    assert task["cpu_cores"] == 6 and task["status"] == "running"

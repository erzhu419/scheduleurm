"""An unlimited job count must leave the lease resource budgets intact."""
import io
import json
import sys
from unittest.mock import Mock

import pytest

from skill.scheduler_cpu.lease_capacity import debit_lease, lease_fit
from skill.scheduler_slurm_lease.backend import lease_settings_for_node
from skill.scheduler_slurm_lease.broker_script import LEASE_BROKER_SOURCE


@pytest.fixture
def broker(tmp_path, monkeypatch, capsys):
    pytest.importorskip("fcntl")
    ns = {"__name__": "test_broker"}
    exec(LEASE_BROKER_SOURCE, ns)
    jobs = {str(i): dict(cpus=1, gpus=0, qos="normal", node="other") for i in range(501)}
    idle = dict(up=True, state="IDLE", slurm_total_cpus=32, slurm_alloc_cpus=0,
                slurm_idle_cpus=32, slurm_total_gpus=4, slurm_alloc_gpus=0,
                slurm_idle_gpus=4, free_ram_mb=180000, total_ram_mb=192000, loadavg=0)
    submit = Mock(return_value=(None, "mock submission reached"))
    ns.update(_query_user_jobs=lambda *args: jobs,
              _query_slurm_nodes=lambda *args: {"node007": idle},
              _scan_leases=lambda *args, **kwargs: [],
              _submit_lease_job=submit,
              _run_cmd=lambda *args, **kwargs: pytest.fail("unexpected Slurm command"))

    def invoke(*args, payload=None):
        monkeypatch.setattr(sys, "argv", ["broker", "--lease-root", str(tmp_path), *args])
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        ns["main"]()
        return json.loads(capsys.readouterr().out)

    return invoke, submit


@pytest.mark.parametrize("limit, remaining, cpus, gpus", [
    (None, None, 32, 4),
    (0, None, 32, 4),
    (500, 0, 0, 0),
    (503, 2, 32, 2),
])
def test_probe_preserves_cpu_and_gpu_expansion_above_500(broker, limit, remaining, cpus, gpus):
    invoke, submit = broker
    options = [] if limit is None else ["--max-jobs", str(limit)]
    result = invoke("probe", "--nodes", "node007", "--qos", "normal",
                    "--max-total-cpus", "0", "--gpu-enabled", *options)
    assert result["user_slurm_jobs"] == 501
    assert result["max_slurm_jobs"] == (limit or 0)
    assert result["jobs_remaining"] == remaining
    row = result["nodes"]["node007"]
    assert row["expandable_slots"] == row["free_slots"] == cpus
    assert row["expandable_gpus"] == gpus
    submit.assert_not_called()


@pytest.mark.parametrize("gpus", [0, 1])
@pytest.mark.parametrize("limit", [None, 0, 500, 502])
def test_launch_rechecks_job_limit_before_sbatch(broker, gpus, limit):
    invoke, submit = broker
    request = dict(node="node007", task_key="next", reserved_slots=2, need_gpus=gpus,
                   qos="normal", partition="gpu" if gpus else "cpu")
    if limit is not None:
        request["max_jobs"] = limit
    result = invoke("launch", payload=request)
    if limit == 500:
        assert result["error"].startswith("slurm_lease_job_limit:")
        submit.assert_not_called()
    else:
        assert result["error"] == "mock submission reached"
        submit.assert_called_once()
        assert submit.call_args.kwargs["alloc_gpus"] == gpus
        assert submit.call_args.kwargs["alloc_cpus"] >= 2


@pytest.mark.parametrize("limit, expected", [(0, 32), (502, 0), (503, 32)])
def test_in_wave_debit_obeys_only_positive_job_limits(limit, expected):
    selected = dict(slurm_lease_active=True, slurm_lease_pool="pool", slurm_cpus_per_slot=1,
                    slurm_lease_max_cpus=32, slurm_lease_free_by_job=[], free_cpu=32,
                    slurm_user_jobs=501, slurm_max_jobs=limit, slurm_lease_expandable_slots=32)
    peer = dict(selected, slurm_expandable_gpus=4)
    debit_lease([selected, peer], selected, 2)
    assert selected["slurm_user_jobs"] == peer["slurm_user_jobs"] == 502
    assert peer["slurm_lease_expandable_slots"] == expected
    assert lease_fit(peer) == lease_fit(peer, gpu_task=True) == expected


@pytest.mark.parametrize("limit", [None, 0, 12])
def test_backend_passes_zero_or_explicit_limit(limit):
    config = {} if limit is None else {"slurm_lease_max_jobs": limit}
    assert lease_settings_for_node("node007", {"node007": config})["max_jobs"] == (limit or 0)

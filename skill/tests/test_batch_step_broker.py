"""Run the embedded batch-step scripts against local Slurm and proc fixtures."""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import pytest

fcntl = pytest.importorskip("fcntl")

from skill.scheduler_slurm_lease.agent_script import LEASE_AGENT_SOURCE
from skill.scheduler_slurm_lease.backend import _deploy_scripts_command
from skill.scheduler_slurm_lease.broker_script import LEASE_BROKER_SOURCE


def test_expanded_scripts_fit_one_ssh_argument_and_deploy_intact(tmp_path):
    for source in (LEASE_AGENT_SOURCE, LEASE_BROKER_SOURCE):
        ast.parse(source, feature_version=(3, 6))
    dest = tmp_path / "remote root"
    command = _deploy_scripts_command(str(dest))
    # Linux limits a single execve argument to 32 pages, including the NUL.
    assert len(command.encode()) < 131072
    subprocess.run(["bash", "-c", command], check=True, timeout=5)
    assert (dest / "lease_agent.py").read_text(encoding="utf-8") == LEASE_AGENT_SOURCE
    assert (dest / "lease_broker.py").read_text(encoding="utf-8") == LEASE_BROKER_SOURCE


@pytest.fixture
def pool(tmp_path):
    ns = {"__name__": "broker"}
    exec(LEASE_BROKER_SOURCE, ns)
    args = SimpleNamespace(lease_root=str(tmp_path), slurm_bin_dir="/slurm")
    data = dict(
        steps="35_9.Batch|batch|compute\n35_9.Extern|extern|compute\n",
        jobs="35_9|RUNNING|compute|6|frames|normal|compute|gpu:1\n",
        details=("JobId=71 ArrayJobId=35 ArrayTaskId=9 JobName=frames UserId=me(11) QOS=normal "
                 "JobState=RUNNING BatchFlag=1 NumNodes=1 NumCPUs=6 NumTasks=1 "
                 "StartTime=2025-11-01T12:00:00 EndTime=Unknown TimeLimit=UNLIMITED "
                 "NodeList=compute BatchHost=compute TRES=cpu=6,node=1,gres/gpu=1 "
                 "Nodes=compute CPU_IDs=0-5 GRES=gpu(IDX:3) MinMemoryNode=32G Command=/frames.sh"))
    calls = []

    def command(cmd, timeout):
        calls.append(cmd)
        if cmd[0].endswith("squeue"):
            if "-s" in cmd and cmd[-1] == "%i":
                return 0, "\n".join(row.split("|")[0] for row in data["steps"].splitlines()), ""
            return 0, data["steps" if "-s" in cmd else "jobs"], ""
        assert cmd[0].endswith("scontrol") and "job" in cmd, cmd
        return 0, data["details"], ""

    ns["_run_cmd"] = command
    ns["_current_user"] = lambda: "me"
    ns["subprocess"] = SimpleNamespace(
        Popen=lambda *a, **kw: pytest.fail("unexpected srun"),
        DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired)

    def candidates(occupied=()):
        jobs = ns["_query_user_jobs"](args.slurm_bin_dir, "me")
        return ns["_batch_candidates"](args, jobs, "me", "compute", set(occupied))

    def request():
        parent, = candidates()
        return dict(node="compute", task_key="client:t:a", client_id="client", task_id="t",
                    batch_parent=parent, target_gpu_idx=3, need_gpus=1, reserved_slots=2,
                    cpus_per_slot=1, lease_start_timeout_s=8, idle_timeout_s=60,
                    wrapped_cmd="bash /run.sh", est_vram_mb=10500, gpu_phase_peer_mb=600,
                    gpu_phase_group=parent["profile"].get("group", ""))

    profile = dict(group="locked", runner="/run.sh", slots=2, peak_mb=10500, peer_mb=600,
                   parent_module="pkg.driver", shared_stages=["pkg.stage1:det"], guard_env="HASH",
                   guard_path=str(tmp_path / "guard.py"), lock_dir=str(tmp_path))
    Path(profile["guard_path"]).write_bytes(b"installed")
    profile["guard_sha256"] = hashlib.sha256(b"installed").hexdigest()
    return SimpleNamespace(ns=ns, args=args, data=data, calls=calls, candidates=candidates,
                           request=request, profile=profile, root=tmp_path,
                           register=lambda: (tmp_path / "gpu_step_profiles.json").write_text(
                               json.dumps({"/frames.sh": profile})))


def test_discovery_is_read_only_and_covers_unregistered_and_guarded_batch(pool):
    raw, = pool.candidates()
    assert (raw["job_id"], raw["slurm_job_id"], raw["gpu_idx"]) == ("71", "35_9", 3)
    assert raw["profile"] == {} and raw["slots"] == 3
    pool.register()
    assert pool.candidates() == [dict(raw, profile=pool.profile, slots=2)]
    assert not pool.candidates(["35_9"])
    pool.data["steps"] += "35_9.0|other|compute\n"
    assert not pool.candidates()
    assert not (pool.root / "leases").exists()


def test_numeric_step_id_and_array_id_refer_to_the_same_allocation(pool):
    pool.data["steps"] = pool.data["steps"].replace("35_9.", "71.")
    parent, = pool.candidates()
    assert (parent["job_id"], parent["slurm_job_id"]) == ("71", "35_9")
    pool.data["steps"] += "35_9.2|unrelated|compute\n"
    assert not pool.candidates()


def test_live_step_snapshot_distinguishes_unknown_from_confirmed_empty(pool):
    snapshot = pool.ns["_live_step_ids"]
    pool.data["steps"] += "35_9.7|worker|compute\n71.0|other|compute\n"
    assert snapshot(pool.args, "me") == {"35_9.batch", "35_9.extern", "35_9.7", "71.0"}
    pool.data["steps"] = ""
    assert snapshot(pool.args, "me") == set()
    pool.data["steps"] = "35_9.7|worker|compute\ntruncated\n"
    assert snapshot(pool.args, "me") is None
    pool.ns["_run_cmd"] = lambda *a, **kw: (1, "", "error")
    assert snapshot(pool.args, "me") is None


@pytest.mark.parametrize("steps, state", [
    ("35_9.Batch\n35_9.7", "unknown"),
    ("35_9.Batch\n71.7", "unknown"),
    ("71.Batch\n35_9.7", "unknown"),
    ("35_9.Batch\n35_9.8", "dead"),
    ("71.Batch\n71.Extern", "dead"),
    ("35_9.Extern\n35_8.Batch", "unknown"),
    ("", "unknown"),
    ("35_9.Batch\ntruncated", "unknown"),
])
def test_missing_heartbeat_requires_visible_parent_before_retry(pool, capsys, steps, state):
    pool.data["steps"] = steps
    lease = pool.root / "leases" / "step"
    lease.mkdir(parents=True)
    (lease / "meta.json").write_text(json.dumps(
        dict(slurm_job_id="35_9", allocation_id="71", slurm_step_id="7")))
    tasks = [dict(task_id=i, task_key="client:" + i, lease_id=lease.name,
                  lease_slurm_job_id="35_9") for i in ("t", "u")]
    pool.ns["_send_agent_request"] = lambda *a, **kw: {"ok": False}
    pool.ns["sys"] = SimpleNamespace(stdin=io.StringIO(json.dumps({"tasks": tasks})))
    pool.ns["cmd_task_probe"](pool.args)
    results = json.loads(capsys.readouterr().out)["results"]
    assert [results[i]["state"] for i in ("t", "u")] == [state, state]
    assert sum("-s" in cmd for cmd in pool.calls) == 1


def test_expiring_step_stops_admission_without_losing_running_tasks(pool):
    now = time.time()
    jobs = pool.ns["_query_user_jobs"](pool.args.slurm_bin_dir, "me")
    lease = pool.root / "leases" / "step"
    lease.mkdir(parents=True)
    (lease / "ready.json").write_text("{}")
    (lease / "heartbeat.json").write_text(json.dumps(dict(ts=now, tasks={
        "35_9.batch": dict(alive=True, reserved_slots=3),
        "client:t": dict(alive=True, reserved_slots=2)})))
    for seconds, expected_free in ((600, 1), (60, 0)):
        end = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now + seconds))
        (lease / "meta.json").write_text(json.dumps(dict(
            slurm_job_id="35_9", allocation_id="71", slurm_step_id="7",
            slots_total=6, batch_client="client", batch_end=end)))
        entry, = pool.ns["_scan_leases"](str(pool.root), jobs, now)
        assert entry["healthy"] and entry["slots_free"] == expected_free
        assert entry["active_keys"] == {"35_9.batch": 3, "client:t": 2}


@pytest.mark.parametrize("change", ["owner", "time", "gpu", "srun", "profile", "attempt"])
def test_start_rejects_changes_after_advertising_gpu(pool, change):
    pool.register()
    req = pool.request()
    if change == "owner":
        pool.data["details"] = pool.data["details"].replace("me(11)", "other(11)")
    elif change == "time":
        end = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 90))
        pool.data["details"] = pool.data["details"].replace("Unknown", end)
        assert not pool.candidates()
    elif change == "gpu":
        pool.data["details"] = pool.data["details"].replace("IDX:3", "IDX:2")
    elif change == "srun":
        pool.data["steps"] += "35_9.0|other|compute\n"
    elif change == "profile":
        pool.profile["guard_sha256"] = "changed"
        pool.register()
    else:
        pool.data["details"] = pool.data["details"].replace("2025-", "2026-")
    with pytest.raises(ValueError):
        pool.ns["_start_step"](pool.args, req, "me")


@pytest.mark.parametrize("mismatch", [
    dict(need_gpus=2), dict(target_gpu_idx=0), dict(cpus_per_slot=2), dict(reserved_slots=3),
    dict(gpu_phase_group=""), dict(wrapped_cmd="other"), dict(est_vram_mb=400),
    dict(gpu_phase_peer_mb=1),
])
def test_no_step_for_incompatible_requests(pool, mismatch):
    pool.register()
    with pytest.raises(ValueError):
        pool.ns["_start_step"](pool.args, dict(pool.request(), **mismatch), "me")


def test_step_launch_serialized_only_per_allocation_and_uses_physical_id(pool):
    pool.register()
    req = pool.request()
    gate = pool.root / ".step-71.lock"

    def srun(cmd, **kwargs):
        assert cmd[0].endswith("srun")
        assert {"--jobid=71", "--batch-step", "--cpus-per-task=2", "--gres=gpu:1"} <= set(cmd)
        assert kwargs["start_new_session"] and kwargs["stdin"] == subprocess.DEVNULL
        # Other allocations and CPU dispatch remain independent during startup.
        with (pool.root / ".broker.lock").open("a+") as global_lock, gate.open("a+") as local:
            fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(BlockingIOError):
                fcntl.flock(local, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = Path(cmd[cmd.index("--lease-dir") + 1])
        parent = json.loads((directory / "parent.json").read_text())
        assert parent == dict(req["batch_parent"], client_id="client")
        (directory / "meta.json").write_text(json.dumps({"allocation_id": "71"}))
        return SimpleNamespace(poll=lambda: None)

    with gate.open("a+") as busy:
        fcntl.flock(busy, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            pool.ns["_start_step"](pool.args, req, "me")
    pool.ns["subprocess"].Popen = srun
    lid = pool.ns["_start_step"](pool.args, req, "me")
    assert (pool.root / "leases" / lid / "parent.json").exists()


def test_srun_failure_does_not_cancel_or_fall_back_to_new_job(pool, capsys):
    req = pool.request()
    pool.ns["sys"] = SimpleNamespace(stdin=io.StringIO(json.dumps(req)))
    pool.ns["subprocess"].Popen = lambda *a, **kw: SimpleNamespace(poll=lambda: 1)
    pool.ns["cmd_launch"](pool.args)
    response = json.loads(capsys.readouterr().out)
    assert not response["ok"] and "slurm_lease_capacity" in response["error"]
    assert all(Path(cmd[0]).name in ("squeue", "scontrol") for cmd in pool.calls)
    assert not pool.candidates()
    # The retry cooldown belongs to this allocation, not the entire card.
    pool.data["details"] = pool.data["details"].replace("JobId=71 ", "JobId=73 ")
    assert pool.candidates()[0]["job_id"] == "73"
    pool.data["details"] = pool.data["details"].replace("JobId=73 ", "JobId=71 ")
    os.utime(pool.root / ".step-71.failed", (0, 0))
    assert pool.candidates() == [req["batch_parent"]]
    pending = pool.root / "leases" / "step-71-000000000000"
    pending.mkdir()
    now = time.time()
    pool.ns["_scan_leases"](str(pool.root), {}, now, prune_dead=True)
    assert len(list(pending.parent.iterdir())) == 2
    pool.ns["_scan_leases"](str(pool.root), {}, now + pool.ns["DEAD_LEASE_RETAIN_S"] + 1,
                            prune_dead=True)
    assert list(pending.parent.iterdir()) == [pending]


def test_guard_checks_live_driver_digest_and_physical_lock(pool):
    ns = {"__name__": "agent"}
    exec(LEASE_AGENT_SOURCE, ns)
    guarded = ns["_guarded_parent"]
    pool.register()
    parent, = pool.candidates()
    driver = (os.getpid(), ["python", "-m", "pkg.driver", "--run"])
    high = (os.getpid(), ["python", "-m", "pkg.stage2", "depth"])
    light = (os.getpid(), ["python", "-m", "pkg.stage1", "det"])
    assert not guarded(parent, []) and not guarded(parent, [driver, driver])
    assert guarded(parent, [driver, light])
    assert not guarded(parent, [driver, high])
    for idx in (0, 3):
        with (pool.root / f"compute-{idx}.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert guarded(parent, [driver, high]) == (idx == 3)
    Path(pool.profile["guard_path"]).write_bytes(b"replaced")
    assert not guarded(parent, [driver, light])


def test_step_rejects_unrelated_or_oversized_launch_and_never_kills_batch(pool, monkeypatch):
    ns = {"__name__": "agent"}
    exec(LEASE_AGENT_SOURCE, ns)
    pool.register()
    req = pool.request()
    req["env"] = {}
    agent = ns["BatchStepAgent"](str(pool.root), str(pool.root / ".broker.lock"), 60)
    agent.parent = dict(req["batch_parent"], client_id="client")
    agent.parent_key = "35_9.batch"
    agent.parent_slots = 4
    agent.batch_peak = 0
    ns["_batch_members"] = lambda job: [(100, ["python", "-m", "pkg.driver", "--run"])]
    monkeypatch.setattr(ns["LeaseAgent"], "_collect_task_telemetry", lambda *a, **kw: ({}, 0, 0))
    monkeypatch.setattr(ns["LeaseAgent"], "_handle_launch", lambda self, req: {"ok": True})
    monkeypatch.setattr(ns["LeaseAgent"], "_handle_kill", lambda self, req: req)
    for mismatch in (dict(client_id="elsewhere"), dict(target_gpu_idx=0), dict(reserved_slots=3),
                     dict(need_gpus=0), dict(wrapped_cmd="other")):
        assert not agent._handle_launch(dict(req, **mismatch))["ok"]
    assert agent._handle_launch(req)["ok"] and req["env"]["HASH"] == pool.profile["guard_sha256"]
    rows, count, slots = agent._collect_task_telemetry({100: 800, 101: 5000})
    assert count == slots == 0 and rows[agent.parent_key]["peak_vram_mb"] == 800
    rows, _, _ = agent._collect_task_telemetry({100: 50})
    assert rows[agent.parent_key]["peak_vram_mb"] == 800
    assert not agent._handle_kill(dict(task_key=agent.parent_key, pids=[100]))["ok"]
    agent.tasks["child"] = dict(pid=101, start_ticks=92)
    ns["_pid_is_live"] = lambda pid, ticks: (pid == 101 and ticks == 92, False)
    assert agent._handle_kill(dict(task_key="child", pgids=[100], pids=[100])) == {"task_key": "child"}


@pytest.mark.parametrize("case", ["guarded", "ordinary", "busy", "full", "wrong_gpu", "no_owner"])
def test_broker_rechecks_agent_telemetry_before_launch(pool, monkeypatch, capsys, case):
    """Only fake Slurm, the device metrics and the final workload process."""
    if case not in ("ordinary", "no_owner"):
        pool.register()
    request = dict(pool.request(), vram_margin_mb=500, gpu_util_limit=85,
                   max_tasks_per_gpu=2, physical_worker_limit=6)
    if not request["gpu_phase_group"]:
        request.update(est_vram_mb=900, gpu_phase_peer_mb=0)
    ns = {"__name__": "agent"}
    exec(LEASE_AGENT_SOURCE, ns)
    members = [(100, ["python", "-m", "pkg.driver", "--run"])]
    ns["_batch_members"] = lambda job: members
    ns["_host_metrics"] = lambda: {"free_ram_mb": 32768, "total_ram_mb": 65536}
    ns["open"] = lambda path, *a, **kw: (
        io.StringIO("1:cpuset:/slurm/uid_11/job_71/step_7\n")
        if path == "/proc/self/cgroup" else open(path, *a, **kw))
    monkeypatch.setattr(ns["os"], "sched_getaffinity", lambda pid: set(range(6)))
    monkeypatch.setattr(ns["os"], "sched_setaffinity", lambda pid, mask: None)
    monkeypatch.setattr(ns["LeaseAgent"], "_collect_task_telemetry", lambda *a, **kw: ({}, 0, 0))
    card = dict(idx=3, total_mb=11264, used_mb=400, free_mb=10610, util_pct=12)
    if case == "busy":
        card.update(util_pct=85)
    elif case == "full":
        card.update(used_mb=9950, free_mb=1099)
    ns["_gpu_metrics"] = lambda *a: ([card], {} if case == "no_owner" else {100: card["used_mb"]}, False)
    launches = []

    def start_worker(self, req):
        launches.append(req)
        return {"ok": True, "gpu_idx": req["target_gpu_idx"], "pid": 200}

    monkeypatch.setattr(ns["LeaseAgent"], "_handle_launch", start_worker)
    pool.ns["_query_slurm_nodes"] = lambda *a: {"compute": dict(up=True, slurm_alloc_cpus=6)}

    def start_agent(cmd, **kwargs):
        directory = Path(cmd[cmd.index("--lease-dir") + 1])
        monkeypatch.setenv("SLURM_JOB_ID", "71")
        monkeypatch.setenv("SLURM_STEP_ID", "7")
        monkeypatch.setenv("SLURM_STEP_GPUS", "0" if case == "wrong_gpu" else "3")
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", str(request["batch_parent"]["slots"]))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        agent = ns["BatchStepAgent"](str(directory), str(pool.root / ".broker.lock"), 60)
        agent.hostname = "compute.local"
        try:
            agent.attach()
            (directory / "ready.json").write_text("{}")
            agent.write_heartbeat()
        except RuntimeError:
            assert case in ("wrong_gpu", "no_owner")
            assert not (directory / "meta.json").exists()
            return SimpleNamespace(poll=lambda: 1)
        pool.data["steps"] += "35_9.7|sched-lease-step|compute\n"
        pool.ns["_send_agent_request"] = lambda path, payload, **kw: agent._handle_launch(payload)
        return SimpleNamespace(poll=lambda: None)

    pool.ns["subprocess"].Popen = start_agent
    pool.ns["sys"] = SimpleNamespace(stdin=io.StringIO(json.dumps(request)))
    pool.ns["cmd_launch"](pool.args)
    result = json.loads(capsys.readouterr().out)
    if case not in ("guarded", "ordinary"):
        assert not result["ok"] and not launches
        assert result["error"].startswith("slurm_lease_capacity:")
        return
    assert result["ok"] and result["slurm_job_id"] == "35_9" and result["slurm_step_id"] == "7"
    assert result["gpu_idx"] == 3 and len(launches) == 1
    if case == "guarded":
        assert launches[0]["env"]["HASH"] == pool.profile["guard_sha256"]
    jobs = pool.ns["_query_user_jobs"](pool.args.slurm_bin_dir, "me")
    lease, = pool.ns["_scan_leases"](str(pool.root), jobs, time.time())
    assert lease["slots_used"] == 6 - request["batch_parent"]["slots"] + 2
    assert set(lease["active_keys"]) == {"35_9.batch", request["task_key"]}
    assert pool.ns["_start_step"](pool.args, request, "me") == result["lease_id"]
    # The launch acknowledgement precedes the first heartbeat that lists the worker.
    spec = dict(task_key=request["task_key"], task_id="t", lease_id=result["lease_id"],
                lease_slurm_job_id=result["slurm_job_id"])
    pool.ns["sys"].stdin = io.StringIO(json.dumps({"tasks": [spec]}))
    pool.ns["cmd_task_probe"](pool.args)
    assert json.loads(capsys.readouterr().out)["results"]["t"]["state"] == "unknown"

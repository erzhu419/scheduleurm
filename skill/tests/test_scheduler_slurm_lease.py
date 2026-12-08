from __future__ import annotations

import base64
import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from skill.scheduler_slurm_lease.agent_script import LEASE_AGENT_SOURCE
from skill.scheduler_slurm_lease.backend import (
    SlurmLeaseBackend,
    SlurmLeaseBackendDeps,
    SlurmLeaseProbeDeps,
    _SHARED_DEPLOY_CACHE,
    lease_settings_for_node,
    node_uses_slurm_lease,
    probe_slurm_lease_nodes_batch,
)
from skill.scheduler_slurm_lease.broker_script import LEASE_BROKER_SOURCE


def _write_fake_slurm_bins(bin_dir: Path, state_file: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    common = f"""#!/usr/bin/env python3
import json, os, sys
STATE = {str(state_file)!r}
def load():
    return json.load(open(STATE))
def save(d):
    with open(STATE + ".tmp", "w") as f:
        json.dump(d, f)
    os.replace(STATE + ".tmp", STATE)
"""
    (bin_dir / "scontrol").write_text(
        common
        + """
d = load()
for n in d["nodes"]:
    print(
        f"NodeName={n['name']} CPUAlloc={n['alloc']} CPUTot={n['total']} "
        f"CPULoad={n['load']} RealMemory={n['mem']} FreeMem={n['free_mem']} State={n['state']}"
    )
""",
        encoding="utf-8",
    )
    (bin_dir / "squeue").write_text(
        common
        + """
d = load()
for j in d["jobs"].values():
    print(f"{j['id']}|{j['state']}|{j['node']}|{j['cpus']}|{j['name']}|{j['qos']}|{j.get('reason','')}")
""",
        encoding="utf-8",
    )
    (bin_dir / "sbatch").write_text(
        common
        + """
import argparse, subprocess
d = load()
args = sys.argv[1:]
node = ""
cpus = 1
qos = "research"
name = "job"
wrap = ""
for i, a in enumerate(args):
    if a.startswith("--nodelist="): node = a.split("=", 1)[1]
    elif a.startswith("--cpus-per-task="): cpus = int(a.split("=", 1)[1])
    elif a.startswith("--qos="): qos = a.split("=", 1)[1]
    elif a.startswith("--job-name="): name = a.split("=", 1)[1]
    elif a == "--wrap" and i + 1 < len(args): wrap = args[i + 1]
jid = str(d["next_job_id"])
d["next_job_id"] += 1
d["sbatch_calls"].append({"id": jid, "node": node, "cpus": cpus, "qos": qos, "name": name})
d["jobs"][jid] = {"id": jid, "state": "RUNNING", "node": node, "cpus": cpus, "name": name, "qos": qos, "reason": ""}
for n in d["nodes"]:
    if n["name"] == node:
        n["alloc"] += cpus
save(d)
if d.get("spawn_wrap") and wrap:
    env = os.environ.copy()
    env["SLURM_JOB_ID"] = jid
    env["SLURM_CPUS_PER_TASK"] = str(cpus)
    subprocess.Popen(["bash", "-c", wrap], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print(jid)
""",
        encoding="utf-8",
    )
    (bin_dir / "scancel").write_text(
        common
        + """
d = load()
for jid in sys.argv[1:]:
    d["cancelled"].append(jid)
    d["jobs"].pop(jid, None)
save(d)
""",
        encoding="utf-8",
    )
    for name in ("scontrol", "squeue", "sbatch", "scancel"):
        os.chmod(bin_dir / name, 0o755)


def test_hybrid_backend_routes_configured_slurm_lease_nodes(sch, monkeypatch):
    lease_nodes = {
        "local": {"host": None, "cpu_cores": 1, "capabilities": ["cpu"]},
        "node001": {
            "host": "hpc-login",
            "slurm_lease": True,
            "slurm_lease_node": "node001",
            "slurm_lease_partition": "cpu",
            "slurm_lease_qos": "research",
            "slurm_lease_cpus_per_slot": 1,
            "slurm_lease_max_total_cpus": 48,
            "remote_workspace_root": "/home/researcher/scheduleurm_work",
            "cpu_cores": 96,
        },
        "node002": {
            "host": "hpc-login",
            "slurm_lease": True,
            "slurm_lease_node": "node002",
            "slurm_lease_qos": "",
            "cpu_cores": 96,
        },
    }
    monkeypatch.setattr(sch, "NODES", lease_nodes)
    assert lease_settings_for_node("node001", lease_nodes)["lease_root"] == (
        "/home/researcher/scheduleurm_work/.slurm_leases"
    )
    assert lease_settings_for_node("node002", lease_nodes)["qos"] == ""
    assert lease_settings_for_node("node002", lease_nodes)["max_total_cpus"] == 0

    hb = sch.HybridBackend()
    assert isinstance(hb._backend_for("node001"), sch.SlurmLeaseBackend)
    assert isinstance(
        hb._backend_for_task({"id": "t1", "node": "node002", "remote_pids": [123], "lease_id": "l1"}),
        sch.SlurmLeaseBackend,
    )
    assert isinstance(
        hb._backend_for_task({"id": "old", "node": "node001", "slurm_job_id": 99}),
        sch.LegacyExternalBackend,
    )
    assert isinstance(hb._backend_for("local"), sch.LocalBackend)


def test_lease_agent_and_broker_end_to_end_multi_client_reuse_and_kill(tmp_path):
    lease_root = tmp_path / "leases_root"
    lease_root.mkdir()
    (lease_root / "lease_agent.py").write_text(LEASE_AGENT_SOURCE, encoding="utf-8")
    (lease_root / "lease_broker.py").write_text(LEASE_BROKER_SOURCE, encoding="utf-8")
    os.chmod(lease_root / "lease_agent.py", 0o755)
    os.chmod(lease_root / "lease_broker.py", 0o755)

    slurm_bin = tmp_path / "slurm_bin"
    state_file = tmp_path / "slurm_state.json"
    state_file.write_text(
        json.dumps({
            "next_job_id": 50001,
            "spawn_wrap": True,
            "sbatch_calls": [],
            "cancelled": [],
            "jobs": {},
            "nodes": [
                {"name": "node001", "total": 192, "alloc": 96, "load": 96.0, "mem": 192793, "free_mem": 120000, "state": "MIXED"},
                {"name": "node002", "total": 192, "alloc": 48, "load": 48.0, "mem": 192793, "free_mem": 140000, "state": "MIXED"},
            ],
        }),
        encoding="utf-8",
    )
    _write_fake_slurm_bins(slurm_bin, state_file)

    workdir = tmp_path / "work"
    workdir.mkdir()

    def run_broker(subargs, payload=None):
        cmd = [
            sys.executable,
            str(lease_root / "lease_broker.py"),
            "--lease-root", str(lease_root),
            "--slurm-bin-dir", str(slurm_bin),
            *subargs,
        ]
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload) if payload is not None else None,
            capture_output=True,
            text=True,
            timeout=25,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    try:
        # 1. Probe with 0 leases shows expandable capacity capped at 48 (research QoS).
        probe0 = run_broker([
            "probe", "--nodes", "node001", "node002",
            "--qos", "research", "--cpus-per-slot", "1", "--max-total-cpus", "48", "--max-jobs", "8",
        ])
        assert probe0["ok"] is True
        assert probe0["qos_remaining_cpus"] == 48
        assert probe0["nodes"]["node001"]["free_slots"] == 48
        assert probe0["nodes"]["node002"]["free_slots"] == 48
        assert probe0["nodes"]["node002"]["lease_count"] == 0

        # 2. Client A launches a short task on node002 -> spawns ONE 8-CPU Slurm lease.
        status_a = str(lease_root / "status" / "exit_a.status")
        log_a = str(lease_root / "logs" / "a.log")
        launch_a = run_broker(["launch"], {
            "node": "node002",
            "task_key": "clientA:t1:tokA",
            "task_id": "t1",
            "client_id": "clientA",
            "cwd": str(workdir),
            "wrapped_cmd": f"echo HELLO_A_$SLURM_JOB_ID; printf '0\\t100.0\\ttokA\\n' > {status_a}",
            "log_path": log_a,
            "exit_status_path": status_a,
            "exit_status_token": "tokA",
            "env": {"CUDA_VISIBLE_DEVICES": ""},
            "reserved_slots": 2,
            "cpus_per_slot": 1,
            "qos": "research",
            "partition": "cpu",
            "max_total_cpus": 48,
            "max_jobs": 8,
            "chunk_cpus": 8,
            "max_lease_cpus": 48,
            "idle_timeout_s": 300,
            "lease_start_timeout_s": 15,
            "agent_python": sys.executable,
        })
        assert launch_a["ok"] is True
        assert launch_a["slurm_job_id"] == "50001"
        lease_id_a = launch_a["lease_id"]

        # 3. Client B launches a long-running task with the SAME local task_id="t1" -> REUSES lease 50001!
        status_b = str(lease_root / "status" / "exit_b.status")
        log_b = str(lease_root / "logs" / "b.log")
        launch_b = run_broker(["launch"], {
            "node": "node002",
            "task_key": "clientB:t1:tokB",
            "task_id": "t1",
            "client_id": "clientB",
            "cwd": str(workdir),
            "wrapped_cmd": "sleep 60",
            "log_path": log_b,
            "exit_status_path": status_b,
            "exit_status_token": "tokB",
            "env": {"CUDA_VISIBLE_DEVICES": ""},
            "reserved_slots": 3,
            "cpus_per_slot": 1,
            "qos": "research",
            "partition": "cpu",
            "max_total_cpus": 48,
            "max_jobs": 8,
            "chunk_cpus": 8,
            "max_lease_cpus": 48,
            "idle_timeout_s": 300,
            "lease_start_timeout_s": 15,
            "agent_python": sys.executable,
        })
        assert launch_b["ok"] is True
        assert launch_b["lease_id"] == lease_id_a
        assert launch_b["slurm_job_id"] == "50001"
        state = json.loads(state_file.read_text())
        assert len(state["sbatch_calls"]) == 1
        assert state["sbatch_calls"][0]["cpus"] == 8

        # Wait briefly for task A to complete and heartbeat to capture both.
        time.sleep(0.6)
        assert "HELLO_A_50001" in Path(log_a).read_text(encoding="utf-8")

        tprobe = run_broker(["task-probe"], {
            "tasks": [
                {
                    "task_id": "tA",
                    "task_key": "clientA:t1:tokA",
                    "lease_id": lease_id_a,
                    "lease_slurm_job_id": "50001",
                    "exit_status_path": status_a,
                    "exit_status_token": "tokA",
                },
                {
                    "task_id": "tB",
                    "task_key": "clientB:t1:tokB",
                    "lease_id": lease_id_a,
                    "lease_slurm_job_id": "50001",
                    "exit_status_path": status_b,
                    "exit_status_token": "tokB",
                },
            ]
        })
        assert tprobe["ok"] is True
        assert tprobe["results"]["tA"]["state"] == "dead"
        assert tprobe["results"]["tA"]["exit_status"]["exit_code"] == 0
        assert tprobe["results"]["tB"]["state"] == "alive"
        assert launch_b["pid"] in tprobe["results"]["tB"]["alive_pids"]

        # 4. Probe shows active lease accounting + remaining research QoS budget (48 - 8 = 40 expandable + 5 free in lease = 45).
        probe1 = run_broker([
            "probe", "--nodes", "node001", "node002",
            "--qos", "research", "--cpus-per-slot", "1", "--max-total-cpus", "48", "--max-jobs", "8",
        ])
        assert probe1["qos_cpus_used"] == 8
        assert probe1["qos_remaining_cpus"] == 40
        assert probe1["nodes"]["node002"]["lease_count"] == 1
        assert probe1["nodes"]["node002"]["lease_slots_total"] == 8
        assert probe1["nodes"]["node002"]["lease_slots_used"] == 3
        assert probe1["nodes"]["node002"]["lease_slots_free"] == 5
        assert probe1["nodes"]["node002"]["free_slots"] == 45

        # 5. Kill client B's running task via lease broker and verify it dies.
        kill_res = run_broker(["kill"], {
            "tasks": [{
                "task_id": "tB",
                "task_key": "clientB:t1:tokB",
                "lease_id": lease_id_a,
                "lease_slurm_job_id": "50001",
                "pgids": [launch_b["pgid"]],
                "pids": [launch_b["pid"]],
                "timeout": 10,
            }]
        })
        assert kill_res["ok"] is True
        assert kill_res["results"]["tB"]["ok"] is True

        tprobe2 = run_broker(["task-probe"], {
            "tasks": [{
                "task_id": "tB",
                "task_key": "clientB:t1:tokB",
                "lease_id": lease_id_a,
                "lease_slurm_job_id": "50001",
                "exit_status_path": status_b,
                "exit_status_token": "tokB",
            }]
        })
        assert tprobe2["results"]["tB"]["state"] == "dead"
    finally:
        # Stop the spawned lease agent process cleanly.
        for ready_file in lease_root.glob("leases/*/ready.json"):
            try:
                agent_pid = int(json.loads(ready_file.read_text()).get("agent_pid") or 0)
                if agent_pid > 0:
                    os.kill(agent_pid, signal.SIGTERM)
            except OSError:
                pass


def test_slurm_lease_backend_and_batch_probe_with_mock_run_on(tmp_path):
    _SHARED_DEPLOY_CACHE.clear()
    nodes = {
        "node001": {
            "host": "hpc-login",
            "slurm_lease": True,
            "slurm_lease_node": "node001",
            "slurm_lease_root": str(tmp_path / "lease_root"),
            "slurm_bin_dir": "/opt/slurm/bin",
            "slurm_lease_qos": "research",
            "slurm_lease_max_total_cpus": 48,
            "slurm_lease_cpus_per_slot": 1,
            "cpu_cores": 96,
            "ram_mb": 0,
        },
        "node002": {
            "host": "hpc-login",
            "slurm_lease": True,
            "slurm_lease_node": "node002",
            "slurm_lease_root": str(tmp_path / "lease_root"),
            "slurm_bin_dir": "/opt/slurm/bin",
            "slurm_lease_qos": "research",
            "slurm_lease_max_total_cpus": 48,
            "slurm_lease_cpus_per_slot": 1,
            "cpu_cores": 96,
            "ram_mb": 0,
        },
    }
    calls = []

    def fake_run_on(node, cmd, timeout=15, check=False):
        calls.append((node, cmd))
        if ".scripts_version" in cmd:
            return 0, "", ""
        if "test -d" in cmd:
            return 0, "", ""
        if " probe " in cmd:
            return 0, json.dumps({
                "ok": True,
                "qos": "research",
                "qos_cpus_used": 8,
                "qos_max_total_cpus": 48,
                "qos_remaining_cpus": 40,
                "user_slurm_jobs": 1,
                "max_slurm_jobs": 8,
                "jobs_remaining": 7,
                "nodes": {
                    "node001": {
                        "name": "node001", "alive": True, "slurm_state": "MIXED",
                        "slurm_total_cpus": 192, "slurm_alloc_cpus": 96, "slurm_idle_cpus": 96,
                        "free_slots": 40, "lease_count": 0, "lease_slots_total": 0,
                        "lease_slots_used": 0, "lease_slots_free": 0, "lease_job_ids": [],
                        "expandable_slots": 40, "free_ram_mb": 120000, "total_ram_mb": 192793,
                        "loadavg": 48.0, "cores": 192,
                    },
                    "node002": {
                        "name": "node002", "alive": True, "slurm_state": "MIXED",
                        "slurm_total_cpus": 192, "slurm_alloc_cpus": 56, "slurm_idle_cpus": 136,
                        "free_slots": 45, "lease_count": 1, "lease_slots_total": 8,
                        "lease_slots_used": 3, "lease_slots_free": 5, "lease_job_ids": ["19801"],
                        "expandable_slots": 40, "free_ram_mb": 140000, "total_ram_mb": 192793,
                        "loadavg": 51.0, "cores": 192,
                    },
                },
            }), ""
        if " launch" in cmd:
            return 0, json.dumps({
                "ok": True, "pid": 43210, "pgid": 43210, "start_ticks": 987654,
                "started_at": 1000.0, "remote_now": 1000.5,
                "lease_id": "node002_l1", "slurm_job_id": "19801",
            }), ""
        if " task-probe" in cmd:
            return 0, json.dumps({
                "ok": True,
                "results": {
                    "t77": {"state": "alive", "alive_pids": [43210], "vram_mb": 0, "ram_mb": 512, "pcpu": 99.5}
                },
            }), ""
        if " kill" in cmd:
            return 0, json.dumps({"ok": True, "results": {"t77": {"ok": True, "message": "killed"}}}), ""
        return 1, "", f"unexpected cmd: {cmd}"

    # Batch probe probes both nodes in ONE broker call.
    probed = probe_slurm_lease_nodes_batch(
        ["node001", "node002"],
        deps=SlurmLeaseProbeDeps(node_configs=nodes, run_on=fake_run_on, now=lambda: 1000.0),
    )
    assert probed["node001"]["alive"] is True
    assert probed["node001"]["free_cpu"] == 40
    assert probed["node001"]["total_cpu"] == 96
    assert probed["node002"]["free_cpu"] == 45
    assert probed["node002"]["slurm_lease_job_ids"] == ["19801"]
    assert sum(1 for _n, c in calls if " probe " in c) == 1

    # Launch, batch_probe, and kill through SlurmLeaseBackend.
    backend = SlurmLeaseBackend(SlurmLeaseBackendDeps(
        node_configs=nodes,
        remote_path_for_node=lambda _n, p: p,
        apply_node_cmd_rewrites=lambda _n, c: c,
        rewrite_command_paths_for_node=lambda _n, c: c,
        inject_python_u=lambda c: c,
        maybe_wrap_docker=lambda _t, c, _cwd: (c, None),
        run_on=fake_run_on,
        node_launch_extra_env=lambda _t: {},
        safe_extra_env_items=lambda d: list(d.items()),
        remember_last_placement=lambda _t: None,
        set_current_usage=lambda _t, *_a: None,
        task_pids=lambda t: list(t.get("remote_pids") or []),
        task_process_groups=lambda t: [t["process_group"]] if t.get("process_group") else [],
        now=lambda: 1001.0,
        sleep=lambda _s: None,
    ))
    task = {"id": "t77", "node": "node002", "cwd": "/home/researcher/work", "cmd": "python3 run.py", "cpu_cores": 2}
    ok, msg = backend.launch(task)
    assert ok is True
    assert "slurm_job=19801" in msg
    assert task["lease_id"] == "node002_l1"
    assert task["lease_slurm_job_id"] == "19801"
    assert task["remote_pids"] == [43210]
    assert str(tmp_path / "lease_root" / "logs") in task["log_path"]
    assert str(tmp_path / "lease_root" / "status") in task["exit_status_path"]
    assert "slurm_job_id" not in task  # Must not collide with LegacyExternalBackend.

    bp = backend.batch_probe({"tasks": [task]})
    assert bp["t77"]["state"] == "alive"
    assert bp["t77"]["ram_mb"] == 512

    kok, kmsg = backend.kill(task)
    assert kok is True
    assert kmsg == "killed"

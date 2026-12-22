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
    cfg_tres = f"cpu={n['total']},mem={n['mem']}M,billing={n['total']}"
    alloc_tres = f"cpu={n['alloc']}"
    gres = "(null)"
    if n.get("total_gpus", 0) > 0:
        cfg_tres += f",gres/gpu={n['total_gpus']}"
        gres = f"gpu:{n['total_gpus']}"
    if n.get("alloc_gpus", 0) > 0:
        alloc_tres += f",gres/gpu={n['alloc_gpus']}"
    print(
        f"NodeName={n['name']} CPUAlloc={n['alloc']} CPUTot={n['total']} "
        f"CPULoad={n['load']} RealMemory={n['mem']} FreeMem={n['free_mem']} "
        f"State={n['state']} Gres={gres} CfgTRES={cfg_tres} AllocTRES={alloc_tres}"
    )
""",
        encoding="utf-8",
    )
    (bin_dir / "squeue").write_text(
        common
        + """
d = load()
for j in d["jobs"].values():
    gres_b = f"gpu:{j['gpus']}" if j.get("gpus", 0) > 0 else "N/A"
    print(f"{j['id']}|{j['state']}|{j['node']}|{j['cpus']}|{j['name']}|{j['qos']}|{j.get('reason','')}|{gres_b}")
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
gpus = 0
qos = "research"
partition = "cpu"
name = "job"
wrap = ""
for i, a in enumerate(args):
    if a.startswith("--nodelist="): node = a.split("=", 1)[1]
    elif a.startswith("--cpus-per-task="): cpus = int(a.split("=", 1)[1])
    elif a.startswith("--gres="):
        gpart = a.split("=", 1)[1]
        if ":" in gpart:
            gpus = int(gpart.rsplit(":", 1)[1])
    elif a.startswith("--qos="): qos = a.split("=", 1)[1]
    elif a.startswith("--partition="): partition = a.split("=", 1)[1]
    elif a.startswith("--job-name="): name = a.split("=", 1)[1]
    elif a == "--wrap" and i + 1 < len(args): wrap = args[i + 1]
jid = str(d["next_job_id"])
d["next_job_id"] += 1
assigned_gpus = []
for n in d["nodes"]:
    if n["name"] == node:
        n["alloc"] += cpus
        if gpus > 0:
            used_set = set(n.get("used_gpu_indices") or [])
            avail = [idx for idx in range(n.get("total_gpus", 0)) if idx not in used_set]
            assigned_gpus = avail[:gpus]
            n["used_gpu_indices"] = sorted(used_set | set(assigned_gpus))
            n["alloc_gpus"] = n.get("alloc_gpus", 0) + gpus
d["sbatch_calls"].append({
    "id": jid, "node": node, "partition": partition, "cpus": cpus,
    "gpus": gpus, "assigned_gpus": assigned_gpus, "qos": qos, "name": name,
})
d["jobs"][jid] = {
    "id": jid, "state": "RUNNING", "node": node, "cpus": cpus,
    "gpus": gpus, "name": name, "qos": qos, "reason": "",
}
save(d)
if d.get("spawn_wrap") and wrap:
    env = os.environ.copy()
    env["SLURM_JOB_ID"] = jid
    env["SLURM_CPUS_PER_TASK"] = str(cpus)
    if assigned_gpus:
        env["SLURM_JOB_GPUS"] = ",".join(str(g) for g in assigned_gpus)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(len(assigned_gpus)))
    else:
        env.pop("SLURM_JOB_GPUS", None)
        env.pop("SLURM_STEP_GPUS", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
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
        "node007": {
            "host": "hpc-login",
            "slurm_lease": True,
            "slurm_lease_node": "node007",
            "slurm_lease_partition": "gpu",
            "slurm_lease_qos": "normal",
            "slurm_lease_gpus_enabled": True,
            "slurm_lease_gpu_gres": "gpu",
            "slurm_lease_gpu_lease_cpus": 8,
            "slurm_lease_gpu_vram_mb": 11264,
            "slurm_lease_max_lease_cpus": 32,
            "cpu_cores": 32,
        },
    }
    monkeypatch.setattr(sch, "NODES", lease_nodes)
    assert lease_settings_for_node("node001", lease_nodes)["lease_root"] == (
        "/home/researcher/scheduleurm_work/.slurm_leases"
    )
    assert lease_settings_for_node("node002", lease_nodes)["qos"] == ""
    assert lease_settings_for_node("node002", lease_nodes)["max_total_cpus"] == 0
    cfg7 = lease_settings_for_node("node007", lease_nodes)
    assert cfg7["partition"] == "gpu"
    assert cfg7["qos"] == "normal"
    assert cfg7["gpus_enabled"] is True
    assert cfg7["gpu_gres"] == "gpu"
    assert cfg7["max_lease_cpus"] == 32

    hb = sch.HybridBackend()
    assert isinstance(hb._backend_for("node001"), sch.SlurmLeaseBackend)
    assert isinstance(hb._backend_for("node007"), sch.SlurmLeaseBackend)
    assert isinstance(
        hb._backend_for_task({"id": "t1", "node": "node002", "remote_pids": [123], "lease_id": "l1"}),
        sch.SlurmLeaseBackend,
    )
    assert isinstance(
        hb._backend_for_task({"id": "t7", "node": "node007", "est_vram_mb": 2000, "gpu_idx": 2}),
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


def test_gpu_slurm_lease_end_to_end_packing_expansion_and_cpu_isolation(tmp_path):
    lease_root = tmp_path / "leases_gpu_root"
    lease_root.mkdir()
    (lease_root / "lease_agent.py").write_text(LEASE_AGENT_SOURCE, encoding="utf-8")
    (lease_root / "lease_broker.py").write_text(LEASE_BROKER_SOURCE, encoding="utf-8")
    os.chmod(lease_root / "lease_agent.py", 0o755)
    os.chmod(lease_root / "lease_broker.py", 0o755)

    # Fake nvidia-smi returning 1 visible RTX 2080 Ti and per-PID VRAM for running python/sleep tasks.
    fake_smi = tmp_path / "fake-nvidia-smi"
    fake_smi.write_text(
        """#!/usr/bin/env python3
import os, subprocess, sys
args = " ".join(sys.argv[1:])
if "--query-gpu=" in args:
    print("0, GPU-fake-uuid-0, 1280, 11264, 9984, 35")
elif "--query-compute-apps=" in args:
    out = subprocess.check_output(["ps", "-eo", "pid=,comm="], text=True)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == "sleep":
            print(f"GPU-fake-uuid-0, {parts[0]}, 1024")
""",
        encoding="utf-8",
    )
    os.chmod(fake_smi, 0o755)

    slurm_bin = tmp_path / "slurm_bin"
    state_file = tmp_path / "slurm_gpu_state.json"
    state_file.write_text(
        json.dumps({
            "next_job_id": 60001,
            "spawn_wrap": True,
            "sbatch_calls": [],
            "cancelled": [],
            "jobs": {},
            "nodes": [
                {
                    "name": "node007",
                    "total": 64,
                    "alloc": 24,
                    "total_gpus": 4,
                    "alloc_gpus": 2,
                    "used_gpu_indices": [0, 1],
                    "load": 2.0,
                    "mem": 192793,
                    "free_mem": 150000,
                    "state": "MIXED",
                },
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
        p0 = run_broker([
            "probe", "--nodes", "node007",
            "--qos", "normal", "--partition", "gpu",
            "--cpus-per-slot", "1", "--max-total-cpus", "0", "--max-jobs", "10",
            "--gpu-enabled", "--max-total-gpus", "0", "--gpu-lease-cpus", "8", "--gpu-vram-mb", "11264",
        ])
        assert p0["ok"] is True
        n0 = p0["nodes"]["node007"]
        assert n0["slurm_total_gpus"] == 4
        assert n0["slurm_alloc_gpus"] == 2
        assert n0["slurm_idle_gpus"] == 2
        assert n0["expandable_gpus"] == 2
        assert n0["gpu_lease_count"] == 0

        log1 = str(lease_root / "logs" / "g1.log")
        st1 = str(lease_root / "status" / "g1.status")
        r1 = run_broker(["launch"], {
            "node": "node007",
            "task_key": "cliA:g1:tok1",
            "task_id": "g1",
            "client_id": "cliA",
            "cwd": str(workdir),
            "wrapped_cmd": "echo CVD=$CUDA_VISIBLE_DEVICES SLURM_GPU=$SLURM_JOB_GPUS JOB=$SLURM_JOB_ID; sleep 60",
            "log_path": log1,
            "exit_status_path": st1,
            "exit_status_token": "tok1",
            "env": {},
            "reserved_slots": 2,
            "cpus_per_slot": 1,
            "need_gpus": 1,
            "target_gpu_idx": 2,
            "gpu_gres": "gpu",
            "gpu_lease_cpus": 8,
            "max_total_gpus": 0,
            "max_tasks_per_gpu": 4,
            "nvidia_smi": str(fake_smi),
            "qos": "normal",
            "partition": "gpu",
            "max_total_cpus": 0,
            "max_jobs": 10,
            "chunk_cpus": 8,
            "max_lease_cpus": 32,
            "idle_timeout_s": 300,
            "lease_start_timeout_s": 15,
            "agent_python": sys.executable,
            "physical_worker_limit": 32,
        })
        assert r1["ok"] is True
        assert r1["slurm_job_id"] == "60001"
        assert r1["gpu_idx"] == 2
        state = json.loads(state_file.read_text())
        assert len(state["sbatch_calls"]) == 1
        assert state["sbatch_calls"][0]["partition"] == "gpu"
        assert state["sbatch_calls"][0]["gpus"] == 1
        assert state["sbatch_calls"][0]["cpus"] == 8
        assert state["sbatch_calls"][0]["name"] == "sched-lease-node007-gpu"

        time.sleep(0.5)
        log1_txt = Path(log1).read_text(encoding="utf-8")
        assert "CVD=0 SLURM_GPU=2 JOB=60001" in log1_txt

        log2 = str(lease_root / "logs" / "g2.log")
        st2 = str(lease_root / "status" / "g2.status")
        r2 = run_broker(["launch"], {
            "node": "node007",
            "task_key": "cliA:g2:tok2",
            "task_id": "g2",
            "client_id": "cliA",
            "cwd": str(workdir),
            "wrapped_cmd": "echo PACKED_CVD=$CUDA_VISIBLE_DEVICES; sleep 60",
            "log_path": log2,
            "exit_status_path": st2,
            "exit_status_token": "tok2",
            "env": {},
            "reserved_slots": 2,
            "cpus_per_slot": 1,
            "need_gpus": 1,
            "target_gpu_idx": 2,
            "target_lease_id": r1["lease_id"],
            "est_vram_mb": 3000,
            "vram_margin_mb": 500,
            "gpu_gres": "gpu",
            "gpu_lease_cpus": 8,
            "max_total_gpus": 1,
            "max_tasks_per_gpu": 4,
            "nvidia_smi": str(fake_smi),
            "qos": "normal",
            "partition": "gpu",
            "max_total_cpus": 8,
            "max_jobs": 1,
            "chunk_cpus": 8,
            "max_lease_cpus": 32,
            "idle_timeout_s": 300,
            "lease_start_timeout_s": 15,
            "agent_python": sys.executable,
            "physical_worker_limit": 32,
        })
        assert r2["ok"] is True
        assert r2["slurm_job_id"] == "60001"
        assert r2["lease_id"] == r1["lease_id"]
        assert r2["gpu_idx"] == 2
        assert len(json.loads(state_file.read_text())["sbatch_calls"]) == 1

        log3 = str(lease_root / "logs" / "g3.log")
        st3 = str(lease_root / "status" / "g3.status")
        r3 = run_broker(["launch"], {
            "node": "node007",
            "task_key": "cliA:g3:tok3",
            "task_id": "g3",
            "client_id": "cliA",
            "cwd": str(workdir),
            "wrapped_cmd": "echo SECOND_CVD=$CUDA_VISIBLE_DEVICES SLURM_GPU=$SLURM_JOB_GPUS; sleep 60",
            "log_path": log3,
            "exit_status_path": st3,
            "exit_status_token": "tok3",
            "env": {},
            "reserved_slots": 2,
            "cpus_per_slot": 1,
            "need_gpus": 1,
            "target_gpu_idx": 3,
            "gpu_gres": "gpu",
            "gpu_lease_cpus": 8,
            "max_total_gpus": 0,
            "max_tasks_per_gpu": 4,
            "nvidia_smi": str(fake_smi),
            "qos": "normal",
            "partition": "gpu",
            "max_total_cpus": 0,
            "max_jobs": 10,
            "chunk_cpus": 8,
            "max_lease_cpus": 32,
            "idle_timeout_s": 300,
            "lease_start_timeout_s": 15,
            "agent_python": sys.executable,
            "physical_worker_limit": 32,
        })
        assert r3["ok"] is True
        assert r3["slurm_job_id"] == "60002"
        assert r3["gpu_idx"] == 3
        time.sleep(0.5)
        assert "SECOND_CVD=0 SLURM_GPU=3" in Path(log3).read_text(encoding="utf-8")

        log_cpu = str(lease_root / "logs" / "cpu.log")
        st_cpu = str(lease_root / "status" / "cpu.status")
        rcpu = run_broker(["launch"], {
            "node": "node007",
            "task_key": "cliA:c1:tokC",
            "task_id": "c1",
            "client_id": "cliA",
            "cwd": str(workdir),
            "wrapped_cmd": "echo CPU_ONLY_CVD=[$CUDA_VISIBLE_DEVICES]; sleep 60",
            "log_path": log_cpu,
            "exit_status_path": st_cpu,
            "exit_status_token": "tokC",
            "env": {"CUDA_VISIBLE_DEVICES": ""},
            "reserved_slots": 1,
            "cpus_per_slot": 1,
            "need_gpus": 0,
            "qos": "normal",
            "partition": "gpu",
            "max_total_cpus": 0,
            "max_jobs": 10,
            "chunk_cpus": 8,
            "max_lease_cpus": 32,
            "idle_timeout_s": 300,
            "lease_start_timeout_s": 15,
            "agent_python": sys.executable,
            "physical_worker_limit": 32,
        })
        assert rcpu["ok"] is True
        assert rcpu["slurm_job_id"] == "60003"
        assert rcpu.get("gpu_idx") is None
        sbatch_calls = json.loads(state_file.read_text())["sbatch_calls"]
        assert sbatch_calls[2]["gpus"] == 0
        assert sbatch_calls[2]["name"] == "sched-lease-node007"
        time.sleep(0.5)
        assert "CPU_ONLY_CVD=[]" in Path(log_cpu).read_text(encoding="utf-8")

        p1 = run_broker([
            "probe", "--nodes", "node007",
            "--qos", "normal", "--partition", "gpu",
            "--cpus-per-slot", "1", "--max-total-cpus", "0", "--max-jobs", "10",
            "--gpu-enabled", "--max-total-gpus", "0", "--gpu-lease-cpus", "8", "--gpu-vram-mb", "11264",
        ])
        n1 = p1["nodes"]["node007"]
        assert n1["gpu_lease_count"] == 2
        assert n1["expandable_gpus"] == 0
        card_indices = sorted(c["idx"] for c in n1["lease_gpu_cards"])
        assert card_indices == [2, 3]
        assert all(c["total_mb"] == 11264 and c["used_mb"] == 1280 and c["util_pct"] == 35 for c in n1["lease_gpu_cards"])

        tp = run_broker(["task-probe"], {
            "tasks": [{
                "task_id": "g1",
                "task_key": "cliA:g1:tok1",
                "lease_id": r1["lease_id"],
                "lease_slurm_job_id": "60001",
                "exit_status_path": st1,
                "exit_status_token": "tok1",
            }]
        })
        assert tp["results"]["g1"]["state"] == "alive"
        assert tp["results"]["g1"]["vram_mb"] >= 1024

        k = run_broker(["kill"], {
            "tasks": [
                {"task_id": "g1", "task_key": "cliA:g1:tok1", "lease_id": r1["lease_id"], "lease_slurm_job_id": "60001", "pgids": [r1["pgid"]], "pids": [r1["pid"]], "timeout": 10},
                {"task_id": "g2", "task_key": "cliA:g2:tok2", "lease_id": r2["lease_id"], "lease_slurm_job_id": "60001", "pgids": [r2["pgid"]], "pids": [r2["pid"]], "timeout": 10},
                {"task_id": "g3", "task_key": "cliA:g3:tok3", "lease_id": r3["lease_id"], "lease_slurm_job_id": "60002", "pgids": [r3["pgid"]], "pids": [r3["pid"]], "timeout": 10},
                {"task_id": "c1", "task_key": "cliA:c1:tokC", "lease_id": rcpu["lease_id"], "lease_slurm_job_id": "60003", "pgids": [rcpu["pgid"]], "pids": [rcpu["pid"]], "timeout": 10},
            ]
        })
        assert all(k["results"][tid]["ok"] for tid in ("g1", "g2", "g3", "c1"))
    finally:
        for ready_file in lease_root.glob("leases/*/ready.json"):
            try:
                agent_pid = int(json.loads(ready_file.read_text()).get("agent_pid") or 0)
                if agent_pid > 0:
                    os.kill(agent_pid, signal.SIGTERM)
            except OSError:
                pass


def test_gpu_slurm_lease_batch_probe_exposes_gpus_and_monitor_only_mode(tmp_path):
    _SHARED_DEPLOY_CACHE.clear()
    base_cfg = {
        "host": "hpc-login",
        "slurm_lease": True,
        "slurm_lease_node": "node007",
        "slurm_lease_partition": "gpu",
        "slurm_lease_qos": "normal",
        "slurm_lease_root": str(tmp_path / "lease_root"),
        "slurm_bin_dir": "",
        "slurm_lease_gpus_enabled": True,
        "slurm_lease_gpu_vram_mb": 11264,
        "slurm_lease_gpu_lease_cpus": 8,
        "slurm_lease_max_lease_cpus": 32,
        "cpu_cores": 32,
        "physical_cores": 32,
        "ram_mb": 0,
    }

    def fake_run_on(_node, cmd, timeout=15, check=False):
        if ".scripts_version" in cmd:
            return 0, "", ""
        if " probe " in cmd:
            return 0, json.dumps({
                "ok": True,
                "qos": "normal",
                "qos_cpus_used": 0,
                "qos_max_total_cpus": 0,
                "qos_remaining_cpus": None,
                "qos_gpus_used": 0,
                "qos_max_total_gpus": 0,
                "qos_remaining_gpus": None,
                "user_slurm_jobs": 0,
                "max_slurm_jobs": 10,
                "jobs_remaining": 10,
                "nodes": {
                    "node007": {
                        "name": "node007", "alive": True, "slurm_state": "MIXED",
                        "slurm_total_cpus": 64, "slurm_alloc_cpus": 24, "slurm_idle_cpus": 40,
                        "slurm_total_gpus": 4, "slurm_alloc_gpus": 2, "slurm_idle_gpus": 2,
                        "free_slots": 40, "lease_count": 0, "gpu_lease_count": 0,
                        "lease_gpus_total": 0, "expandable_gpus": 2, "lease_gpu_cards": [],
                        "lease_slots_total": 0, "lease_slots_used": 0, "lease_slots_free": 0,
                        "lease_free_by_job": [], "gpu_lease_free_by_job": [],
                        "lease_job_ids": [], "expandable_slots": 40,
                        "free_ram_mb": 150000, "total_ram_mb": 192793,
                        "loadavg": 2.0, "cores": 64,
                    },
                },
            }), ""
        return 1, "", f"unexpected: {cmd}"

    probed = probe_slurm_lease_nodes_batch(
        ["node007"],
        deps=SlurmLeaseProbeDeps(node_configs={"node007": base_cfg}, run_on=fake_run_on, now=lambda: 1000.0),
    )
    n7 = probed["node007"]
    assert n7["alive"] is True
    assert n7["free_cpu"] == 8  # physical_cores(32) - slurm_alloc_cpus(24)
    assert [g["idx"] for g in n7["gpus"]] == [2, 3]
    assert all(g["total_mb"] == 11264 and g["free_mb"] == 11264 for g in n7["gpus"])
    assert "monitor_gpus" not in n7

    mon_cfg = {**base_cfg, "slurm_lease_gpu_monitor_only": True}
    probed_mon = probe_slurm_lease_nodes_batch(
        ["node007"],
        deps=SlurmLeaseProbeDeps(node_configs={"node007": mon_cfg}, run_on=fake_run_on, now=lambda: 1000.0),
    )
    n7m = probed_mon["node007"]
    assert n7m["gpus"] == []
    assert [g["idx"] for g in n7m["monitor_gpus"]] == [2, 3]

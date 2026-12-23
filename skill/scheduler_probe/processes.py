"""Read-only workload snapshots, separate from scheduler-owned task state."""

from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import Path

from .memory import PROCESS_MEMORY_SCRIPT


PROCESS_MARKER = "===SCHEDULEURM_PROCESSES==="
DEFAULT_PROBE_UNKNOWN_WARN_S = 600

# Read the driver's existing ring buffer in the same probe. No extra SSH,
# sleep or polling process. A fresh average also screens Slurm GPU offers.
GPU_UTIL_SCRIPT = r'''
def recent_gpu_util(samples, now_us):
    # NVIDIA reports utilization over the interval ending at each timestamp.
    # Sample intervals can change between idle and busy GPUs.
    if not samples or not 0 <= now_us - samples[-1][0] <= 2000000:
        return None
    start = samples[-1][0] - 10000000
    if samples[0][0] > start:
        return None
    weighted = 0
    prev = start
    for stamp, value in samples:
        if stamp <= start:
            continue
        if not 0 < stamp - prev <= 2000000 or not 0 <= value <= 100:
            return None
        weighted += (stamp - prev) * value
        prev = stamp
    return weighted / 10000000.0

def gpu_util_history(indices):
    if not indices:
        return {}
    import ctypes as c
    nvml = c.CDLL("libnvidia-ml.so.1")
    # nvmlSample_t contains a timestamp and a union with an unsigned int
    # for NVML_GPU_UTILIZATION_SAMPLES and a 64-bit maximum member.
    class Sample(c.Structure):
        _fields_ = [("stamp", c.c_ulonglong), ("value", c.c_uint), ("padding", c.c_uint)]
    result = {}
    if nvml.nvmlInit_v2() != 0:
        return result
    try:
        for uuid, idx in indices.items():
            handle = c.c_void_p()
            if nvml.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"), c.byref(handle)):
                continue
            kind = c.c_uint()
            size = c.c_uint()
            args = (handle, 1, c.c_ulonglong(0), c.byref(kind), c.byref(size))
            if nvml.nvmlDeviceGetSamples(*(args + (None,))) or not 0 < size.value <= 4096:
                continue
            buf = (Sample * size.value)()
            if nvml.nvmlDeviceGetSamples(*(args + (buf,))) or kind.value != 1:
                continue
            samples = [(row.stamp, row.value) for row in buf[:size.value]]
            avg = recent_gpu_util(samples, time.time() * 1000000)
            if avg is not None:
                result[str(idx)] = avg
    finally:
        nvml.nvmlShutdown()
    return result
'''

# The HPC system interpreter is Python 2.7; GPU hosts also provide Python 3.
PROCESS_SCRIPT = r'''
# scheduleurm-process-snapshot
from __future__ import print_function
import json, os, pwd, subprocess, sys, time
''' + PROCESS_MEMORY_SCRIPT + GPU_UTIL_SCRIPT + r'''
sampled_at = time.time()
table = subprocess.check_output([
    "ps", "-eo", "user:64,pid,ppid,pgid,etimes,pcpu,rss,comm,args", "--no-headers"
]).decode("utf-8", "replace")
rows = {}
for line in table.splitlines():
    fields = line.split(None, 8)
    if len(fields) < 8:
        continue
    owner, pid, ppid, pgid, elapsed, pcpu, rss, comm = fields[:8]
    rows[int(pid)] = dict(pid=int(pid), ppid=int(ppid), pgid=int(pgid),
        owner=owner, elapsed_s=int(elapsed), pcpu=float(pcpu),
        rss_mb=int(rss)//1024, comm=comm, cmdline=fields[8][:2048] if len(fields)>8 else "")
gpu_pids = {}
indices = {}
nvidia_smi = sys.argv[1]
try:
    gpu_text = subprocess.check_output([
        nvidia_smi, "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits"
    ], stderr=subprocess.PIPE).decode("utf-8", "replace")
    gpu_names = subprocess.check_output([
        nvidia_smi, "--query-gpu=uuid,index", "--format=csv,noheader,nounits"
    ], stderr=subprocess.PIPE).decode("utf-8", "replace")
    indices = dict((a.strip(), int(b.strip())) for a,b in
        (line.split(",",1) for line in gpu_names.splitlines() if "," in line))
    for line in gpu_text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts)==3 and parts[0] in indices and parts[1].isdigit():
            gpu_pids.setdefault(int(parts[1]), []).append(dict(
                idx=indices[parts[0]], used_mb=int(parts[2]) if parts[2].isdigit() else 0))
except (OSError, ValueError, subprocess.CalledProcessError):
    pass

skip = set([os.getpid()])
parent = os.getpid()
while parent in rows and rows[parent]["ppid"] > 1:
    parent = rows[parent]["ppid"]
    skip.add(parent)
uids = {}
processes = []
session_services = set(["Xorg", "Xwayland", "gnome-shell", "mutter-x11-fram",
    "xdg-desktop-por", "update-manager", "snap", "sshd", "bash", "sh", "ps", "systemd"])
def _stdout_log_path(pid, ancestors):
    for p in [pid] + list(ancestors):
        for fd in ("1", "2"):
            try:
                target = os.readlink("/proc/%s/fd/%s" % (p, fd))
            except OSError:
                continue
            if (target.startswith("/") and not target.startswith(("/dev/", "/proc/", "/sys/"))
                    and not target.endswith(" (deleted)") and os.path.isfile(target)):
                return target
    return ""

_snippet_cache = {}
def _extract_progress_snippet(path):
    if path in _snippet_cache:
        return _snippet_cache[path]
    parts = []
    pf = path + ".progress.json"
    try:
        if os.path.isfile(pf):
            with open(pf, "rb") as _pfh:
                raw_pf = _pfh.read(4096).decode("utf-8", "replace").strip()
            if raw_pf:
                parts.append("===ETA_PROGRESS_FILE===\n" + raw_pf + "\n===ETA_PROGRESS_FILE_END===")
    except OSError:
        pass
    try:
        with open(path, "rb") as _lf:
            _lf.seek(0, 2)
            size = _lf.tell()
            if size > 0:
                first_sp = b""
                _lf.seek(0)
                head = _lf.read(min(size, 8192))
                for _hl in head.splitlines():
                    if b"SCHEDULEURM_PROGRESS " in _hl:
                        first_sp = _hl
                        break
                tail_start = max(0, size - 32768)
                _lf.seek(tail_start)
                tail = _lf.read(32768)
                tail_lines = tail.splitlines()
                tail_sp = [l for l in tail_lines if b"SCHEDULEURM_PROGRESS " in l][-6:]
                if tail_sp:
                    picked = list(tail_sp)
                    if first_sp and first_sp != picked[0] and tail_start > 0:
                        picked = [first_sp] + picked
                    text = b"\n".join(picked).decode("utf-8", "replace")
                    if len(text) > 2400:
                        text = (first_sp.decode("utf-8", "replace") + "\n" if first_sp else "") + tail_sp[-1].decode("utf-8", "replace")
                    parts.append(text[:2400])
                else:
                    non_empty = [l for l in tail_lines if l.strip()][-10:]
                    if non_empty:
                        parts.append(b"\n".join(non_empty).decode("utf-8", "replace")[-1500:])
    except OSError:
        pass
    res = "\n".join(parts)
    _snippet_cache[path] = res
    return res

for pid, row in rows.items():
    owner = row["owner"]
    if owner not in uids:
        try:
            uids[owner] = pwd.getpwnam(owner).pw_uid
        except KeyError:
            uids[owner] = -1
    runtime = row["comm"].lower().startswith(("python", "matlab", "fluent", "cortex", "comsol", "ansys"))
    user_work = 1000 <= uids[owner] < 65534 or (uids[owner]==0 and runtime)
    if pid in skip or row["comm"] in session_services:
        continue
    if "# scheduleurm-process-snapshot" in row["cmdline"]:
        continue
    if pid not in gpu_pids and not (user_work and (
            row["pcpu"] >= 1 or row["rss_mb"] >= 100 or runtime)):
        continue
    try:
        row["cwd"] = os.readlink("/proc/%s/cwd" % pid)
    except OSError:
        row["cwd"] = ""
    try:
        with open("/proc/%s/environ" % pid, "rb") as _ef:
            _raw_env = _ef.read(32768).decode("utf-8", "replace")
        for _kv in _raw_env.split("\x00"):
            if _kv.startswith("SLURM_JOB_ID=") or _kv.startswith("SLURM_JOBID="):
                _v = _kv.split("=", 1)[1].strip()
                if _v:
                    row["slurm_job_id"] = _v
            elif _kv.startswith("SCHEDULEURM_TASK_ID="):
                _v = _kv.split("=", 1)[1].strip()
                if _v:
                    row["other_sched_task_id"] = _v
            elif _kv.startswith("SCHEDULEURM_PROGRESS_FILE="):
                _v = _kv.split("=", 1)[1].strip()
                if _v:
                    row["progress_file"] = _v
    except OSError:
        pass
    ancestors = []
    parent = row["ppid"]
    while parent > 1 and parent in rows and parent not in ancestors:
        ancestors.append(parent)
        parent = rows[parent]["ppid"]
    row["ancestors"] = ancestors
    row["gpus"] = gpu_pids.get(pid, [])
    if row["gpus"] or row["pcpu"] >= 5 or row.get("slurm_job_id"):
        _spath = _stdout_log_path(pid, ancestors)
        if _spath:
            row["log_path"] = _spath
            _snip = _extract_progress_snippet(_spath)
            if _snip:
                row["progress_snippet"] = _snip
    pss = process_pss_kb(pid)
    if pss is not None:
        row["pss_kb"] = pss
    processes.append(row)
snapshot = dict(sampled_at=sampled_at, processes=processes)
try:
    averages = gpu_util_history(indices)
    if averages:
        snapshot["gpu_util_10s"] = averages
except Exception:
    pass  # Devices without NVML history still expose the nvidia-smi snapshot.
print(json.dumps(snapshot))
'''


def process_probe_command(nvidia_smi: str | None = "nvidia-smi") -> str:
    # The combined resource probe selects a working binary on the remote host.
    smi_arg = shlex.quote(nvidia_smi) if nvidia_smi is not None else '"$_sched_smi"'
    return (
        f"printf '\\n{PROCESS_MARKER}\\n'; "
        "_sched_python=$(command -v python3 || command -v python); "
        f'"$_sched_python" -c {shlex.quote(PROCESS_SCRIPT)} {smi_arg}; '
        "true"
    )


def parse_process_snapshot(output: str) -> dict:
    _, marker, body = output.partition(PROCESS_MARKER)
    if not marker:
        return {}
    try:
        snapshot = json.loads(body.strip())
        snapshot["received_at"] = time.time()
        return {"process_snapshot": snapshot}
    except ValueError:
        return {"process_probe_error": "process snapshot unavailable"}


def _local_project_name(cwd: str) -> str:
    if not cwd:
        return ""
    directory = Path(cwd)
    home = Path.home()
    for parent in (directory, *directory.parents):
        if parent in (home, Path(parent.anchor), Path("/tmp"), Path("/var/tmp")):
            break
        if any((parent / marker).exists() for marker in (".git", "pyproject.toml", "setup.py")):
            return parent.name
    return ""


def _local_compute_process(proc: dict) -> bool:
    if proc.get("gpus"):
        return True
    runtime = str(proc.get("comm") or "").lower()
    if not runtime.startswith(("python", "matlab", "fluent", "cortex", "comsol", "ansys")):
        return False
    if runtime.startswith("python"):
        try:
            args = shlex.split(proc.get("cmdline") or "")
        except ValueError:
            return False
        if any(arg in ("-", "-c") for arg in args[1:3]):
            return False
        if "-m" in args:
            module_args = args[args.index("-m") + 1:]
            if module_args and module_args[0] in ("pytest", "coverage", "pip"):
                return False
    return True


_MULTI_RANK_LAUNCHER_MARKERS = (
    "torch.distributed.run",
    "torch.distributed.launch",
    "torchrun",
    "accelerate.commands.launch",
    "deepspeed.launcher",
    "mpirun",
    "mpiexec",
)


def _is_multi_rank_launcher_cmd(cmdline: str) -> bool:
    text = str(cmdline or "")
    return any(marker in text for marker in _MULTI_RANK_LAUNCHER_MARKERS)


_OBSERVED_ETA_SERIES: dict[str, dict] = {}


def _apply_observed_live_eta(
    task: dict,
    snippet: str,
    *,
    elapsed_s: float,
    sampled_at: float,
    series_cache: dict[str, dict],
) -> None:
    """Compute live ETA on a display-only external task from its stdout snippet."""
    if not snippet:
        return
    try:
        try:
            import eta_tracker
            from scheduler_eta.progress_series import update_and_project_progress_series
        except ModuleNotFoundError:
            from .. import eta_tracker
            from ..scheduler_eta.progress_series import update_and_project_progress_series
    except Exception:
        return
    cmd = task.get("cmd")
    projection = eta_tracker.runtime_projection(snippet, elapsed_s=elapsed_s, cmd=cmd)
    obs = eta_tracker.parse_progress_observation(snippet, cmd=cmd)
    series_state = series_cache.setdefault(str(task["id"]), {})
    series_res = (
        update_and_project_progress_series(
            series_state, obs, now=sampled_at, elapsed_s=elapsed_s,
        )
        if obs is not None
        else None
    )
    inner_loop_reset = bool(isinstance(series_res, dict) and series_res.get("inner_loop_reset"))
    if inner_loop_reset:
        if projection and projection.get("source") in ("progress_rate", "seconds_per_unit"):
            projection = None
    elif isinstance(series_res, dict):
        if projection is None or projection.get("source") == "progress_rate":
            projection = series_res
    if projection:
        task["eta_seconds"] = int(projection.get("eta_s") or 0)
        task["eta_source"] = str(projection.get("source") or "observed_progress_window")
        if projection.get("current") is not None:
            task["runtime_current_unit"] = int(projection["current"])
        if projection.get("total_units") is not None:
            task["runtime_total_units"] = int(projection["total_units"])
        if projection.get("progress_line"):
            task["last_progress_line"] = str(projection["progress_line"])
    elif obs is not None and obs.get("authoritative") and obs.get("whole_job_ok") and int(obs.get("total") or 0) > 0:
        task["runtime_current_unit"] = int(obs["current"])
        task["runtime_total_units"] = int(obs["total"])
        task["last_progress_line"] = f"{obs.get('unit', 'unit')}={obs['current']}/{obs['total']} (sampling rate)"


def external_display_tasks(
    state: dict, nodes: list, *, is_control_process, now=None,
    probe_unknown_warn_s: int = DEFAULT_PROBE_UNKNOWN_WARN_S,
    eta_series_cache: dict[str, dict] | None = None,
) -> list:
    """Make display-only rows; never insert observed processes into queue.json."""
    now = time.time() if now is None else now
    tracked, groups = {}, {}
    for task in state.get("tasks", []):
        if task.get("status") not in ("running", "launching"):
            continue
        node = task.get("node")
        tracked.setdefault(node, set()).update(int(pid) for pid in task.get("remote_pids") or [])
        if task.get("remote_pid"):
            tracked[node].add(int(task["remote_pid"]))
        if task.get("process_group"):
            groups.setdefault(node, set()).add(int(task["process_group"]))

    observed = []
    local_projects = {}
    for node in nodes:
        name = node.get("name")
        snapshot = node.get("process_snapshot") or {}
        sampled_at = float(snapshot.get("received_at") or snapshot.get("sampled_at") or now)
        kept = []
        for proc in snapshot.get("processes", []):
            pid, pgid = proc["pid"], proc["pgid"]
            known = tracked.get(name, set())
            if pid in known or known.intersection(proc.get("ancestors") or []):
                continue
            if pgid in groups.get(name, set()):
                continue
            if is_control_process(proc.get("cwd") or "", proc.get("cmdline") or ""):
                continue
            if name == "local" and not _local_compute_process(proc):
                continue
            kept.append(proc)

        # Merge multi-rank DDP/torchrun/MPI GPU workers with their launcher so a
        # 4-GPU DDP job renders as one multi-GPU row rather than 5 separate rows.
        kept_by_pid = {proc["pid"]: proc for proc in kept}
        gpu_children_by_anc: dict[tuple[str, int], int] = {}
        for proc in kept:
            if not proc.get("gpus"):
                continue
            owner = proc.get("owner") or "unknown"
            for anc in proc.get("ancestors") or []:
                if anc in kept_by_pid and (kept_by_pid[anc].get("owner") or "unknown") == owner:
                    gpu_children_by_anc[(owner, anc)] = gpu_children_by_anc.get((owner, anc), 0) + 1
        launcher_pids = {
            pid for pid, proc in kept_by_pid.items()
            if _is_multi_rank_launcher_cmd(proc.get("cmdline") or "")
            or gpu_children_by_anc.get((proc.get("owner") or "unknown", pid), 0) >= 2
        }
        # Fallback when launcher exited or wasn't captured: merge GPU workers
        # sharing the same (owner, slurm_job_id, ppid).
        slurm_gpu_cohorts: dict[tuple[str, str, int], list[int]] = {}
        for proc in kept:
            if proc.get("gpus") and proc.get("slurm_job_id"):
                owner = proc.get("owner") or "unknown"
                skey = (owner, str(proc["slurm_job_id"]), int(proc.get("ppid") or 0))
                slurm_gpu_cohorts.setdefault(skey, []).append(int(proc["pgid"]))

        by_group = {}
        for proc in kept:
            owner = proc.get("owner") or "unknown"
            group_pgid = proc["pgid"]
            matched_launcher = None
            for anc in proc.get("ancestors") or []:
                if anc in launcher_pids and (kept_by_pid[anc].get("owner") or "unknown") == owner:
                    matched_launcher = anc
            if matched_launcher is not None:
                group_pgid = kept_by_pid[matched_launcher]["pgid"]
            elif proc.get("gpus") and proc.get("slurm_job_id"):
                skey = (owner, str(proc["slurm_job_id"]), int(proc.get("ppid") or 0))
                cohort_pgids = slurm_gpu_cohorts.get(skey) or []
                if len(cohort_pgids) >= 2:
                    group_pgid = min(cohort_pgids)
            by_group.setdefault((owner, group_pgid), []).append(proc)

        for (owner, pgid), procs in by_group.items():
            pids = [proc["pid"] for proc in procs]
            gpu_workers = [
                proc for proc in procs
                if proc.get("gpus") and not _is_multi_rank_launcher_cmd(proc.get("cmdline") or "")
            ]
            leader = (
                min(gpu_workers, key=lambda proc: proc["pid"])
                if gpu_workers
                else min(procs, key=lambda proc: proc["pid"])
            )
            cwd = leader.get("cwd") or ""
            command = leader.get("cmdline") or leader.get("comm") or ""
            try:
                args = shlex.split(command)
            except ValueError:
                args = command.split()
            script = next((arg for arg in args[1:] if arg.endswith(".py")), "")
            project = os.path.basename(cwd.rstrip("/")) or os.path.basename(script or leader.get("comm") or "external")
            if name == "local":
                if not any(proc.get("gpus") for proc in procs) and sum(proc["pcpu"] for proc in procs) < 50:
                    continue
                if cwd not in local_projects:
                    local_projects[cwd] = _local_project_name(cwd)
                project = local_projects[cwd]
                if not project:
                    continue
            gpu_indices = sorted({g["idx"] for proc in procs for g in proc.get("gpus", [])})
            vram = sum(g["used_mb"] for proc in procs for g in proc.get("gpus", []))
            ram = sum(proc.get("pss_kb", proc["rss_mb"] * 1024) for proc in procs) // 1024
            ram_measurement = "pss" if all("pss_kb" in proc for proc in procs) else "rss"
            elapsed = max(proc["elapsed_s"] for proc in procs)
            pcpu = sum(proc["pcpu"] for proc in procs)
            if len(gpu_indices) > 1 and len(pids) > 1:
                description = f"{leader.get('comm', '')} ({len(gpu_indices)} GPU, {len(pids)} procs)"
            else:
                description = f"{leader.get('comm', '')} ({len(pids)} procs)"
            if node.get("os") == "windows":
                # A process at 100% occupies one logical CPU. Match host_cpu
                # in the node summary while retaining the raw process sum.
                logical = int(node.get("logical_cpu") or 0)
                pct = f"{pcpu / logical:.1f}%" if logical > 0 else "?"
                description = f"CPU {pct} {leader.get('comm') or 'unknown'} x{len(pids)}"
            slurm_job_id = next(
                (str(proc["slurm_job_id"]) for proc in procs if proc.get("slurm_job_id")),
                "",
            )
            other_sched_tid = next(
                (str(proc["other_sched_task_id"]) for proc in procs if proc.get("other_sched_task_id")),
                "",
            )
            obs_log_path = next(
                (str(proc["log_path"]) for proc in procs if proc.get("log_path")),
                "",
            )
            obs_snippet = next(
                (str(proc["progress_snippet"]) for proc in procs if proc.get("progress_snippet")),
                "",
            )
            if slurm_job_id and f"sbatch #{slurm_job_id}" not in description:
                description = f"{description} [sbatch #{slurm_job_id}]"
            elif other_sched_tid and f"other-sched {other_sched_tid}" not in description:
                description = f"{description} [other-sched {other_sched_tid}]"
            task = {
                "id": f"ext-{name}-{owner}-{pgid}", "status": "running", "node": name,
                "project": project, "description": description,
                "cmd": command, "cwd": cwd, "remote_pids": pids, "process_group": pgid,
                "origin": "external", "submitted_by": owner, "process_owner": owner,
                "observed_only": True, "started_at": sampled_at - elapsed,
                "gpu_idx": gpu_indices[0] if gpu_indices else None, "gpu_indices": gpu_indices,
                "current_vram_mb": vram, "current_ram_mb": ram,
                "current_ram_measurement": ram_measurement,
                "current_pcpu": pcpu,
            }
            if slurm_job_id:
                task["slurm_job_id"] = slurm_job_id
            if other_sched_tid:
                task["other_scheduler_task_id"] = other_sched_tid
            if obs_log_path:
                task["log_path"] = obs_log_path
            if obs_snippet:
                _apply_observed_live_eta(
                    task,
                    obs_snippet,
                    elapsed_s=elapsed,
                    sampled_at=sampled_at,
                    series_cache=(_OBSERVED_ETA_SERIES if eta_series_cache is None else eta_series_cache),
                )
            if node.get("alive") is not True or now - sampled_at >= probe_unknown_warn_s:
                task["probe_unknown_since"] = min(sampled_at, now - probe_unknown_warn_s)
            observed.append(task)
    return observed


def enrich_adopted_tasks_from_snapshots(state: dict, nodes: list) -> int:
    """Backfill cross-scheduler task ID / log_path / progress_file on auto-adopted tasks.

    Sleeping parent scripts (e.g. Python orchestrators waiting on Java/SUMO children)
    fall below node_cpu_processes' CPU threshold, whereas the main node process
    snapshot already records their environment metadata.
    """
    by_node = {
        str(n.get("name") or ""): (n.get("process_snapshot") or {}).get("processes") or []
        for n in (nodes or [])
        if isinstance(n, dict) and n.get("name")
    }
    updated = 0
    for task in (state or {}).get("tasks", []):
        if task.get("status") != "running" or not task.get("auto_adopted"):
            continue
        if task.get("other_scheduler_task_id") and task.get("log_path"):
            continue
        node = str(task.get("node") or "")
        procs = by_node.get(node)
        if not procs:
            continue
        pids = {int(p) for p in (task.get("remote_pids") or []) if str(p).isdigit()}
        pgid = int(task.get("process_group") or 0) if str(task.get("process_group") or "").isdigit() else 0
        other_tid = ""
        progress_file = ""
        for proc in procs:
            pid = int(proc.get("pid") or 0)
            proc_pgid = int(proc.get("pgid") or 0)
            anc = set(proc.get("ancestors") or [])
            if pid in pids or (pgid > 1 and proc_pgid == pgid) or pids.intersection(anc):
                if not other_tid and proc.get("other_sched_task_id"):
                    cand = str(proc["other_sched_task_id"]).strip()
                    if cand and cand != str(task.get("id") or ""):
                        other_tid = cand
                if not progress_file and proc.get("progress_file"):
                    progress_file = str(proc["progress_file"]).strip()
                if other_tid and progress_file:
                    break
        changed = False
        if other_tid and not task.get("other_scheduler_task_id"):
            task["other_scheduler_task_id"] = other_tid
            changed = True
        if progress_file and not task.get("progress_file"):
            task["progress_file"] = progress_file
            changed = True
        if not task.get("log_path"):
            if progress_file.endswith(".progress.json"):
                task["log_path"] = progress_file[:-len(".progress.json")]
                changed = True
            elif other_tid and node != "local":
                task["log_path"] = f"/tmp/sched_{other_tid}.log"
                changed = True
        if changed:
            updated += 1
    return updated

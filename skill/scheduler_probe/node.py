"""Single-node resource probe helpers."""

from __future__ import annotations

try:
    from scheduler_transport.budget import TransportBusy, control_transport
except ModuleNotFoundError:
    from ..scheduler_transport.budget import TransportBusy, control_transport

from dataclasses import dataclass
import shlex
import time
from typing import Any, Callable

from .processes import parse_process_snapshot, process_probe_command


@dataclass(frozen=True)
class ProbeNodeDeps:
    node_configs: dict
    canonical_node_name: Callable[[str], str]
    node_is_windows: Callable[[str], bool]
    probe_windows_node: Callable[[str], dict]
    path_exists: Callable[[str], bool]
    run_on: Callable[..., tuple]
    probe_windows_host_extras: Callable[[], dict | None]
    sleep: Callable[[float], Any]
    probe_slurm_lease_batch: Callable[[list[str]], dict] | None = None


def _nvidia_smi_path(name: str, info: dict, deps: ProbeNodeDeps) -> str:
    nvsmi = str(info.get("nvidia_smi_path") or info.get("nvidia_smi") or "nvidia-smi")
    if name == "local":
        win_nvsmi = "/mnt/c/WINDOWS/system32/nvidia-smi.exe"
        if deps.path_exists(win_nvsmi):
            nvsmi = win_nvsmi
    return nvsmi


# A private NVML copy can read the loaded kernel driver even when an OS upgrade
# broke the default CUDA installation. Such readings are for display only.
_GPU_QUERY = r"""
_sched_query() {
    "$_sched_smi" --query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits 2>&1
}
if ! _sched_rows=$(_sched_query); then
    _sched_version=$(cat /sys/module/nvidia/version 2>/dev/null)
    _sched_dir="$HOME/.local/lib/scheduleurm/nvidia/$_sched_version"
    if [ -n "$_sched_version" ] && [ -x "$_sched_dir/nvidia-smi" ] && [ -r "$_sched_dir/libnvidia-ml.so.1" ]; then
        _sched_smi="$_sched_dir/nvidia-smi"
        export LD_LIBRARY_PATH="$_sched_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo '===MONITOR_GPU==='
        _sched_rows=$(_sched_query) || _sched_smi=
    else
        _sched_smi=
    fi
fi
printf '%s\n' "$_sched_rows"
echo '===SEP==='
"""


def _probe_command(nvsmi: str) -> str:
    return (
        f"_sched_smi={shlex.quote(nvsmi)}; " + _GPU_QUERY
        + "awk '/^MemTotal:/{t=int($2/1024)} /^MemAvailable:/{a=int($2/1024)} END{print a; print t}' /proc/meminfo; echo '===SEP==='; "
        "nproc; echo '===SEP==='; "
        "awk '{print $1}' /proc/loadavg; echo '===SEP==='; "
        'for i in 1 2; do [ -n "$_sched_smi" ] || break; sleep 0.1; '
        '"$_sched_smi" --query-gpu=index,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; '
        "echo '---SAMPLE---'; done; echo '===SEP==='; "
        "u=$(id -un 2>/dev/null || whoami); "
        "ut=$(ps -eLo user= 2>/dev/null | awk -v u=\"$u\" '$1==u{c++} END{print c+0}'); "
        "ul=$(ulimit -u 2>/dev/null || echo 0); "
        "cg=$(cat /sys/fs/cgroup/pids.current 2>/dev/null || echo 0); "
        "cm=$(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo 0); "
        "printf '%s %s %s %s\\n' \"$ut\" \"$ul\" \"$cg\" \"$cm\"; "
        + process_probe_command(None)
    )


def _parse_probe_int(values: list[str], idx: int) -> int | None:
    if idx >= len(values):
        return None
    raw = str(values[idx]).strip()
    if not raw or raw.lower() in ("max", "unlimited"):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_gpus(primary: str, samples: str) -> list[dict]:
    gpus = []
    for line in primary.strip().splitlines():
        bits = [x.strip() for x in line.split(",")]
        if len(bits) < 5 or not all(value.isdecimal() for value in bits[:5]):
            continue
        gpus.append({
            "idx": int(bits[0]),
            "used_mb": int(bits[1]),
            "total_mb": int(bits[2]),
            "free_mb": int(bits[3]),
            "util_pct": int(bits[4]),
        })
    if samples:
        extra = {}
        for chunk in samples.split("---SAMPLE---"):
            for line in chunk.strip().splitlines():
                bits = [x.strip() for x in line.split(",")]
                if len(bits) < 2:
                    continue
                try:
                    extra.setdefault(int(bits[0]), []).append(int(bits[1]))
                except ValueError:
                    continue
        for gpu in gpus:
            util_samples = [gpu["util_pct"]] + extra.get(gpu["idx"], [])
            if len(util_samples) > 1:
                gpu["util_pct"] = sum(util_samples) // len(util_samples)
                # Keep the established placement input above. A brief nonzero
                # pulse should remain visible even without NVML history.
                if not gpu["util_pct"] and any(util_samples):
                    gpu["util_short_pct"] = sum(util_samples) / len(util_samples)
    return gpus


def _merge_local_windows_extras(result: dict, total_cpu: int, loadavg: float,
                                deps: ProbeNodeDeps) -> None:
    extras = deps.probe_windows_host_extras()
    if not extras:
        return
    host_free = extras.get("host_free_ram_mb")
    if host_free is not None:
        try:
            host_free = max(0, int(host_free))
            result["wsl_free_ram_mb"] = result.get("free_ram_mb")
            result["wsl_actual_free_ram_mb"] = result.get("actual_free_ram_mb")
            result["wsl_total_ram_mb"] = result.get("total_ram_mb")
            result["host_free_ram_mb"] = host_free
            result["free_ram_mb"] = min(int(result.get("free_ram_mb") or 0), host_free)
        except Exception:
            pass
    result["host_total_ram_mb"] = extras.get("host_total_ram_mb")
    host_cpu = extras.get("host_cpu_load_pct")
    if host_cpu is not None:
        host_cpu = max(0, min(100, int(host_cpu)))
        host_used = int(round(total_cpu * host_cpu / 100.0))
        result["host_cpu_load_pct"] = host_cpu
        result["host_cpu_used_cores"] = host_used
        result["wsl_free_cpu"] = result["free_cpu"]
        result["wsl_loadavg"] = loadavg
        result["free_cpu"] = min(result["free_cpu"], max(0, total_cpu - host_used))
    compute_util = extras.get("gpu_compute_util_pct")
    if compute_util is not None:
        for gpu in result["gpus"]:
            gpu["util_pct_compute"] = compute_util


def parse_probe_output(name: str, info: dict, out: str, *, deps: ProbeNodeDeps) -> dict:
    process_snapshot = parse_process_snapshot(out)
    out = out.partition("===SCHEDULEURM_PROCESSES===")[0]
    parts = out.split("===SEP===")
    gpus = _parse_gpus(parts[0] if parts else "", parts[4] if len(parts) > 4 else "")
    monitor_only = "===MONITOR_GPU===" in parts[0].splitlines()
    mem_lines = (
        [int(x) for x in parts[1].strip().split() if x.isdigit()]
        if len(parts) > 1 else []
    )
    free_ram = mem_lines[0] if len(mem_lines) >= 1 else 0
    probed_total_ram = mem_lines[1] if len(mem_lines) >= 2 else 0
    cores = int(parts[2].strip()) if len(parts) > 2 and parts[2].strip().isdigit() else 0
    try:
        loadavg = float(parts[3].strip()) if len(parts) > 3 else 0.0
    except ValueError:
        loadavg = 0.0
    thread_vals = parts[5].strip().split() if len(parts) > 5 else []
    user_threads = _parse_probe_int(thread_vals, 0)
    user_thread_limit = _parse_probe_int(thread_vals, 1)
    cgroup_pids_current = _parse_probe_int(thread_vals, 2)
    cgroup_pids_max = _parse_probe_int(thread_vals, 3)

    declared = info.get("ram_mb", 0)
    if declared and probed_total_ram:
        total_ram = min(declared, probed_total_ram)
    elif probed_total_ram:
        total_ram = probed_total_ram
    elif declared:
        total_ram = declared
    else:
        total_ram = free_ram + 1
    sched_free_ram = min(free_ram, total_ram) if total_ram else free_ram
    total_cpu = info.get("cpu_cores", cores) or cores or 1
    free_cpu = max(0, total_cpu - int(round(loadavg)))
    result = {
        "name": name,
        "alive": True,
        "gpus": [] if monitor_only else gpus,
        "free_ram_mb": sched_free_ram,
        "actual_free_ram_mb": free_ram,
        "total_ram_mb": total_ram,
        "free_cpu": free_cpu,
        "total_cpu": total_cpu,
        "loadavg": loadavg,
        "cores": cores,
    }
    if monitor_only and gpus:
        result["monitor_gpus"] = gpus
    if not gpus and "cuda" in (info.get("capabilities") or []):
        lines = parts[0].replace("===MONITOR_GPU===", "").strip().splitlines()
        result["gpu_probe_error"] = lines[0][:160] if lines else "nvidia-smi returned no GPU data"
    if user_threads is not None:
        result["user_threads"] = user_threads
    if user_thread_limit is not None:
        result["user_thread_limit"] = user_thread_limit
        if user_threads is not None:
            result["free_user_threads"] = max(0, user_thread_limit - user_threads)
    if cgroup_pids_current is not None:
        result["cgroup_pids_current"] = cgroup_pids_current
    if cgroup_pids_max is not None:
        result["cgroup_pids_max"] = cgroup_pids_max
        if cgroup_pids_current is not None:
            result["free_cgroup_pids"] = max(0, cgroup_pids_max - cgroup_pids_current)
    if name == "local":
        _merge_local_windows_extras(result, total_cpu, loadavg, deps)
    result.update(process_snapshot)
    return result


@control_transport()
def probe_node(name: str, *, deps: ProbeNodeDeps) -> dict:
    name = deps.canonical_node_name(name)
    if deps.node_is_windows(name):
        return deps.probe_windows_node(name)
    info = deps.node_configs.get(name, {})
    if info.get("slurm_lease") and deps.probe_slurm_lease_batch is not None:
        batch = deps.probe_slurm_lease_batch([name]) or {}
        if name in batch:
            return batch[name]
    cmd = _probe_command(_nvidia_smi_path(name, info, deps))
    probe_attempts = int(info.get("probe_attempts") or (4 if info.get("sudo_ssh_host") else 1))
    last_error = ""
    out = ""
    for attempt in range(max(1, probe_attempts)):
        probe_started_at = time.time()
        try:
            rc, out, err = deps.run_on(name, cmd, timeout=15, check=False)
            if rc == 0:
                break
            last_error = (err or f"rc={rc}")[:160]
        except TransportBusy as exc:
            return {"name": name, "alive": None, "transport_waiting": True,
                    "error": str(exc)}
        except Exception as exc:
            rc = 1
            last_error = str(exc)[:160]
        if attempt + 1 < probe_attempts:
            deps.sleep(0.4 * (attempt + 1))
    else:
        return {"name": name, "alive": False, "error": f"ssh/cmd failed: {last_error}"}
    result = parse_probe_output(name, info, out, deps=deps)
    # The probe starts reading CPU data after this time. Use the scheduler's
    # clock so a remote clock skew cannot extend the sample's validity.
    result["cpu_probe_started_at"] = probe_started_at
    return result

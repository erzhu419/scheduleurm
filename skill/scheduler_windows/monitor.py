"""Read-only Windows workload telemetry, sent to the probe Python on stdin.

Only resource counters and executable names are needed. No command lines,
environment or working directories are copied from running processes.
"""

import csv
import ctypes as c
import json
import os
import subprocess
import sys
import time


class _Affinity(c.Structure):
    _fields_ = [("mask", c.c_size_t), ("group", c.c_ushort), ("pad", c.c_ushort * 3)]


def _group_times(logical):
    # GetSystemTimes only covers the calling thread's primary processor group.
    # Only this short-lived sampler changes its own thread affinity.
    k = c.windll.kernel32
    thread = c.c_void_p(k.GetCurrentThread())
    counts = [k.GetActiveProcessorCount(i) for i in range(k.GetActiveProcessorGroupCount())]
    if not counts or not all(counts) or sum(counts) != logical:
        raise OSError("partial CPU group list")
    data = []
    for i, count in enumerate(counts):
        affinity = _Affinity((1 << count) - 1, i)
        if not k.SetThreadGroupAffinity(thread, c.byref(affinity), None):
            raise OSError("CPU group unavailable")
        idle, kernel, user = [c.c_ulonglong() for _ in range(3)]
        if not k.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
            raise OSError("CPU counters unavailable")
        data.append((count, idle.value, kernel.value + user.value))
    return data


def cpu_percent(before, after):
    # Weight by group size, independent of sampler scheduling delays.
    if not before or len(before) != len(after):
        return None
    busy = 0
    for (count, x, y), (new_count, u, v) in zip(before, after):
        if count != new_count or v <= y or not 0 <= u - x <= v - y:
            return None
        busy += count * (1 - (u - x) / (v - y))
    return round(100 * busy / sum(row[0] for row in before))


class _Process(c.Structure):
    """Prefix of the 64-bit Windows SYSTEM_PROCESS_INFORMATION record."""

    _fields_ = [
        ("offset", c.c_uint32), ("reserved", c.c_byte * 28),
        ("created", c.c_int64), ("user", c.c_int64), ("kernel", c.c_int64),
        ("length", c.c_uint16), ("max_length", c.c_uint16), ("name", c.c_void_p),
        ("priority", c.c_int32), ("pid", c.c_size_t), ("ppid", c.c_size_t),
        ("handles", c.c_uint32), ("session", c.c_uint32), ("key", c.c_size_t),
        ("peak_virtual", c.c_size_t), ("virtual", c.c_size_t), ("faults", c.c_uint32),
        ("peak_rss", c.c_size_t), ("rss", c.c_size_t),
    ]


def _sample():
    # One system-wide read avoids hundreds of slow, often denied per-PID calls.
    if c.sizeof(c.c_void_p) != 8:
        raise OSError("unsupported process record layout")
    size = c.c_uint32(1 << 20)
    for _ in range(4):
        buf = c.create_string_buffer(size.value + 65536)
        status = c.windll.ntdll.NtQuerySystemInformation(5, buf, len(buf), c.byref(size))
        if not status and 0 < size.value <= len(buf):
            break
        if not len(buf) <= size.value <= 64 << 20:
            raise OSError("process table unavailable")
    else:
        raise OSError("process table changed during read")
    stamp = time.monotonic()
    rows = {}
    at = 0
    while at + c.sizeof(_Process) <= size.value:
        p = _Process.from_buffer(buf, at)
        start = (p.name or 0) - c.addressof(buf)
        end = start + p.length
        if p.pid and 0 <= start < end <= size.value:
            name = buf[start:end].decode("utf-16-le", "replace")
            rows[p.pid] = (p.ppid, name, p.created, p.user + p.kernel, p.rss // 1048576, p.session)
        if p.offset < c.sizeof(_Process):
            break
        at += p.offset
    return stamp, rows


def _owner(pid):
    try:
        import psutil
        return psutil.Process(pid).username().split(chr(92))[-1] or "unknown"
    except Exception:
        return "unknown"


def workload_rows(before, after, seconds, now):
    rows, owners = [], {}
    skip = {os.getpid(), os.getppid()}
    # A Windows virtual environment can add a second Python launcher.
    parent = os.getppid()
    while parent in after and after[parent][1].lower() in ("python.exe", "powershell.exe"):
        parent = after[parent][0]
        if parent in skip:
            break
        skip.add(parent)
    for pid, (ppid, name, created, cpu, mb, session) in after.items():
        old = before.get(pid)
        if pid in skip or not old or old[2] != created or cpu < old[3]:
            continue
        pcpu = (cpu - old[3]) / (seconds * 100000)
        exe = name.lower()
        runtime = exe.startswith(("python", "comsol", "matlab.exe", "abq", "explicit", "standard",
                                  "fluent", "ansys", "abaqus", "solver", "ls-dyna"))
        if not runtime and (not session or pcpu < 50):
            continue
        ancestors, group = [], pid
        parent, child_start = ppid, created
        while parent in after and parent != pid and parent not in ancestors:
            grandparent, image, started = after[parent][:3]
            if started > child_start:
                break  # The parent PID has been reused.
            ancestors.append(parent)
            if image.lower() in (exe, "mpiexec.exe", "mpirun.exe"):
                group = parent
            parent, child_start = grandparent, started
        if group == pid and pcpu < 1 and mb < 100:
            continue
        if group not in owners:
            owners[group] = _owner(pid)
        rows.append(dict(pid=pid, ppid=ppid, pgid=group, comm=name, owner=owners[group],
                         ancestors=ancestors, rss_mb=mb, pcpu=round(pcpu, 2),
                         elapsed_s=max(0, int(now + 11644473600 - created / 1e7))))
    return rows


def gpu_rows():
    smi = os.path.join(os.environ["SystemRoot"], "System32", "nvidia-smi.exe")
    output = subprocess.check_output([
        smi, "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], stderr=subprocess.DEVNULL, timeout=3, text=True)
    return [dict(idx=int(idx), name=name, used_mb=int(used), total_mb=int(total),
                 free_mb=int(free), util_pct=int(util))
            for idx, name, used, total, free, util in csv.reader(output.splitlines(), skipinitialspace=True)]


def main():
    import psutil

    result = {}
    logical = psutil.cpu_count()
    ram = psutil.virtual_memory()
    try:
        groups = _group_times(logical)
    except OSError:
        groups = []
    try:
        start, before = _sample()
    except Exception:
        before = None
    time.sleep(0.4)
    try:
        pct = cpu_percent(groups, _group_times(logical))
    except OSError:
        pct = None
    # Preserve the basic counters even if a driver query subsequently hangs.
    print(f"{round(ram.available / 1048576)}|{round(ram.total / 1048576)}|{logical}|"
          f"{pct if pct is not None else ''}", flush=True)
    if before is not None:
        try:
            stop, after = _sample()
            result["processes"] = workload_rows(before, after, stop - start, time.time())
        except Exception:
            result["process_probe_error"] = "Windows process counters unavailable"
    if "--no-gpu" not in sys.argv[1:]:
        try:
            result["monitor_gpus"] = gpu_rows()
        except Exception:
            result["gpu_probe_error"] = "Windows nvidia-smi unavailable"
    print("WINDOWS_MONITOR " + json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()

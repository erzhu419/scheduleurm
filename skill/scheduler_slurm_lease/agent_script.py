"""Pure-Python 3.6+ Slurm lease agent script executed inside an sbatch lease job."""

from __future__ import annotations

import hashlib
from pathlib import Path


LEASE_AGENT_SOURCE = r'''#!/usr/bin/env python3
"""Scheduleurm Slurm lease agent running inside an allocated Slurm batch job.

All child tasks launched by this agent inherit the Slurm job's proctrack/cgroup
and cpuset so they are natively visible and accounted for in Slurm.
"""

from __future__ import print_function

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time


HEARTBEAT_INTERVAL_S = 5.0
POLL_INTERVAL_S = 0.15
KILL_VERIFICATION_FAILED_RC = 75


def _atomic_write_json(path, data):
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=parent)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _read_json(path, default=None):
    try:
        with open(path, "r") as handle:
            return json.load(handle)
    except Exception:
        return default


def _cpuset_count():
    try:
        if hasattr(os, "sched_getaffinity"):
            return len(os.sched_getaffinity(0))
    except Exception:
        pass
    try:
        return int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    except Exception:
        return 1


def _parse_gpu_indices(raw):
    text = str(raw or "").strip()
    if not text:
        return []
    out = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            try:
                lo, hi = int(bounds[0]), int(bounds[1])
                if lo <= hi:
                    out.extend(range(lo, hi + 1))
                    continue
            except ValueError:
                pass
        try:
            out.append(int(tok))
        except ValueError:
            continue
    return out


def _parse_logical_cuda_devices(raw, count):
    text = str(raw or "").strip()
    if text and text.lower() not in ("nodevfiles", "none"):
        items = [x.strip() for x in text.split(",") if x.strip()]
        if items:
            return items
    return [str(i) for i in range(max(0, int(count or 0)))]


def _query_nvidia_smi(smi_path, env, query_args):
    try:
        proc = subprocess.run(
            [smi_path] + list(query_args),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=4,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", "replace")
    except Exception:
        return None


def _gpu_metrics(nvidia_smi_hint, nvidia_ld_path, physical_gpus):
    """Query live VRAM/util for GPUs allocated to this Slurm lease."""
    if not physical_gpus:
        return [], {}, False
    base_env = os.environ.copy()
    if nvidia_ld_path:
        old_ld = base_env.get("LD_LIBRARY_PATH") or ""
        base_env["LD_LIBRARY_PATH"] = "%s:%s" % (nvidia_ld_path, old_ld) if old_ld else nvidia_ld_path

    gpu_query = [
        "--query-gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    apps_query = [
        "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits",
    ]

    smi_path = None
    smi_env = base_env
    monitor_only = False
    raw_gpus = None

    candidates = []
    if nvidia_smi_hint:
        candidates.append(nvidia_smi_hint)
    found_on_path = shutil.which("nvidia-smi", path=base_env.get("PATH"))
    if found_on_path and found_on_path not in candidates:
        candidates.append(found_on_path)

    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            out = _query_nvidia_smi(cand, base_env, gpu_query)
            if out is not None and out.strip():
                smi_path = cand
                raw_gpus = out
                break

    if raw_gpus is None:
        # Fallback to private read-only NVML copy matching loaded kernel module
        # when system CUDA driver libraries are broken/mismatched.
        try:
            with open("/sys/module/nvidia/version", "r") as handle:
                drv_ver = handle.read().strip()
        except OSError:
            drv_ver = ""
        if drv_ver:
            priv_dir = os.path.join(os.path.expanduser("~"), ".local", "lib", "scheduleurm", "nvidia", drv_ver)
            priv_smi = os.path.join(priv_dir, "nvidia-smi")
            priv_nvml = os.path.join(priv_dir, "libnvidia-ml.so.1")
            if os.path.isfile(priv_smi) and os.access(priv_smi, os.X_OK) and os.path.isfile(priv_nvml):
                priv_env = os.environ.copy()
                old_ld = priv_env.get("LD_LIBRARY_PATH") or ""
                priv_env["LD_LIBRARY_PATH"] = "%s:%s" % (priv_dir, old_ld) if old_ld else priv_dir
                out = _query_nvidia_smi(priv_smi, priv_env, gpu_query)
                if out is not None and out.strip():
                    smi_path = priv_smi
                    smi_env = priv_env
                    raw_gpus = out
                    monitor_only = True

    if raw_gpus is None:
        return [], {}, False

    cards = []
    lines = [line for line in raw_gpus.splitlines() if line.strip()]
    for pos, line in enumerate(lines):
        bits = [x.strip() for x in line.split(",")]
        if len(bits) < 6:
            continue
        try:
            log_idx = int(bits[0])
            used_mb = int(float(bits[2]))
            total_mb = int(float(bits[3]))
            free_mb = int(float(bits[4]))
            util_pct = int(float(bits[5]))
        except ValueError:
            continue
        # Device cgroups can remap a single card to logical zero. Other
        # configurations expose every card through NVML, including unrelated
        # Slurm jobs. Only the allocated physical IDs may enter the pool.
        if len(lines) == len(physical_gpus):
            phys_idx = physical_gpus[pos]
        elif len(lines) > len(physical_gpus) and log_idx in physical_gpus:
            phys_idx = log_idx
        else:
            continue
        cards.append({
            "idx": int(phys_idx),
            "logical_idx": log_idx,
            "uuid": bits[1],
            "used_mb": used_mb,
            "total_mb": total_mb,
            "free_mb": free_mb,
            "util_pct": util_pct,
        })

    pid_vram = {}
    visible_uuids = {card["uuid"] for card in cards}
    if smi_path and visible_uuids:
        raw_apps = _query_nvidia_smi(smi_path, smi_env, apps_query) or ""
        for line in raw_apps.splitlines():
            bits = [x.strip() for x in line.split(",")]
            if len(bits) < 3 or bits[0] not in visible_uuids:
                continue
            try:
                pid = int(bits[1])
                used_mb = int(float(bits[2]))
            except ValueError:
                continue
            pid_vram[pid] = pid_vram.get(pid, 0) + used_mb

    return cards, pid_vram, monitor_only


def _proc_stat_info(pid):
    """Return (state, start_ticks) for pid, or (None, None) if missing."""
    try:
        with open("/proc/%d/stat" % int(pid), "r") as handle:
            text = handle.read()
    except OSError:
        return None, None
    rparen = text.rfind(")")
    if rparen < 0:
        return None, None
    fields = text[rparen + 2:].split()
    if len(fields) < 20:
        return None, None
    state = fields[0]
    try:
        start_ticks = int(fields[19])
    except ValueError:
        start_ticks = None
    return state, start_ticks


def _pid_is_live(pid, expected_ticks=None):
    state, actual_ticks = _proc_stat_info(pid)
    if state is None or state in ("Z", "X"):
        return False, False
    if expected_ticks is not None and actual_ticks is not None and int(actual_ticks) != int(expected_ticks):
        return False, True
    return True, False


def _read_exit_status(status_path, expected_token):
    if not status_path or not expected_token:
        return None
    try:
        with open(status_path, "r") as handle:
            line = handle.readline().strip()
    except OSError:
        return None
    parts = line.split("\t")
    if len(parts) < 3:
        return None
    if parts[2].strip() != str(expected_token).strip():
        return None
    try:
        return {
            "exit_code": int(parts[0]),
            "finished_at": float(parts[1]),
            "token": parts[2].strip(),
        }
    except ValueError:
        return None


def _count_user_threads_proc(uid):
    """Count total LWPs owned by uid via /proc without forking a subprocess."""
    total = 0
    seen = False
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for name in entries:
        if not name.isdigit():
            continue
        path = "/proc/%s/status" % name
        try:
            st = os.stat(path)
            if st.st_uid != uid:
                continue
            with open(path, "r") as handle:
                for line in handle:
                    if line.startswith("Threads:"):
                        total += int(line.split()[1])
                        seen = True
                        break
        except (OSError, ValueError, IndexError):
            continue
    return total if seen else None


def _proc_tree_fallback():
    """Zero-fork /proc fallback for _ps_tree_snapshot when RLIMIT_NPROC blocks ps."""
    children = {}
    rss_kb = {}
    pcpu = {}
    stat_map = {}
    pgid_map = {}
    page_kb = max(1, os.sysconf("SC_PAGE_SIZE") // 1024) if hasattr(os, "sysconf") else 4
    try:
        entries = os.listdir("/proc")
    except OSError:
        return children, rss_kb, pcpu, stat_map, pgid_map
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open("/proc/%s/stat" % name, "r") as handle:
                raw = handle.read()
            rparen = raw.rfind(")")
            if rparen < 0:
                continue
            rest = raw[rparen + 2:].split()
            if len(rest) < 22:
                continue
            st = rest[0]
            ppid = int(rest[1])
            pgid = int(rest[2])
            rss_pages = int(rest[21])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(pid)
        rss_kb[pid] = max(0, rss_pages) * page_kb
        pcpu[pid] = 0.0
        stat_map[pid] = st
        pgid_map[pid] = pgid
    return children, rss_kb, pcpu, stat_map, pgid_map


def _host_metrics():
    free_ram = 0
    total_ram = 0
    try:
        with open("/proc/meminfo", "r") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    total_ram = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    free_ram = int(line.split()[1]) // 1024
    except Exception:
        pass
    loadavg = 0.0
    try:
        with open("/proc/loadavg", "r") as handle:
            loadavg = float(handle.read().split()[0])
    except Exception:
        pass
    cores = 0
    try:
        with open("/proc/cpuinfo", "r") as handle:
            cores = sum(1 for line in handle if line.startswith("processor\t:") or line.startswith("processor :"))
    except Exception:
        cores = os.cpu_count() or 0
    # Prefer zero-fork /proc scan so thread telemetry stays alive even at RLIMIT_NPROC.
    user_threads = _count_user_threads_proc(os.getuid())
    if user_threads is None:
        try:
            out = subprocess.check_output(
                ["ps", "-u", str(os.getuid()), "-o", "nlwp="],
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).decode("utf-8", "replace")
            # Default ps name columns truncate long login names.
            user_threads = sum(int(line) for line in out.splitlines() if line.strip())
        except Exception:
            pass
    user_thread_limit = None
    try:
        import resource
        soft_lim, _ = resource.getrlimit(resource.RLIMIT_NPROC)
        user_thread_limit = 0 if soft_lim == resource.RLIM_INFINITY else int(soft_lim)
    except Exception:
        pass
    return {
        "free_ram_mb": free_ram,
        "total_ram_mb": total_ram,
        "loadavg": loadavg,
        "cores": cores,
        "user_threads": user_threads,
        "user_thread_limit": user_thread_limit,
    }


def _ps_tree_snapshot():
    """Return (children_map, rss_kb_map, pcpu_map, stat_map, pgid_map)."""
    children = {}
    rss_kb = {}
    pcpu = {}
    stat_map = {}
    pgid_map = {}
    try:
        out = subprocess.check_output(
            # CentOS 7 treats everything after the first '=' as a header.
            ["ps", "-eo", "pid,ppid,pgid,rss,pcpu,stat", "--no-headers"],
            stderr=subprocess.DEVNULL,
            timeout=4,
        ).decode("utf-8", "replace")
    except Exception:
        return _proc_tree_fallback()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            pgid = int(parts[2])
            rss = int(parts[3])
            cpu = float(parts[4])
            st = parts[5]
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        rss_kb[pid] = rss
        pcpu[pid] = cpu
        stat_map[pid] = st
        pgid_map[pid] = pgid
    return children, rss_kb, pcpu, stat_map, pgid_map


def _descendants_of(roots, children):
    visited = set()
    stack = list(roots)
    while stack:
        pid = stack.pop()
        if pid in visited:
            continue
        visited.add(pid)
        for child in children.get(pid, ()):
            if child not in visited:
                stack.append(child)
    return visited


def _sum_pss_kb(pids):
    total_kb = 0
    found = False
    for pid in pids:
        path = "/proc/%d/smaps_rollup" % int(pid)
        try:
            with open(path, "r") as handle:
                for line in handle:
                    if line.startswith("Pss:"):
                        total_kb += int(line.split()[1])
                        found = True
                        break
        except OSError:
            continue
    return total_kb if found else None


class LeaseAgent(object):
    def __init__(self, lease_dir, broker_lock, idle_timeout_s, nvidia_smi="", nvidia_ld_path=""):
        self.lease_dir = lease_dir
        self.broker_lock = broker_lock
        self.idle_timeout_s = max(15.0, float(idle_timeout_s))
        self.nvidia_smi = str(nvidia_smi or "")
        self.nvidia_ld_path = str(nvidia_ld_path or "")
        self.req_dir = os.path.join(lease_dir, "requests")
        self.resp_dir = os.path.join(lease_dir, "responses")
        self.ready_path = os.path.join(lease_dir, "ready.json")
        self.heartbeat_path = os.path.join(lease_dir, "heartbeat.json")
        self.exiting_path = os.path.join(lease_dir, "exiting.json")
        self.tasks_state_path = os.path.join(lease_dir, "agent_tasks.json")
        self.hostname = socket.gethostname()
        self.slurm_job_id = str(os.environ.get("SLURM_JOB_ID") or "")
        self.cpuset_count = _cpuset_count()
        self.physical_gpus = _parse_gpu_indices(
            os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS") or ""
        )
        self.logical_cuda_devices = (
            _parse_logical_cuda_devices(os.environ.get("CUDA_VISIBLE_DEVICES"), len(self.physical_gpus))
            if self.physical_gpus else []
        )
        self.started_at = time.time()
        self.tasks = {}
        self.util_history = {}
        self.idle_since = self.started_at
        self.shutdown_requested = False
        os.makedirs(self.req_dir, exist_ok=True)
        os.makedirs(self.resp_dir, exist_ok=True)
        saved = _read_json(self.tasks_state_path, {})
        if isinstance(saved, dict):
            self.tasks = saved

    def _reap_children(self):
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
                if pid <= 0:
                    break
            except ChildProcessError:
                break
            except OSError:
                break

    def _save_tasks(self):
        _atomic_write_json(self.tasks_state_path, self.tasks)

    def _handle_launch(self, req):
        task_key = str(req.get("task_key") or "")
        if not task_key:
            return {"ok": False, "error": "missing task_key"}
        existing = self.tasks.get(task_key)
        if existing:
            return {
                "ok": True,
                "pid": existing["pid"],
                "pgid": existing["pgid"],
                "start_ticks": existing.get("start_ticks"),
                "started_at": existing["started_at"],
                "remote_now": time.time(),
                "slurm_job_id": self.slurm_job_id,
                "hostname": self.hostname,
                "gpu_idx": existing.get("gpu_idx"),
                "physical_gpus": list(self.physical_gpus),
                "reused_receipt": True,
            }
        cwd = str(req.get("cwd") or "")
        if not cwd or not os.path.isdir(cwd):
            return {"ok": False, "error": "cwd missing on %s: %s" % (self.hostname, cwd)}
        log_path = str(req.get("log_path") or "")
        status_path = str(req.get("exit_status_path") or "")
        status_token = str(req.get("exit_status_token") or "")
        wrapped_cmd = str(req.get("wrapped_cmd") or "")
        extra_env = req.get("env") or {}
        if not wrapped_cmd or not log_path:
            return {"ok": False, "error": "missing wrapped_cmd or log_path"}

        log_parent = os.path.dirname(log_path)
        if log_parent and not os.path.isdir(log_parent):
            os.makedirs(log_parent, exist_ok=True)
        if status_path:
            st_parent = os.path.dirname(status_path)
            if st_parent and not os.path.isdir(st_parent):
                os.makedirs(st_parent, exist_ok=True)
            try:
                os.unlink(status_path)
            except OSError:
                pass

        env = os.environ.copy()
        for k, v in extra_env.items():
            if v is None:
                env.pop(str(k), None)
            else:
                env[str(k)] = str(v)

        need_gpus = max(0, int(req.get("need_gpus") or 0))
        target_gpu_idx = req.get("target_gpu_idx")
        assigned_gpu_idx = None
        if need_gpus > 0:
            if len(self.physical_gpus) < need_gpus:
                return {
                    "ok": False,
                    "error": "lease on %s holds %d GPU(s), task requires %d"
                    % (self.hostname, len(self.physical_gpus), need_gpus),
                }
            if need_gpus == 1:
                pos = 0
                if target_gpu_idx is not None:
                    try:
                        t_idx = int(target_gpu_idx)
                        if t_idx in self.physical_gpus:
                            pos = self.physical_gpus.index(t_idx)
                    except (TypeError, ValueError):
                        pass
                assigned_gpu_idx = self.physical_gpus[pos]
                logical_dev = (
                    self.logical_cuda_devices[pos]
                    if pos < len(self.logical_cuda_devices)
                    else str(pos)
                )
                env["CUDA_VISIBLE_DEVICES"] = logical_dev
            else:
                assigned_gpu_idx = self.physical_gpus[0]
                devs = self.logical_cuda_devices[:need_gpus] or [str(i) for i in range(need_gpus)]
                env["CUDA_VISIBLE_DEVICES"] = ",".join(devs)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""

        started_at = time.time()
        try:
            with open(log_path, "wb") as log_fh, open(os.devnull, "rb") as devnull:
                proc = subprocess.Popen(
                    ["bash", "-c", wrapped_cmd],
                    cwd=cwd,
                    env=env,
                    stdin=devnull,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
        except Exception as exc:
            return {"ok": False, "error": "spawn failed on %s: %s" % (self.hostname, exc)}

        pid = int(proc.pid)
        _state, start_ticks = _proc_stat_info(pid)
        record = {
            "task_key": task_key,
            "task_id": str(req.get("task_id") or ""),
            "client_id": str(req.get("client_id") or ""),
            "pid": pid,
            "pgid": pid,
            "start_ticks": start_ticks,
            "started_at": started_at,
            "reserved_slots": max(1, int(req.get("reserved_slots") or 1)),
            "need_gpus": need_gpus,
            "gpu_idx": assigned_gpu_idx,
            "log_path": log_path,
            "exit_status_path": status_path,
            "exit_status_token": status_token,
        }
        self.tasks[task_key] = record
        self.idle_since = None
        self._save_tasks()
        return {
            "ok": True,
            "pid": pid,
            "pgid": pid,
            "start_ticks": start_ticks,
            "started_at": started_at,
            "remote_now": time.time(),
            "slurm_job_id": self.slurm_job_id,
            "hostname": self.hostname,
            "gpu_idx": assigned_gpu_idx,
            "physical_gpus": list(self.physical_gpus),
        }

    def _handle_kill(self, req):
        task_key = str(req.get("task_key") or "")
        pgids = [int(x) for x in (req.get("pgids") or []) if int(x) > 0]
        pids = [int(x) for x in (req.get("pids") or []) if int(x) > 0]
        rec = self.tasks.get(task_key)
        if rec:
            if rec.get("pgid") and int(rec["pgid"]) not in pgids:
                pgids.append(int(rec["pgid"]))
            if rec.get("pid") and int(rec["pid"]) not in pids:
                pids.append(int(rec["pid"]))

        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pgid in pgids:
                try:
                    os.killpg(pgid, sig)
                except OSError:
                    pass
            for pid in pids:
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
            self._reap_children()
            time.sleep(0.5 if sig == signal.SIGTERM else 0.4)
            self._reap_children()

        _children, _rss, _pcpu, stat_map, pgid_map = _ps_tree_snapshot()
        survivors = []
        for pgid in pgids:
            for pid, p_pgid in pgid_map.items():
                st = stat_map.get(pid, "")
                if p_pgid == pgid and st and st[0] not in ("Z", "X"):
                    survivors.append("pgid:%d(pid=%d)" % (pgid, pid))
                    break
        for pid in pids:
            st = stat_map.get(pid, "")
            if st and st[0] not in ("Z", "X"):
                survivors.append("pid:%d" % pid)

        if survivors:
            return {
                "ok": False,
                "rc": KILL_VERIFICATION_FAILED_RC,
                "error": "kill verification found surviving process identities: " + ", ".join(survivors),
            }
        if rec:
            rec["killed_at"] = time.time()
            self._save_tasks()
        return {"ok": True, "rc": 0, "message": "killed"}

    def _collect_task_telemetry(self, pid_vram_mb=None):
        self._reap_children()
        children, rss_kb, pcpu, stat_map, pgid_map = _ps_tree_snapshot()
        now = time.time()
        task_rows = {}
        active_count = 0
        active_slots = 0
        stale_keys = []

        for task_key, rec in list(self.tasks.items()):
            pid = int(rec.get("pid") or 0)
            pgid = int(rec.get("pgid") or 0)
            expected_ticks = rec.get("start_ticks")
            alive_root, identity_mismatch = _pid_is_live(pid, expected_ticks) if pid > 0 else (False, False)
            exit_status = _read_exit_status(rec.get("exit_status_path"), rec.get("exit_status_token"))
            alive_pids = []
            ram_mb = 0
            vram_mb = 0
            cpu_pct = 0.0
            if alive_root:
                tree = _descendants_of([pid], children)
                if pgid > 0:
                    for p, p_pgid in pgid_map.items():
                        if p_pgid == pgid:
                            tree.add(p)
                live_tree = [
                    p for p in tree
                    if (stat_map.get(p, "?")[:1] not in ("Z", "X"))
                ]
                if pid not in live_tree:
                    live_tree.insert(0, pid)
                alive_pids = sorted(live_tree)
                pss_kb = _sum_pss_kb(alive_pids)
                if pss_kb is not None:
                    ram_mb = int(round(pss_kb / 1024.0))
                else:
                    ram_mb = int(round(sum(rss_kb.get(p, 0) for p in alive_pids) / 1024.0))
                if pid_vram_mb:
                    vram_mb = int(sum(pid_vram_mb.get(p, 0) for p in alive_pids))
                cpu_pct = round(sum(pcpu.get(p, 0.0) for p in alive_pids), 2)
                active_count += 1
                active_slots += max(1, int(rec.get("reserved_slots") or 1))
            else:
                if "dead_since" not in rec:
                    rec["dead_since"] = now
                elif now - float(rec["dead_since"]) > 3600:
                    stale_keys.append(task_key)

            task_rows[task_key] = {
                "task_id": rec.get("task_id") or "",
                "client_id": rec.get("client_id") or "",
                "pid": pid,
                "pgid": pgid,
                "alive": bool(alive_root),
                "identity_mismatch": bool(identity_mismatch),
                "alive_pids": alive_pids,
                "vram_mb": vram_mb,
                "ram_mb": ram_mb,
                "pcpu": cpu_pct,
                "reserved_slots": max(1, int(rec.get("reserved_slots") or 1)),
                "gpu_idx": rec.get("gpu_idx"),
                "started_at": rec.get("started_at"),
                "exit_status": exit_status,
            }

        if stale_keys:
            for key in stale_keys:
                self.tasks.pop(key, None)
            self._save_tasks()

        if active_count > 0:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now

        return task_rows, active_count, active_slots

    def write_heartbeat(self):
        gpu_cards, pid_vram_mb, gpu_monitor_only = _gpu_metrics(
            self.nvidia_smi, self.nvidia_ld_path, self.physical_gpus
        )
        now = time.monotonic()
        for card in gpu_cards:
            samples = self.util_history.setdefault(card["idx"], [])
            samples.append((now, card["util_pct"]))
            samples[:] = [(ts, u) for ts, u in samples if ts >= now - 11]
            card["admission_util_pct"] = max(card["util_pct"], sum(u for _, u in samples) / len(samples))
        task_rows, active_count, active_slots = self._collect_task_telemetry(pid_vram_mb=pid_vram_mb)
        host = _host_metrics()
        payload = {
            "ts": time.time(),
            "hostname": self.hostname,
            "agent_pid": os.getpid(),
            "slurm_job_id": self.slurm_job_id,
            "cpuset_count": self.cpuset_count,
            "physical_gpus": list(self.physical_gpus),
            "logical_cuda_devices": list(self.logical_cuda_devices),
            "gpus": gpu_cards,
            "gpu_monitor_only": bool(gpu_monitor_only),
            "active_task_count": active_count,
            "active_slots": active_slots,
            "idle_since": self.idle_since,
            "idle_timeout_s": self.idle_timeout_s,
            "host": host,
            "tasks": task_rows,
        }
        _atomic_write_json(self.heartbeat_path, payload)
        return payload

    def process_requests(self):
        processed = False
        try:
            names = sorted(os.listdir(self.req_dir))
        except OSError:
            return False
        for name in names:
            if not name.endswith(".json") or name.startswith("."):
                continue
            req_path = os.path.join(self.req_dir, name)
            req = _read_json(req_path)
            if not isinstance(req, dict):
                try:
                    os.unlink(req_path)
                except OSError:
                    pass
                continue
            req_id = str(req.get("req_id") or name[:-5])
            op = str(req.get("op") or "")
            if op == "launch":
                resp = self._handle_launch(req)
            elif op == "kill":
                resp = self._handle_kill(req)
            elif op == "probe":
                hb = self.write_heartbeat()
                resp = {"ok": True, "heartbeat": hb}
            else:
                resp = {"ok": False, "error": "unknown op: %s" % op}
            resp["req_id"] = req_id
            resp["handled_at"] = time.time()
            _atomic_write_json(os.path.join(self.resp_dir, req_id + ".json"), resp)
            try:
                os.unlink(req_path)
            except OSError:
                pass
            processed = True
        return processed

    def _try_idle_exit(self):
        if self.idle_since is None:
            return False
        if time.time() - float(self.idle_since) < self.idle_timeout_s:
            return False
        lock_parent = os.path.dirname(self.broker_lock)
        if lock_parent and not os.path.isdir(lock_parent):
            os.makedirs(lock_parent, exist_ok=True)
        with open(self.broker_lock, "a+") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                # Re-check requests and live tasks while holding broker lock so
                # no concurrent launch can race into a shutting-down lease.
                if self.process_requests():
                    self.write_heartbeat()
                    return False
                _rows, active_count, _slots = self._collect_task_telemetry()
                if active_count > 0:
                    return False
                if self.idle_since is None or time.time() - float(self.idle_since) < self.idle_timeout_s:
                    return False
                _atomic_write_json(
                    self.exiting_path,
                    {
                        "ts": time.time(),
                        "reason": "idle_timeout",
                        "slurm_job_id": self.slurm_job_id,
                        "hostname": self.hostname,
                    },
                )
                return True
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _cleanup_old_responses(self):
        cutoff = time.time() - 300.0
        try:
            for name in os.listdir(self.resp_dir):
                if not name.endswith(".json"):
                    continue
                path = os.path.join(self.resp_dir, name)
                try:
                    if os.stat(path).st_mtime < cutoff:
                        os.unlink(path)
                except OSError:
                    pass
        except OSError:
            pass

    def run(self):
        def _on_signal(_signum, _frame):
            self.shutdown_requested = True

        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)

        ready = {
            "ts": self.started_at,
            "hostname": self.hostname,
            "agent_pid": os.getpid(),
            "slurm_job_id": self.slurm_job_id,
            "cpuset_count": self.cpuset_count,
            "physical_gpus": list(self.physical_gpus),
            "logical_cuda_devices": list(self.logical_cuda_devices),
        }
        _atomic_write_json(self.ready_path, ready)
        self.write_heartbeat()
        last_hb = time.monotonic()
        last_gc = last_hb

        while not self.shutdown_requested:
            did_work = self.process_requests()
            now_mono = time.monotonic()
            if did_work or now_mono - last_hb >= HEARTBEAT_INTERVAL_S:
                self.write_heartbeat()
                last_hb = now_mono
            if now_mono - last_gc >= 60.0:
                self._cleanup_old_responses()
                last_gc = now_mono
            if self._try_idle_exit():
                break
            time.sleep(POLL_INTERVAL_S)

        if self.shutdown_requested:
            _atomic_write_json(
                self.exiting_path,
                {
                    "ts": time.time(),
                    "reason": "signal",
                    "slurm_job_id": self.slurm_job_id,
                    "hostname": self.hostname,
                },
            )


''' + Path(__file__).with_name("step_agent.py").read_text(encoding="utf-8") + r'''

def main():
    parser = argparse.ArgumentParser(description="Scheduleurm Slurm lease agent")
    parser.add_argument("--lease-dir", required=True)
    parser.add_argument("--broker-lock", required=True)
    parser.add_argument("--idle-timeout-s", type=float, default=180.0)
    parser.add_argument("--nvidia-smi", default="")
    parser.add_argument("--nvidia-ld-path", default="")
    parser.add_argument("--batch-step", action="store_true")
    args = parser.parse_args()
    agent = (BatchStepAgent if args.batch_step else LeaseAgent)(
        args.lease_dir,
        args.broker_lock,
        args.idle_timeout_s,
        nvidia_smi=args.nvidia_smi,
        nvidia_ld_path=args.nvidia_ld_path,
    )
    if args.batch_step:
        agent.attach()
    agent.run()


if __name__ == "__main__":
    main()
'''

LEASE_AGENT_SHA256 = hashlib.sha256(LEASE_AGENT_SOURCE.encode("utf-8")).hexdigest()

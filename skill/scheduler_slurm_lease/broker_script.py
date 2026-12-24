"""Pure-Python 3.6+ Slurm lease broker CLI executed on the login node via normal SSH."""

from __future__ import annotations

import hashlib
from pathlib import Path


LEASE_BROKER_SOURCE = r'''#!/usr/bin/env python3
"""Scheduleurm Slurm lease broker running on the login node (zero sudo).

Coordinates shared Slurm CPU leases across multiple local Scheduleurm clients
sharing one cluster account via an NFS directory and flock.
"""

from __future__ import print_function

import argparse
import fcntl
import glob
import json
import math
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time


HEARTBEAT_STALE_S = 30.0
RESERVATION_STALE_S = 90.0
DEAD_LEASE_RETAIN_S = 1800.0
DEFAULT_CHUNK_LADDER = (8, 16, 24)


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


def _nfs_refresh_dir(dirpath):
    """Force Linux NFS client directory/negative-dentry revalidation."""
    if not dirpath:
        return set()
    try:
        return set(os.listdir(dirpath))
    except OSError:
        return set()


def _finite_nonneg_float(value, default=0.0):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed < 0.0:
        return default
    return parsed


def _freshest_host_loadavg(node_leases, fallback):
    loadavg = _finite_nonneg_float(fallback, 0.0)
    freshest_ts = 0.0
    for lease in node_leases or []:
        hb = lease.get("heartbeat") or {}
        ts = _finite_nonneg_float(hb.get("ts"), 0.0)
        host = hb.get("host")
        if ts > freshest_ts and isinstance(host, dict) and host.get("loadavg") is not None:
            freshest_ts = ts
            loadavg = _finite_nonneg_float(host.get("loadavg"), loadavg)
    return loadavg


def _load_pending_cpus(node_leases, now, cpus_per_slot):
    """Estimate CPU slots from recently launched/starting leases not yet in 1-min loadavg."""
    pending = 0.0
    unit = max(1, int(cpus_per_slot or 1))
    for lease in node_leases or []:
        if not (lease.get("healthy") or lease.get("starting")):
            continue
        if lease.get("starting") or lease.get("slurm_state") != "RUNNING":
            pending += max(0, int(lease.get("slots_used") or 0)) * unit
            continue
        hb_tasks = (lease.get("heartbeat") or {}).get("tasks") or {}
        reservations = lease.get("reservations") or {}
        for key, raw_slots in (lease.get("active_keys") or {}).items():
            key_s = str(key)
            hb_row = hb_tasks.get(key_s) if isinstance(hb_tasks, dict) else None
            res = reservations.get(key_s) if isinstance(reservations, dict) else None
            if (isinstance(hb_row, dict) and hb_row.get("external")) or key_s.endswith(".batch"):
                continue
            if isinstance(res, dict) and str(res.get("task_id") or "").endswith(".batch"):
                continue
            slots = max(1, int(raw_slots or 1)) * unit
            if not isinstance(hb_row, dict):
                pending += slots
                continue
            reserved_at = _finite_nonneg_float((res or {}).get("reserved_at"), 0.0)
            if reserved_at > 0.0:
                age = now - reserved_at
                if 0.0 <= age < 180.0:
                    pending += slots * math.exp(-age / 60.0)
    return pending


def _slurm_bin(slurm_bin_dir, name):
    if slurm_bin_dir:
        candidate = os.path.join(slurm_bin_dir, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which(name)
    if found:
        return found
    for candidate in sorted(glob.glob("/cm/shared/apps/slurm/*/bin/" + name), reverse=True):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return name


def _run_cmd(args, timeout=15):
    proc = subprocess.run(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", "replace"),
        proc.stderr.decode("utf-8", "replace"),
    )


def _parse_tres_gpu(tres_text):
    text = str(tres_text or "").strip()
    if not text or text.lower() in ("(null)", "n/a", "none"):
        return 0
    generic = None
    typed_sum = 0
    for item in text.split(","):
        part = item.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip().lower()
        try:
            count = int(v.strip())
        except ValueError:
            continue
        if k == "gres/gpu":
            generic = count
        elif k.startswith("gres/gpu:"):
            typed_sum += count
    if generic is not None:
        return max(0, generic)
    return max(0, typed_sum)


def _parse_node_gres_gpu(gres_text):
    text = str(gres_text or "").strip()
    if not text or text.lower() in ("(null)", "n/a", "none"):
        return 0
    total = 0
    for item in text.split(","):
        part = re.sub(r"\([^)]*\)", "", item.strip())
        bits = [b.strip() for b in part.split(":") if b.strip()]
        if not bits:
            continue
        if bits[0].lower() == "gpu" or bits[0].lower() == "gres/gpu":
            try:
                total += int(bits[-1])
            except ValueError:
                pass
    return max(0, total)


def _parse_squeue_gres_gpu(gres_text):
    text = str(gres_text or "").strip()
    if not text or text.lower() in ("(null)", "n/a", "none"):
        return 0
    total = 0
    for item in text.split(","):
        part = re.sub(r"\([^)]*\)", "", item.strip())
        bits = [b.strip() for b in part.split(":") if b.strip()]
        if len(bits) >= 2 and (bits[0].lower() in ("gpu", "gres/gpu") or bits[0].lower().endswith("/gpu")):
            try:
                total += int(bits[-1])
            except ValueError:
                pass
    return max(0, total)


def _slurm_freemem_excludes_cache(version_text):
    """Return True for Slurm < 20.11 where scontrol FreeMem reports MemFree."""
    parts = []
    for token in str(version_text or "").strip().split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
        if len(parts) >= 2:
            break
    if len(parts) < 2:
        return False
    return (parts[0], parts[1]) < (20, 11)


_HOST_MEM_CACHE_TTL_S = 180.0


def _host_mem_cache_paths(lease_root):
    return (
        os.path.join(lease_root, "host_mem_cache.json"),
        os.path.join(lease_root, ".host_mem_cache.lock"),
    )


def _read_host_mem_cache(lease_root, now, ttl_s=_HOST_MEM_CACHE_TTL_S):
    cache_path, _ = _host_mem_cache_paths(lease_root)
    raw = _read_json(cache_path, {})
    if not isinstance(raw, dict):
        return {}
    fresh = {}
    for node_name, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        try:
            ts = float(entry.get("ts") or 0.0)
            free_mb = int(entry.get("free_ram_mb") or 0)
            total_mb = int(entry.get("total_ram_mb") or 0)
        except (TypeError, ValueError):
            continue
        if free_mb > 0 and ts > 0.0 and (now - ts) <= ttl_s:
            fresh[str(node_name)] = {
                "free_ram_mb": free_mb,
                "total_ram_mb": total_mb,
                "ts": ts,
            }
    return fresh


def _record_host_mem_cache(lease_root, updates, now, ttl_s=_HOST_MEM_CACHE_TTL_S):
    if not updates:
        return
    os.makedirs(lease_root, exist_ok=True)
    cache_path, lock_path = _host_mem_cache_paths(lease_root)
    try:
        with open(lock_path, "a+") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                cur = _read_host_mem_cache(lease_root, now, ttl_s=ttl_s)
                changed = False
                for node_name, row in updates.items():
                    free_mb = int(row.get("free_ram_mb") or 0)
                    total_mb = int(row.get("total_ram_mb") or 0)
                    if free_mb <= 0:
                        continue
                    prev = cur.get(node_name)
                    if (
                        prev is None
                        or (now - prev["ts"]) >= 15.0
                        or abs(prev["free_ram_mb"] - free_mb) >= 256
                    ):
                        cur[node_name] = {
                            "free_ram_mb": free_mb,
                            "total_ram_mb": total_mb,
                            "ts": now,
                        }
                        changed = True
                if changed:
                    _atomic_write_json(cache_path, cur)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _release_task_in_lease(broker_lock, lease_dir, task_key):
    try:
        with open(broker_lock, "a+") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                tpath = os.path.join(lease_dir, "tasks.json")
                reservations = _read_json(tpath, {})
                if isinstance(reservations, dict) and task_key in reservations:
                    reservations.pop(task_key, None)
                    _atomic_write_json(tpath, reservations)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _query_slurm_nodes(slurm_bin_dir, wanted_nodes):
    wanted = set(wanted_nodes)
    rc, out, err = _run_cmd([_slurm_bin(slurm_bin_dir, "scontrol"), "-o", "show", "nodes"], timeout=15)
    if rc != 0:
        raise RuntimeError("scontrol show nodes failed (rc=%d): %s" % (rc, err.strip()[:200]))
    nodes = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        fields = {}
        for token in line.split():
            if "=" in token:
                k, v = token.split("=", 1)
                fields[k] = v
        name = fields.get("NodeName")
        if not name or (wanted and name not in wanted):
            continue
        def _int(key, default=0):
            try:
                return int(fields.get(key, default))
            except (TypeError, ValueError):
                return default
        def _float(key, default=0.0):
            try:
                return float(fields.get(key, default))
            except (TypeError, ValueError):
                return default
        total_cpus = _int("CPUTot", 0)
        alloc_cpus = _int("CPUAlloc", 0)
        total_gpus = _parse_tres_gpu(fields.get("CfgTRES")) or _parse_node_gres_gpu(fields.get("Gres"))
        alloc_gpus = _parse_tres_gpu(fields.get("AllocTRES"))
        state_raw = str(fields.get("State") or "UNKNOWN")
        slurm_version = str(fields.get("Version") or "").strip()
        base_state = state_raw.split("+")[0].split("*")[0].upper()
        up = base_state in ("IDLE", "MIXED", "ALLOCATED", "COMPLETING") and "DRAIN" not in state_raw.upper() and "DOWN" not in state_raw.upper()
        nodes[name] = {
            "name": name,
            "state": state_raw,
            "up": up,
            "slurm_version": slurm_version,
            "slurm_freemem_excludes_cache": _slurm_freemem_excludes_cache(slurm_version),
            "slurm_total_cpus": total_cpus,
            "slurm_alloc_cpus": alloc_cpus,
            "slurm_idle_cpus": max(0, total_cpus - alloc_cpus),
            "slurm_total_gpus": total_gpus,
            "slurm_alloc_gpus": alloc_gpus,
            "slurm_idle_gpus": max(0, total_gpus - alloc_gpus),
            "loadavg": _float("CPULoad", 0.0),
            "total_ram_mb": _int("RealMemory", 0),
            "free_ram_mb": _int("FreeMem", 0),
        }
    return nodes


def _query_user_jobs(slurm_bin_dir, user):
    args = [
        _slurm_bin(slurm_bin_dir, "squeue"),
        "-h",
        "-u",
        user,
        "-t",
        "RUNNING,PENDING,CONFIGURING,COMPLETING,SUSPENDED",
        "-o",
        "%i|%T|%N|%C|%j|%q|%R|%b",
    ]
    rc, out, err = _run_cmd(args, timeout=15)
    if rc != 0:
        raise RuntimeError("squeue failed (rc=%d): %s" % (rc, err.strip()[:200]))
    jobs = {}
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|", 7)
        if len(parts) < 6:
            continue
        job_id = parts[0].strip()
        try:
            cpus = int(parts[3].strip() or 0)
        except ValueError:
            cpus = 0
        gpus = _parse_squeue_gres_gpu(parts[7]) if len(parts) > 7 else 0
        jobs[job_id] = {
            "job_id": job_id,
            "state": parts[1].strip().upper(),
            "node": parts[2].strip(),
            "cpus": cpus,
            "gpus": gpus,
            "name": parts[4].strip(),
            "qos": parts[5].strip(),
            "reason": parts[6].strip() if len(parts) > 6 else "",
        }
    return jobs


def _current_user():
    user = os.environ.get("USER") or ""
    if user:
        return user
    import pwd
    return pwd.getpwuid(os.getuid()).pw_name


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


def _lease_active_slots(lease_dir, hb, now):
    """Compute slots currently occupied in a lease across heartbeat + fresh reservations."""
    active_by_key = {}
    hb_tasks = (hb or {}).get("tasks") or {}
    if isinstance(hb_tasks, dict):
        for key, row in hb_tasks.items():
            if isinstance(row, dict) and row.get("alive"):
                active_by_key[str(key)] = max(1, int(row.get("reserved_slots") or 1))
    reservations = _read_json(os.path.join(lease_dir, "tasks.json"), {})
    if isinstance(reservations, dict):
        hb_ts = float((hb or {}).get("ts") or 0.0)
        for key, res in reservations.items():
            if not isinstance(res, dict):
                continue
            key_s = str(key)
            if key_s in active_by_key:
                continue
            # Keep newly submitted reservation until heartbeat has observed it
            # (or reservation grace window expires).
            reserved_at = float(res.get("reserved_at") or 0.0)
            if key_s in hb_tasks:
                # Heartbeat already knows this task and reports alive=False.
                continue
            if now - reserved_at <= RESERVATION_STALE_S and (hb_ts <= reserved_at + 10.0):
                active_by_key[key_s] = max(1, int(res.get("reserved_slots") or 1))
    return sum(active_by_key.values()), active_by_key, reservations if isinstance(reservations, dict) else {}


def _scan_leases(lease_root, user_jobs, now, prune_dead=False):
    leases_base = os.path.join(lease_root, "leases")
    if not os.path.isdir(leases_base):
        return []
    found = []
    for name in sorted(os.listdir(leases_base)):
        if name.startswith("."):
            continue
        ldir = os.path.join(leases_base, name)
        if not os.path.isdir(ldir):
            continue
        _nfs_refresh_dir(ldir)
        meta = _read_json(os.path.join(ldir, "meta.json"))
        if not isinstance(meta, dict):
            if prune_dead and re.fullmatch(r"step-\d+-[a-f0-9]{12}", name):
                failed = _read_json(os.path.join(ldir, "failed.json"), {})
                if failed and now - failed.get("ts", now) > DEAD_LEASE_RETAIN_S:
                    shutil.rmtree(ldir, ignore_errors=True)
            continue
        job_id = str(meta.get("slurm_job_id") or "")
        job_info = user_jobs.get(job_id)
        exiting = os.path.exists(os.path.join(ldir, "exiting.json"))
        ready = _read_json(os.path.join(ldir, "ready.json"))
        hb = _read_json(os.path.join(ldir, "heartbeat.json"))
        hb_ts = float((hb or {}).get("ts") or 0.0)
        hb_age = (now - hb_ts) if hb_ts > 0 else None
        slurm_state = (job_info or {}).get("state") or "GONE"
        healthy = (
            job_info is not None
            and slurm_state == "RUNNING"
            and not exiting
            and ready is not None
            and hb_age is not None
            and hb_age <= HEARTBEAT_STALE_S
        )
        starting = (
            job_info is not None
            and slurm_state in ("PENDING", "CONFIGURING", "RUNNING")
            and not exiting
            and not healthy
            and (now - float(meta.get("created_at") or 0.0)) <= 30.0
        )
        slots_total = max(1, int(meta.get("slots_total") or 1))
        if healthy or starting:
            used_slots, active_keys, reservations = _lease_active_slots(ldir, hb, now)
            free_slots = max(0, slots_total - used_slots)
        else:
            used_slots, active_keys, free_slots, reservations = 0, {}, 0, {}
        active_rows = {k: reservations.get(k) or {} for k in active_keys}
        phase_groups = set(str(row.get("gpu_phase_group") or "") for row in active_rows.values())
        hb_tasks = (hb or {}).get("tasks") or {}
        if meta.get("allocation_id") and (not meta.get("batch_client")
                or not _enough_batch_time(meta.get("batch_end"), now)):
            free_slots = 0  # retire legacy or expiring steps without disrupting children
        peak_budget = sum(max(int(r.get("est_vram_mb") or 0),
                              int((hb_tasks.get(k) or {}).get("peak_vram_mb") or 0))
                          for k, r in active_rows.items())
        entry = {
            "lease_id": str(meta.get("lease_id") or name),
            "lease_dir": ldir,
            "node": str(meta.get("node") or ""),
            "slurm_job_id": job_id,
            "slurm_step_id": meta.get("slurm_step_id"),
            "allocation_id": meta.get("allocation_id"),
            "batch_client": meta.get("batch_client"),
            "reserved_peak_mb": peak_budget,
            "slurm_state": slurm_state,
            "slurm_cpus": int(meta.get("slurm_cpus") or 0),
            "slurm_gpus": int(meta.get("slurm_gpus") or 0),
            "physical_gpus": list((hb or {}).get("physical_gpus") or (ready or {}).get("physical_gpus") or []),
            "gpu_cards": list((hb or {}).get("gpus") or []),
            "gpu_monitor_only": bool((hb or {}).get("gpu_monitor_only")),
            "lease_phase_group": next(iter(phase_groups)) if len(phase_groups) == 1 else "",
            "lease_phase_peak_mb": max([int(r.get("est_vram_mb") or 0) for r in active_rows.values()] or [0]),
            "lease_phase_peer_mb": max([int(r.get("gpu_phase_peer_mb") or 0) for r in active_rows.values()] or [0]),
            "pending_vram_mb": sum(int(r.get("est_vram_mb") or 0)
                                   for k, r in active_rows.items() if k not in hb_tasks),
            "pending_user_threads": sum(
                max(0, int(r.get("launch_user_thread_reserve") or 0))
                for k, r in active_rows.items()
                if (now - float(r.get("reserved_at") or 0.0)) <= 60.0
            ),
            "slots_total": slots_total,
            "slots_used": used_slots,
            "slots_free": free_slots,
            "qos": str(meta.get("qos") or ""),
            "exiting": exiting,
            "healthy": healthy,
            "starting": starting,
            "heartbeat_age_s": round(hb_age, 2) if hb_age is not None else None,
            "heartbeat": hb,
            "active_keys": active_keys,
            "reservations": reservations,
            "created_at": float(meta.get("created_at") or 0.0),
        }
        if prune_dead and job_info is None:
            age = now - max(entry["created_at"], hb_ts)
            if age > DEAD_LEASE_RETAIN_S:
                try:
                    shutil.rmtree(ldir, ignore_errors=True)
                except Exception:
                    pass
                continue
        found.append(entry)
    return found


def _send_agent_request(lease_dir, payload, timeout_s=15.0):
    req_id = "%s_%s" % (int(time.time() * 1000), secrets.token_hex(6))
    payload = dict(payload)
    payload["req_id"] = req_id
    resp_dir = os.path.join(lease_dir, "responses")
    req_path = os.path.join(lease_dir, "requests", req_id + ".json")
    resp_name = req_id + ".json"
    resp_path = os.path.join(resp_dir, resp_name)
    _atomic_write_json(req_path, payload)
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    while time.monotonic() < deadline:
        names = _nfs_refresh_dir(resp_dir)
        if resp_name in names:
            resp = _read_json(resp_path)
            if isinstance(resp, dict):
                try:
                    os.unlink(resp_path)
                except OSError:
                    pass
                return resp
        if "exiting.json" in _nfs_refresh_dir(lease_dir):
            return {"ok": False, "error": "lease_exiting"}
        time.sleep(0.15)
    try:
        os.unlink(req_path)
    except OSError:
        pass
    return {"ok": False, "error": "lease agent request timed out after %.1fs" % timeout_s}


def _choose_lease_cpus(
    *,
    need_slurm_cpus,
    slurm_idle_cpus,
    qos_remaining_cpus,
    existing_node_lease_count,
    chunk_cpus,
    max_lease_cpus,
):
    ceiling = slurm_idle_cpus
    if qos_remaining_cpus is not None:
        ceiling = min(ceiling, qos_remaining_cpus)
    if max_lease_cpus > 0:
        ceiling = min(ceiling, max_lease_cpus)
    if ceiling < need_slurm_cpus:
        return 0
    if existing_node_lease_count < len(DEFAULT_CHUNK_LADDER):
        ladder_target = max(chunk_cpus, DEFAULT_CHUNK_LADDER[existing_node_lease_count])
    else:
        ladder_target = max(chunk_cpus, DEFAULT_CHUNK_LADDER[-1])
    target = max(need_slurm_cpus, ladder_target)
    return min(ceiling, target)


def _submit_lease_job(
    *,
    lease_root,
    slurm_bin_dir,
    node,
    partition,
    qos,
    alloc_cpus,
    slots_total,
    idle_timeout_s,
    walltime,
    agent_python,
    alloc_gpus=0,
    gpu_gres="gpu",
    nvidia_smi="",
    nvidia_ld_path="",
):
    alloc_gpus = max(0, int(alloc_gpus or 0))
    lease_id = "%s_%s_%s" % (node, int(time.time()), secrets.token_hex(4))
    lease_dir = os.path.join(lease_root, "leases", lease_id)
    os.makedirs(os.path.join(lease_dir, "requests"), exist_ok=True)
    os.makedirs(os.path.join(lease_dir, "responses"), exist_ok=True)
    agent_path = os.path.join(lease_root, "lease_agent.py")
    broker_lock = os.path.join(lease_root, ".broker.lock")
    slurm_log = os.path.join(lease_dir, "slurm.log")

    extra_agent_args = ""
    if nvidia_smi:
        extra_agent_args += " --nvidia-smi %s" % shlex.quote(nvidia_smi)
    if nvidia_ld_path:
        extra_agent_args += " --nvidia-ld-path %s" % shlex.quote(nvidia_ld_path)

    py_selector = (
        "PY=$(command -v python3 || command -v %s || command -v python); "
        "exec \"$PY\" %s --lease-dir %s --broker-lock %s --idle-timeout-s %s%s"
    ) % (
        shlex.quote(agent_python or "python3"),
        shlex.quote(agent_path),
        shlex.quote(lease_dir),
        shlex.quote(broker_lock),
        shlex.quote(str(int(idle_timeout_s))),
        extra_agent_args,
    )
    job_name = "sched-lease-%s-gpu" % node if alloc_gpus > 0 else "sched-lease-%s" % node
    cmd = [
        _slurm_bin(slurm_bin_dir, "sbatch"),
        "--parsable",
        "--partition=%s" % partition,
        "--nodelist=%s" % node,
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=%d" % int(alloc_cpus),
        "--job-name=%s" % job_name,
        "--output=%s" % slurm_log,
        "--error=%s" % slurm_log,
    ]
    if alloc_gpus > 0:
        cmd.append("--gres=%s:%d" % (gpu_gres or "gpu", alloc_gpus))
    if qos:
        cmd.append("--qos=%s" % qos)
    if walltime:
        cmd.append("--time=%s" % walltime)
    cmd.extend(["--wrap", py_selector])

    rc, out, err = _run_cmd(cmd, timeout=15)
    if rc != 0:
        shutil.rmtree(lease_dir, ignore_errors=True)
        return None, "sbatch failed (rc=%d): %s" % (rc, (err.strip() or out.strip())[:240])
    job_id = out.strip().split(";")[0].strip()
    if not job_id.isdigit():
        shutil.rmtree(lease_dir, ignore_errors=True)
        return None, "unexpected sbatch output: %s" % out.strip()[:160]

    meta = {
        "lease_id": lease_id,
        "node": node,
        "slurm_job_id": job_id,
        "partition": partition,
        "qos": qos,
        "slurm_cpus": int(alloc_cpus),
        "slurm_gpus": alloc_gpus,
        "slots_total": int(slots_total),
        "idle_timeout_s": float(idle_timeout_s),
        "created_at": time.time(),
    }
    _atomic_write_json(os.path.join(lease_dir, "meta.json"), meta)
    return meta, ""


def _wait_for_lease_ready(lease_dir, job_id, slurm_bin_dir, user, timeout_s=20.0):
    deadline = time.monotonic() + max(3.0, float(timeout_s))
    last_check = 0.0
    last_reason = ""
    while time.monotonic() < deadline:
        names = _nfs_refresh_dir(lease_dir)
        if "ready.json" in names and "heartbeat.json" in names:
            return True, ""
        now_m = time.monotonic()
        if now_m - last_check >= 2.0:
            last_check = now_m
            try:
                jobs = _query_user_jobs(slurm_bin_dir, user)
                jinfo = jobs.get(str(job_id))
                if jinfo is None:
                    if "ready.json" in _nfs_refresh_dir(lease_dir):
                        return True, ""
                    return False, "slurm lease job %s exited before ready" % job_id
                last_reason = "%s(%s)" % (jinfo.get("state"), jinfo.get("reason"))
            except Exception:
                pass
        time.sleep(0.25)
    # Timed out waiting for Slurm to start the lease -> cancel so we do not leak PENDING jobs.
    try:
        _run_cmd([_slurm_bin(slurm_bin_dir, "scancel"), str(job_id)], timeout=10)
    except Exception:
        pass
    return False, "slurm lease job %s did not start within %.0fs (%s)" % (job_id, timeout_s, last_reason or "pending")


''' + Path(__file__).with_name("discovery.py").read_text(encoding="utf-8") + r'''
''' + Path(__file__).with_name("step_broker.py").read_text(encoding="utf-8") + r'''

def cmd_probe(args):
    now = time.time()
    user = _current_user()
    slurm_nodes = _query_slurm_nodes(args.slurm_bin_dir, args.nodes)
    user_jobs = _query_user_jobs(args.slurm_bin_dir, user)
    leases = _scan_leases(args.lease_root, user_jobs, now, prune_dead=True)

    qos = args.qos or ""
    qos_cpus_used = sum(
        j["cpus"] for j in user_jobs.values()
        if not qos or j.get("qos") == qos
    )
    qos_gpus_used = sum(
        j.get("gpus", 0) for j in user_jobs.values()
        if not qos or j.get("qos") == qos
    )
    max_total_cpus = int(args.max_total_cpus or 0)
    qos_remaining_cpus = max(0, max_total_cpus - qos_cpus_used) if max_total_cpus > 0 else None
    max_total_gpus = int(getattr(args, "max_total_gpus", 0) or 0)
    qos_remaining_gpus = max(0, max_total_gpus - qos_gpus_used) if max_total_gpus > 0 else None
    # Zero disables the optional client budget. Slurm enforces MaxJobs.
    max_jobs = max(0, int(args.max_jobs or 0))
    jobs_remaining = max(0, max_jobs - len(user_jobs)) if max_jobs else None
    cpus_per_slot = max(1, int(args.cpus_per_slot or 1))
    gpu_vram_mb = max(0, int(getattr(args, "gpu_vram_mb", 0) or 0))

    leases_by_node = {}
    for l in leases:
        if l["healthy"]:
            leases_by_node.setdefault(l["node"], []).append(l)

    host_mem_cache = _read_host_mem_cache(args.lease_root, now)
    host_mem_updates = {}
    out_nodes = {}
    for name in args.nodes:
        snode = slurm_nodes.get(name)
        if not snode:
            out_nodes[name] = {
                "name": name,
                "alive": False,
                "error": "node %s missing from scontrol show nodes" % name,
            }
            continue
        if not snode["up"]:
            out_nodes[name] = {
                "name": name,
                "alive": False,
                "error": "slurm node state=%s" % snode["state"],
            }
            continue
        node_leases = leases_by_node.get(name, [])
        cpu_leases = [l for l in node_leases if int(l.get("slurm_gpus") or 0) == 0]
        gpu_leases = [l for l in node_leases if int(l.get("slurm_gpus") or 0) > 0]
        parents = []
        if (getattr(args, "batch_steps", False) and cpus_per_slot == 1
                and snode.get("slurm_alloc_gpus", 0) > len(gpu_leases)):
            try:
                parents = _batch_candidates(args, user_jobs, user, name,
                                            {l["slurm_job_id"] for l in node_leases})
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
                print("batch step discovery unavailable: %s" % exc, file=sys.stderr)
        lease_slots_total = sum(l["slots_total"] for l in node_leases)
        lease_slots_used = sum(l["slots_used"] for l in node_leases)
        lease_slots_free = sum(l["slots_free"] for l in node_leases)
        expand_cpus = snode["slurm_idle_cpus"]
        if qos_remaining_cpus is not None:
            expand_cpus = min(expand_cpus, qos_remaining_cpus)
        expandable_slots = 0 if jobs_remaining == 0 else expand_cpus // cpus_per_slot
        # Aggregate physical budget. CPU/GPU eligibility is checked separately
        # against the corresponding per-job lists, including at the job limit.
        free_slots = lease_slots_free + expandable_slots

        expand_gpus = int(snode.get("slurm_idle_gpus") or 0)
        if qos_remaining_gpus is not None:
            expand_gpus = min(expand_gpus, qos_remaining_gpus)
        expand_gpus = min(expand_gpus, expand_cpus // cpus_per_slot)
        if jobs_remaining is not None:
            expand_gpus = min(expand_gpus, jobs_remaining)

        lease_gpu_cards = []
        for l in gpu_leases:
            cards = l.get("gpu_cards") or []
            if cards:
                for c in cards:
                    card = dict(c)
                    card["lease_id"] = l["lease_id"]
                    card["slurm_job_id"] = l["slurm_job_id"]
                    card["lease_slots_free"] = l["slots_free"]
                    card["batch_client"] = l.get("batch_client")
                    card["slurm_step_id"] = l.get("slurm_step_id")
                    if l["slurm_gpus"] == 1:
                        card["reserved_peak_mb"] = l.get("reserved_peak_mb", 0)
                    card["lease_task_count"] = len(l.get("active_keys") or {})
                    for key in ("lease_phase_group", "lease_phase_peak_mb", "lease_phase_peer_mb"):
                        card[key] = l.get(key)
                    if l.get("gpu_monitor_only"):
                        card["gpu_monitor_only"] = True
                    lease_gpu_cards.append(card)
            else:
                for phys_idx in (l.get("physical_gpus") or []):
                    lease_gpu_cards.append({
                        "idx": int(phys_idx),
                        "used_mb": 0,
                        "total_mb": gpu_vram_mb,
                        "free_mb": gpu_vram_mb,
                        "util_pct": 0,
                        "gpu_telemetry_unavailable": True,
                        "lease_id": l["lease_id"],
                        "slurm_job_id": l["slurm_job_id"],
                        "lease_slots_free": l["slots_free"],
                        "lease_task_count": len(l.get("active_keys") or {}),
                        "gpu_monitor_only": bool(l.get("gpu_monitor_only")),
                    })

        # Prefer freshest live lease heartbeat for host RAM/load/threads when available.
        freshest_host = None
        freshest_ts = 0.0
        for l in node_leases:
            hb = l.get("heartbeat") or {}
            ts = float(hb.get("ts") or 0.0)
            if ts > freshest_ts and isinstance(hb.get("host"), dict):
                freshest_ts = ts
                freshest_host = hb["host"]

        free_ram = snode["free_ram_mb"]
        total_ram = snode["total_ram_mb"]
        free_ram_source = "slurm_freemem"
        loadavg = _finite_nonneg_float(snode.get("loadavg"), 0.0)
        cores = snode["slurm_total_cpus"]
        user_threads = None
        user_thread_limit = None
        if freshest_host:
            if int(freshest_host.get("free_ram_mb") or 0) > 0:
                free_ram = int(freshest_host["free_ram_mb"])
                free_ram_source = "heartbeat_mem_available"
            if int(freshest_host.get("total_ram_mb") or 0) > 0:
                total_ram = int(freshest_host["total_ram_mb"])
            if freshest_host.get("loadavg") is not None:
                loadavg = _finite_nonneg_float(freshest_host.get("loadavg"), loadavg)
            if int(freshest_host.get("cores") or 0) > 0:
                cores = int(freshest_host["cores"])
            user_threads = freshest_host.get("user_threads")
            user_thread_limit = freshest_host.get("user_thread_limit")
            if free_ram_source == "heartbeat_mem_available":
                host_mem_updates[name] = {
                    "free_ram_mb": free_ram,
                    "total_ram_mb": total_ram,
                }
        elif name in host_mem_cache:
            cached_mem = host_mem_cache[name]
            free_ram = int(cached_mem["free_ram_mb"])
            if int(cached_mem.get("total_ram_mb") or 0) > 0 and total_ram <= 0:
                total_ram = int(cached_mem["total_ram_mb"])
            free_ram_source = "cached_mem_available"
        node_active_leases = [
            l for l in leases if l["node"] == name and (l["healthy"] or l["starting"])
        ]
        load_pending_cpus = round(_load_pending_cpus(node_active_leases, now, cpus_per_slot), 2)

        out_nodes[name] = {
            "name": name,
            "alive": True,
            "slurm_state": snode["state"],
            "slurm_total_cpus": snode["slurm_total_cpus"],
            "slurm_alloc_cpus": snode["slurm_alloc_cpus"],
            "slurm_idle_cpus": snode["slurm_idle_cpus"],
            "slurm_total_gpus": int(snode.get("slurm_total_gpus") or 0),
            "slurm_alloc_gpus": int(snode.get("slurm_alloc_gpus") or 0),
            "slurm_idle_gpus": int(snode.get("slurm_idle_gpus") or 0),
            "free_slots": free_slots,
            "lease_count": len(node_leases),
            "gpu_lease_count": len(gpu_leases),
            "lease_gpus_total": sum(int(l.get("slurm_gpus") or 0) for l in gpu_leases),
            "expandable_gpus": expand_gpus,
            "lease_gpu_cards": lease_gpu_cards,
            "batch_parents": parents,
            "lease_slots_total": lease_slots_total,
            "lease_slots_used": lease_slots_used,
            "lease_slots_free": lease_slots_free,
            "lease_free_by_job": [l["slots_free"] for l in cpu_leases],
            "gpu_lease_free_by_job": [l["slots_free"] for l in gpu_leases],
            "lease_job_ids": [l["slurm_job_id"] for l in node_leases],
            "expandable_slots": expandable_slots,
            "free_ram_mb": free_ram,
            "total_ram_mb": total_ram,
            "free_ram_source": free_ram_source,
            "slurm_version": snode.get("slurm_version") or "",
            "slurm_freemem_excludes_cache": bool(snode.get("slurm_freemem_excludes_cache")),
            "loadavg": loadavg,
            "load_pending_cpus": load_pending_cpus,
            "cores": cores,
            "user_threads": user_threads,
            "user_thread_limit": user_thread_limit,
        }

    _record_host_mem_cache(args.lease_root, host_mem_updates, now)
    result = {
        "ok": True,
        "ts": now,
        "user": user,
        "qos": qos,
        "qos_cpus_used": qos_cpus_used,
        "qos_max_total_cpus": max_total_cpus,
        "qos_remaining_cpus": qos_remaining_cpus,
        "qos_gpus_used": qos_gpus_used,
        "qos_max_total_gpus": max_total_gpus,
        "qos_remaining_gpus": qos_remaining_gpus,
        "user_slurm_jobs": len(user_jobs),
        "max_slurm_jobs": max_jobs,
        "jobs_remaining": jobs_remaining,
        "nodes": out_nodes,
    }
    print(json.dumps(result, separators=(",", ":")))


def _reserve_task_in_lease(lease_dir, task_key, req, task_slots, now):
    tpath = os.path.join(lease_dir, "tasks.json")
    reservations = _read_json(tpath, {})
    if not isinstance(reservations, dict):
        reservations = {}
    reservations[task_key] = {
        "task_id": str(req.get("task_id") or ""),
        "client_id": str(req.get("client_id") or ""),
        "reserved_slots": task_slots,
        "reserved_at": now,
        "est_vram_mb": int(req.get("est_vram_mb") or 0),
        "gpu_phase_group": str(req.get("gpu_phase_group") or ""),
        "gpu_phase_peer_mb": int(req.get("gpu_phase_peer_mb") or 0),
        "launch_user_thread_reserve": max(0, int(req.get("launch_user_thread_reserve") or 0)),
    }
    _atomic_write_json(tpath, reservations)


def _host_thread_pressure_error(node, node_leases, req):
    """Recheck host user thread headroom under the broker lock for CPU and GPU launches."""
    minimum = max(0, int(req.get("min_free_user_threads") or 0))
    ceiling = float(req.get("max_user_thread_fraction") or 0.0)
    if minimum <= 0 and ceiling <= 0.0:
        return ""
    freshest_ts = 0.0
    freshest_host = None
    pending_threads = 0
    has_healthy = False
    for lease in node_leases:
        pending_threads += max(0, int(lease.get("pending_user_threads") or 0))
        if lease.get("healthy"):
            has_healthy = True
            hb = lease.get("heartbeat") or {}
            ts = float(hb.get("ts") or 0.0)
            if ts > freshest_ts and isinstance(hb.get("host"), dict):
                freshest_ts = ts
                freshest_host = hb["host"]
    req_reserve = max(0, int(req.get("launch_user_thread_reserve") or 0))
    used = (freshest_host or {}).get("user_threads")
    limit = (freshest_host or {}).get("user_thread_limit")
    if used is None or limit is None:
        if has_healthy and freshest_host is not None and limit is not None and int(limit) > 0:
            return (
                "slurm_lease_capacity: user thread telemetry unavailable on %s "
                "(limit=%d)" % (node, int(limit))
            )
        default_limit = max(0, int(req.get("default_user_thread_limit") or 0))
        if default_limit > 0 and (pending_threads > 0 or req_reserve > 0):
            projected = pending_threads + req_reserve
            if (minimum > 0 and default_limit - projected < minimum) or (
                ceiling > 0.0 and projected >= ceiling * default_limit
            ):
                return (
                    "slurm_lease_capacity: cold-wave user thread budget on %s "
                    "(pending=%d+%d/%d, reserve=%d)"
                    % (node, pending_threads, req_reserve, default_limit, minimum)
                )
        return ""
    used = int(used)
    limit = int(limit)
    if limit <= 0:
        return ""
    effective_used = used + pending_threads
    if (minimum > 0 and limit - effective_used < minimum) or (
        ceiling > 0.0 and effective_used >= ceiling * limit
    ):
        return (
            "slurm_lease_capacity: user thread pressure on %s "
            "(used=%d+pending=%d/%d, reserve=%d)"
            % (node, used, pending_threads, limit, minimum)
        )
    return ""


''' + Path(__file__).with_name("phase_budget.py").read_text(encoding="utf-8") + r'''

def _gpu_memory_fits(lease, req):
    """Recheck telemetry while holding the shared broker lock."""
    if lease.get("gpu_monitor_only"):
        return False
    if lease.get("batch_client") and lease["batch_client"] != req.get("client_id"):
        return False
    minimum = int(req.get("min_free_user_threads") or 0)
    ceiling = float(req.get("max_user_thread_fraction") or 0)
    if minimum or ceiling:
        host = (lease.get("heartbeat") or lease).get("host") or {}
        used = host.get("user_threads")
        limit = host.get("user_thread_limit")
        if used is None or limit is None:
            return False
        if limit > 0 and (limit - used < minimum or (ceiling and used >= ceiling * limit)):
            return False
    allocated = lease.get("physical_gpus") or []
    cards = {c["idx"]: c for c in lease.get("gpu_cards") or []}
    target = req.get("target_gpu_idx")
    count = int(req.get("need_gpus") or 1)
    selected = [target] if count == 1 and target in allocated else allocated[:count]
    if len(selected) < count:
        return False
    for idx in selected:
        card = cards.get(idx)
        if not card or card.get("util_pct") is None or card.get("gpu_telemetry_unavailable"):
            return False
        threshold = req.get("gpu_util_limit")
        util = max(card["util_pct"], card.get("admission_util_pct", 0))
        if threshold is not None and (card.get("used_mb", 0) > 100 or lease.get("active_keys")) and util >= threshold:
            return False
        cost = phase_cost(req, len(lease.get("active_keys") or {}), lease.get("lease_phase_group"),
                          lease.get("lease_phase_peak_mb"), lease.get("lease_phase_peer_mb"),
                          int(card.get("total_mb") or 0))
        if cost < 0:
            return False
        required = cost + int(req.get("vram_margin_mb") or 0)
        total = int(card.get("total_mb") or (card.get("used_mb", 0) + card.get("free_mb", 0)))
        if (len(allocated) == 1 and not lease.get("lease_phase_group")
                and int(lease.get("reserved_peak_mb") or 0) + required > total):
            return False
        if int(card.get("free_mb") or 0) - int(lease.get("pending_vram_mb") or 0) < required:
            return False
    return True


def cmd_launch(args):
    req = json.loads(sys.stdin.read())
    node = str(req["node"])
    task_key = str(req["task_key"])
    task_slots = max(1, int(req.get("reserved_slots") or 1))
    cpus_per_slot = max(1, int(req.get("cpus_per_slot") or 1))
    need_slurm_cpus = task_slots * cpus_per_slot
    need_gpus = max(0, int(req.get("need_gpus") or 0))
    raw_target_gpu = req.get("target_gpu_idx")
    try:
        target_gpu_idx = int(raw_target_gpu) if raw_target_gpu is not None else None
    except (TypeError, ValueError):
        target_gpu_idx = None
    gpu_gres = str(req.get("gpu_gres") or "gpu")
    gpu_lease_cpus = max(1, int(req.get("gpu_lease_cpus") or req.get("chunk_cpus") or 8))
    max_total_gpus = int(req.get("max_total_gpus") or 0)
    max_tasks_per_gpu = max(0, int(req.get("max_tasks_per_gpu") or 0))
    nvidia_smi = str(req.get("nvidia_smi") or "")
    nvidia_ld_path = str(req.get("nvidia_ld_path") or "")
    qos = str(req.get("qos") or "")
    partition = str(req.get("partition") or "cpu")
    max_total_cpus = int(req.get("max_total_cpus") or 0)
    max_jobs = max(0, int(req.get("max_jobs") or 0))
    chunk_cpus = max(1, int(req.get("chunk_cpus") or 8))
    max_lease_cpus = int(req.get("max_lease_cpus") or 48)
    idle_timeout_s = float(req.get("idle_timeout_s") or 180.0)
    walltime = str(req.get("walltime") or "")
    lease_start_timeout_s = float(req.get("lease_start_timeout_s") or 20.0)
    agent_python = str(req.get("agent_python") or "")
    user = _current_user()

    os.makedirs(args.lease_root, exist_ok=True)
    broker_lock = os.path.join(args.lease_root, ".broker.lock")

    chosen = None
    wait_lease = None
    new_meta = None

    if req.get("batch_parent"):
        try:
            req["target_lease_id"] = _start_step(args, req, user)
            req["new_gpu_lease"] = False
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            print(json.dumps({"ok": False, "error": "slurm_lease_capacity: %s" % exc}))
            return

    with open(broker_lock, "a+") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            now = time.time()
            user_jobs = _query_user_jobs(args.slurm_bin_dir, user)
            leases = _scan_leases(args.lease_root, user_jobs, now, prune_dead=False)

            # Idempotency: if this task_key is already running in a healthy lease, reuse it.
            for l in leases:
                if l["node"] == node and l["healthy"] and task_key in l["active_keys"]:
                    chosen = l
                    break

            snode = None
            if chosen is None and "physical_worker_limit" in req:
                # Recheck at the serialization point. Concurrent clients can
                # have planned from the same probe. Running leases are already
                # in CPUAlloc, pending requests still need their own debit.
                snode = _query_slurm_nodes(args.slurm_bin_dir, [node]).get(node)
                if not snode or not snode["up"]:
                    print(json.dumps({"ok": False, "error": "slurm node %s unavailable" % node}))
                    return
                committed = snode["slurm_alloc_cpus"]
                node_active_leases = []
                for l in leases:
                    if l["node"] != node or not (l["healthy"] or l["starting"]):
                        continue
                    node_active_leases.append(l)
                    if l["slurm_state"] == "RUNNING":
                        committed -= l["slots_free"] * cpus_per_slot
                    else:
                        committed += l["slots_used"] * cpus_per_slot
                committed = max(0, committed)
                host_loadavg = _freshest_host_loadavg(node_active_leases, snode.get("loadavg"))
                pending_load = _load_pending_cpus(node_active_leases, now, cpus_per_slot)
                observed_used = int(round(host_loadavg + pending_load))
                effective_used = max(committed, observed_used)
                remaining = max(0, int(req["physical_worker_limit"]) - effective_used)
                if task_slots > remaining:
                    print(json.dumps({"ok": False, "error":
                        "slurm_lease_capacity: need %d workers on %s (physical_free=%d, alloc=%d, load=%.1f)" %
                        (task_slots, node, remaining, committed, host_loadavg)}))
                    return

            if chosen is None:
                node_active_for_threads = [
                    l for l in leases
                    if l["node"] == node and (l["healthy"] or l["starting"])
                ]
                thread_err = _host_thread_pressure_error(node, node_active_for_threads, req)
                if thread_err:
                    print(json.dumps({"ok": False, "error": thread_err}))
                    return

            if chosen is None and need_gpus == 0:
                candidates = [
                    l for l in leases
                    if l["node"] == node and l["healthy"]
                    and int(l.get("slurm_gpus") or 0) == 0
                    and l["slots_free"] >= task_slots
                ]
                if candidates:
                    # Best-fit packing: pick the lease with smallest sufficient free slots.
                    candidates.sort(key=lambda l: (l["slots_free"], -l["slots_used"], l["created_at"]))
                    chosen = candidates[0]
                    _reserve_task_in_lease(chosen["lease_dir"], task_key, req, task_slots, now)

            if chosen is None and need_gpus == 0:
                starting_candidates = [
                    l for l in leases
                    if l["node"] == node and l.get("starting")
                    and int(l.get("slurm_gpus") or 0) == 0
                    and l["slots_free"] >= task_slots
                ]
                if starting_candidates:
                    starting_candidates.sort(key=lambda l: (l["slots_free"], l["created_at"]))
                    wait_lease = starting_candidates[0]
                    _reserve_task_in_lease(wait_lease["lease_dir"], task_key, req, task_slots, now)

            gpu_healthy = []
            if chosen is None and need_gpus > 0 and not req.get("new_gpu_lease"):
                target_lease = req.get("target_lease_id")
                gpu_healthy = [
                    l for l in leases
                    if l["node"] == node and l["healthy"]
                    and int(l.get("slurm_gpus") or 0) >= need_gpus
                    and l["slots_free"] >= task_slots
                    and (not target_lease or target_lease == l["lease_id"])
                    and (
                        max_tasks_per_gpu <= 0
                        or len(l.get("active_keys") or {}) < max_tasks_per_gpu * int(l.get("slurm_gpus") or 1)
                    )
                    and _gpu_memory_fits(l, req)
                ]
                # 1. Exact physical GPU match (multi-task GPU packing on chosen card).
                if target_gpu_idx is not None:
                    exact = [l for l in gpu_healthy if target_gpu_idx in (l.get("physical_gpus") or [])]
                    if exact:
                        exact.sort(key=lambda l: (len(l.get("active_keys") or {}), -l["slots_free"], l["created_at"]))
                        chosen = exact[0]
                # Do not let a stale selection change jobs, skip a per-card
                # admission decision or open a new allocation as a side effect.
                if target_lease and chosen is None:
                    print(json.dumps({"ok": False, "error":
                        "slurm_lease_capacity: selected GPU lease on %s changed, refresh placement" % node}))
                    return
                # 2. Prefer an existing lease for clients without a selected card.
                if chosen is None:
                    warm_idle = [l for l in gpu_healthy if target_gpu_idx is None or not l.get("active_keys")]
                    if warm_idle:
                        warm_idle.sort(key=lambda l: (len(l.get("active_keys") or {}), l["slurm_gpus"], l["created_at"]))
                        chosen = warm_idle[0]
                if chosen is not None:
                    _reserve_task_in_lease(chosen["lease_dir"], task_key, req, task_slots, now)

            if chosen is None and wait_lease is None:
                qos_cpus_used = sum(
                    j["cpus"] for j in user_jobs.values()
                    if not qos or j.get("qos") == qos
                )
                qos_remaining_cpus = max(0, max_total_cpus - qos_cpus_used) if max_total_cpus > 0 else None
                qos_gpus_used = sum(
                    j.get("gpus", 0) for j in user_jobs.values()
                    if not qos or j.get("qos") == qos
                )
                qos_remaining_gpus = max(0, max_total_gpus - qos_gpus_used) if max_total_gpus > 0 else None
                if snode is None:
                    snode = _query_slurm_nodes(args.slurm_bin_dir, [node]).get(node)
                if not snode or not snode["up"]:
                    print(json.dumps({
                        "ok": False,
                        "error": "slurm node %s unavailable (state=%s)" % (node, (snode or {}).get("state", "missing")),
                    }))
                    return

                can_expand_job = not max_jobs or len(user_jobs) < max_jobs
                can_expand_gpu = (
                    need_gpus == 0
                    or (
                        int(snode.get("slurm_idle_gpus") or 0) >= need_gpus
                        and (qos_remaining_gpus is None or qos_remaining_gpus >= need_gpus)
                    )
                )
                alloc_cpus = 0
                if can_expand_job and can_expand_gpu:
                    if need_gpus > 0:
                        ceiling = snode["slurm_idle_cpus"]
                        if qos_remaining_cpus is not None:
                            ceiling = min(ceiling, qos_remaining_cpus)
                        if max_lease_cpus > 0:
                            ceiling = min(ceiling, max_lease_cpus)
                        if ceiling >= need_slurm_cpus:
                            alloc_cpus = min(ceiling, max(need_slurm_cpus, gpu_lease_cpus * need_gpus))
                    else:
                        existing_node_leases = [
                            l for l in leases
                            if l["node"] == node
                            and int(l.get("slurm_gpus") or 0) == 0
                            and l["slurm_state"] in ("RUNNING", "PENDING", "CONFIGURING")
                        ]
                        alloc_cpus = _choose_lease_cpus(
                            need_slurm_cpus=need_slurm_cpus,
                            slurm_idle_cpus=snode["slurm_idle_cpus"],
                            qos_remaining_cpus=qos_remaining_cpus,
                            existing_node_lease_count=len(existing_node_leases),
                            chunk_cpus=chunk_cpus,
                            max_lease_cpus=max_lease_cpus,
                        )

                if alloc_cpus < need_slurm_cpus:
                    # A starting GPU allocation does not yet have verified
                    # card telemetry. Only share an already healthy lease.
                    if need_gpus > 0 and gpu_healthy:
                        gpu_healthy.sort(key=lambda l: (len(l.get("active_keys") or {}), -l["slots_free"], l["created_at"]))
                        chosen = gpu_healthy[0]
                        _reserve_task_in_lease(chosen["lease_dir"], task_key, req, task_slots, now)
                    elif not can_expand_job:
                        print(json.dumps({
                            "ok": False,
                            "error": "slurm_lease_job_limit: active jobs=%d >= max_jobs=%d" % (len(user_jobs), max_jobs),
                        }))
                        return
                    elif not can_expand_gpu:
                        print(json.dumps({
                            "ok": False,
                            "error": (
                                "slurm_lease_capacity: need %d Slurm GPU(s) on %s "
                                "(node_idle_gpus=%d, qos_remaining_gpus=%s)"
                            ) % (need_gpus, node, int(snode.get("slurm_idle_gpus") or 0), qos_remaining_gpus),
                        }))
                        return
                    else:
                        print(json.dumps({
                            "ok": False,
                            "error": (
                                "slurm_lease_capacity: need %d Slurm CPUs on %s "
                                "(node_idle=%d, qos_remaining=%s)"
                            ) % (need_slurm_cpus, node, snode["slurm_idle_cpus"], qos_remaining_cpus),
                        }))
                        return
                else:
                    slots_total = max(1, alloc_cpus // cpus_per_slot)
                    new_meta, submit_err = _submit_lease_job(
                        lease_root=args.lease_root,
                        slurm_bin_dir=args.slurm_bin_dir,
                        node=node,
                        partition=partition,
                        qos=qos,
                        alloc_cpus=alloc_cpus,
                        slots_total=slots_total,
                        idle_timeout_s=idle_timeout_s,
                        walltime=walltime,
                        agent_python=agent_python,
                        alloc_gpus=need_gpus,
                        gpu_gres=gpu_gres,
                        nvidia_smi=nvidia_smi,
                        nvidia_ld_path=nvidia_ld_path,
                    )
                    if not new_meta:
                        print(json.dumps({"ok": False, "error": submit_err}))
                        return
                    # Reserve the task immediately in the new lease so concurrent launchers know.
                    _reserve_task_in_lease(
                        os.path.join(args.lease_root, "leases", new_meta["lease_id"]),
                        task_key,
                        req,
                        task_slots,
                        time.time(),
                    )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    if new_meta is not None:
        lease_dir = os.path.join(args.lease_root, "leases", new_meta["lease_id"])
        ok_ready, ready_err = _wait_for_lease_ready(
            lease_dir, new_meta["slurm_job_id"], args.slurm_bin_dir, user, timeout_s=lease_start_timeout_s
        )
        if not ok_ready:
            print(json.dumps({"ok": False, "error": ready_err}))
            return
        lease_id = new_meta["lease_id"]
        slurm_job_id = new_meta["slurm_job_id"]
        if need_gpus:
            hb = _read_json(os.path.join(lease_dir, "heartbeat.json")) or {}
            first = dict(hb, gpu_cards=hb.get("gpus") or [])
            if not _gpu_memory_fits(first, req):
                _release_task_in_lease(broker_lock, lease_dir, task_key)
                print(json.dumps({"ok": False, "error":
                    "slurm_lease_capacity: allocated GPU on %s lacks verified capacity" % node}))
                return
    elif wait_lease is not None:
        lease_dir = wait_lease["lease_dir"]
        ok_ready, ready_err = _wait_for_lease_ready(
            lease_dir, wait_lease["slurm_job_id"], args.slurm_bin_dir, user, timeout_s=lease_start_timeout_s
        )
        if not ok_ready:
            print(json.dumps({"ok": False, "error": ready_err}))
            return
        lease_id = wait_lease["lease_id"]
        slurm_job_id = wait_lease["slurm_job_id"]
    else:
        lease_dir = chosen["lease_dir"]
        lease_id = chosen["lease_id"]
        slurm_job_id = chosen["slurm_job_id"]

    # Verify host RAM against real /proc/meminfo MemAvailable from the live
    # lease heartbeat before spawning the task, and refresh the host cache.
    hb_launch = _read_json(os.path.join(lease_dir, "heartbeat.json")) or {}
    host_launch = hb_launch.get("host") if isinstance(hb_launch.get("host"), dict) else {}
    host_free_ram = int(host_launch.get("free_ram_mb") or 0)
    host_total_ram = int(host_launch.get("total_ram_mb") or 0)
    if host_free_ram > 0:
        _record_host_mem_cache(
            args.lease_root,
            {node: {"free_ram_mb": host_free_ram, "total_ram_mb": host_total_ram}},
            time.time(),
        )
        needed_ram_mb = max(0, int(req.get("needed_ram_mb") or 0))
        ram_headroom_mb = max(0, int(req.get("ram_headroom_mb") or 0))
        if (needed_ram_mb > 0 or ram_headroom_mb > 0) and (host_free_ram - needed_ram_mb < ram_headroom_mb):
            _release_task_in_lease(broker_lock, lease_dir, task_key)
            print(json.dumps({
                "ok": False,
                "error": (
                    "slurm_lease_capacity: ram on %s insufficient "
                    "(need %dMB, MemAvailable=%dMB, headroom=%dMB)"
                ) % (node, needed_ram_mb, host_free_ram, ram_headroom_mb),
            }))
            return

    agent_resp = _send_agent_request(
        lease_dir,
        {
            "op": "launch",
            "task_key": task_key,
            "task_id": req.get("task_id"),
            "client_id": req.get("client_id"),
            "cwd": req.get("cwd"),
            "wrapped_cmd": req.get("wrapped_cmd"),
            "log_path": req.get("log_path"),
            "exit_status_path": req.get("exit_status_path"),
            "exit_status_token": req.get("exit_status_token"),
            "env": req.get("env") or {},
            "reserved_slots": task_slots,
            "need_gpus": need_gpus,
            "target_gpu_idx": target_gpu_idx,
        },
        timeout_s=15.0,
    )
    if not agent_resp.get("ok"):
        # Clean up our failed reservation.
        _release_task_in_lease(broker_lock, lease_dir, task_key)
        print(json.dumps({"ok": False, "error": agent_resp.get("error") or "lease launch failed"}))
        return

    agent_resp["lease_id"] = lease_id
    agent_resp["slurm_job_id"] = slurm_job_id
    if chosen and chosen.get("slurm_step_id") is not None:
        agent_resp["slurm_step_id"] = chosen["slurm_step_id"]
    print(json.dumps(agent_resp, separators=(",", ":")))


def cmd_task_probe(args):
    payload = json.loads(sys.stdin.read())
    specs = payload.get("tasks") or []
    now = time.time()
    user = _current_user()
    user_jobs = _query_user_jobs(args.slurm_bin_dir, user)
    leases = {l["lease_id"]: l for l in _scan_leases(args.lease_root, user_jobs, now, prune_dead=False)}

    # Refresh any slightly stale RUNNING lease on demand once per probe batch.
    refreshed = set()
    for spec in specs:
        lid = str(spec.get("lease_id") or "")
        lease = leases.get(lid)
        if not lease or lid in refreshed:
            continue
        if lease["slurm_state"] == "RUNNING" and not lease["exiting"]:
            if lease["heartbeat_age_s"] is None or lease["heartbeat_age_s"] > 12.0:
                refreshed.add(lid)
                resp = _send_agent_request(lease["lease_dir"], {"op": "probe"}, timeout_s=3.0)
                if resp.get("ok") and isinstance(resp.get("heartbeat"), dict):
                    lease["heartbeat"] = resp["heartbeat"]
                    lease["heartbeat_age_s"] = 0.0
                    lease["healthy"] = True

    _nfs_refresh_dir(os.path.join(args.lease_root, "status"))
    step_ids = False
    results = {}
    for spec in specs:
        tid = str(spec.get("task_id") or "")
        tkey = str(spec.get("task_key") or "")
        lid = str(spec.get("lease_id") or "")
        job_id = str(spec.get("lease_slurm_job_id") or "")
        exit_status = _read_exit_status(spec.get("exit_status_path"), spec.get("exit_status_token"))
        lease = leases.get(lid)

        if lease and lease["healthy"]:
            hb_tasks = (lease.get("heartbeat") or {}).get("tasks") or {}
            row = hb_tasks.get(tkey)
            if isinstance(row, dict):
                row_exit = row.get("exit_status") or exit_status
                if row.get("alive"):
                    results[tid] = {
                        "state": "alive",
                        "alive_pids": row.get("alive_pids") or ([row["pid"]] if row.get("pid") else []),
                        "vram_mb": int(row.get("vram_mb") or 0),
                        "ram_mb": int(row.get("ram_mb") or 0),
                        "pcpu": float(row.get("pcpu") or 0.0),
                        "exit_status": row_exit,
                    }
                else:
                    results[tid] = {
                        "state": "dead",
                        "alive_pids": [],
                        "vram_mb": 0,
                        "ram_mb": 0,
                        "pcpu": 0.0,
                        "exit_status": row_exit,
                        "pid_identity_mismatch": bool(row.get("identity_mismatch")),
                    }
                continue
            # Lease is healthy and fresh, yet task_key isn't in agent_tasks.
            if exit_status is None and tkey in lease.get("active_keys", {}):
                results[tid] = {"state": "unknown", "error": "waiting for first task heartbeat"}
                continue
            if exit_status is not None:
                results[tid] = {
                    "state": "dead",
                    "alive_pids": [],
                    "vram_mb": 0,
                    "ram_mb": 0,
                    "pcpu": 0.0,
                    "exit_status": exit_status,
                }
            else:
                results[tid] = {
                    "state": "dead",
                    "alive_pids": [],
                    "vram_mb": 0,
                    "ram_mb": 0,
                    "pcpu": 0.0,
                    "error": "task_key not present in healthy lease %s" % lid,
                }
            continue

        # Lease is not running/healthy. Check if Slurm job itself is gone.
        slurm_alive = bool(job_id and job_id in user_jobs)
        if slurm_alive and lease and lease.get("slurm_step_id") is not None:
            # A step can end while the enclosing batch is still RUNNING.
            # Require affirmative visibility of the batch before retrying.
            if step_ids is False:
                step_ids = _live_step_ids(args, user)
            aliases = {job_id, str(lease.get("allocation_id") or job_id)}
            if step_ids and any(j + ".batch" in step_ids for j in aliases):
                slurm_alive = any(j + "." + str(lease["slurm_step_id"]) in step_ids for j in aliases)
        if not slurm_alive:
            results[tid] = {
                "state": "dead",
                "alive_pids": [],
                "vram_mb": 0,
                "ram_mb": 0,
                "pcpu": 0.0,
                "exit_status": exit_status,
                "error": None if exit_status else ("slurm lease job %s is no longer active" % (job_id or lid)),
            }
        else:
            results[tid] = {
                "state": "unknown",
                "alive_pids": [],
                "vram_mb": 0,
                "ram_mb": 0,
                "pcpu": 0.0,
                "exit_status": exit_status,
                "error": "slurm lease %s heartbeat stale (state=%s)" % (lid, (lease or {}).get("slurm_state", "?")),
            }

    print(json.dumps({"ok": True, "results": results}, separators=(",", ":")))


def cmd_kill(args):
    payload = json.loads(sys.stdin.read())
    specs = payload.get("tasks") or []
    now = time.time()
    user = _current_user()
    user_jobs = _query_user_jobs(args.slurm_bin_dir, user)
    leases = {l["lease_id"]: l for l in _scan_leases(args.lease_root, user_jobs, now, prune_dead=False)}
    broker_lock = os.path.join(args.lease_root, ".broker.lock")

    results = {}
    for spec in specs:
        tid = str(spec.get("task_id") or "")
        tkey = str(spec.get("task_key") or "")
        lid = str(spec.get("lease_id") or "")
        job_id = str(spec.get("lease_slurm_job_id") or "")
        lease = leases.get(lid)
        if not job_id or job_id not in user_jobs:
            results[tid] = {"ok": True, "message": "slurm lease job already ended"}
            continue
        if not lease or not os.path.isdir(lease["lease_dir"]):
            results[tid] = {"ok": False, "error": "lease directory missing for active job %s" % job_id}
            continue
        resp = _send_agent_request(
            lease["lease_dir"],
            {
                "op": "kill",
                "task_key": tkey,
                "pgids": spec.get("pgids") or [],
                "pids": spec.get("pids") or [],
            },
            timeout_s=float(spec.get("timeout") or 15.0),
        )
        if resp.get("ok"):
            with open(broker_lock, "a+") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    tpath = os.path.join(lease["lease_dir"], "tasks.json")
                    reservations = _read_json(tpath, {})
                    if isinstance(reservations, dict) and tkey in reservations:
                        reservations.pop(tkey, None)
                        _atomic_write_json(tpath, reservations)
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            results[tid] = {"ok": True, "message": resp.get("message") or "killed"}
        else:
            results[tid] = {"ok": False, "error": resp.get("error") or "lease kill failed"}

    print(json.dumps({"ok": True, "results": results}, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description="Scheduleurm Slurm lease broker")
    parser.add_argument("--lease-root", required=True)
    parser.add_argument("--slurm-bin-dir", default="")
    sub = parser.add_subparsers(dest="op")
    sub.required = True

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--nodes", nargs="+", required=True)
    p_probe.add_argument("--qos", default="")
    p_probe.add_argument("--partition", default="cpu")
    p_probe.add_argument("--cpus-per-slot", type=int, default=1)
    p_probe.add_argument("--max-total-cpus", type=int, default=48)
    p_probe.add_argument("--max-jobs", type=int, default=0)
    p_probe.add_argument("--max-total-gpus", type=int, default=0)
    p_probe.add_argument("--gpu-enabled", action="store_true", default=False)
    p_probe.add_argument("--batch-steps", action="store_true", default=False)
    p_probe.add_argument("--gpu-lease-cpus", type=int, default=8)
    p_probe.add_argument("--gpu-vram-mb", type=int, default=0)

    sub.add_parser("launch")
    sub.add_parser("task-probe")
    sub.add_parser("kill")

    args = parser.parse_args()
    if args.op == "probe":
        cmd_probe(args)
    elif args.op == "launch":
        cmd_launch(args)
    elif args.op == "task-probe":
        cmd_task_probe(args)
    elif args.op == "kill":
        cmd_kill(args)


if __name__ == "__main__":
    main()
'''

LEASE_BROKER_SHA256 = hashlib.sha256(LEASE_BROKER_SOURCE.encode("utf-8")).hexdigest()

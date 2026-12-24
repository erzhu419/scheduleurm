"""Slurm lease backend and batch node prober for Scheduleurm.

Routes compute-node launches, probes, and kills through a shared NFS lease pool
managed by normal-user Slurm jobs on the login node (zero sudo).
"""

from __future__ import annotations

import base64
from collections import defaultdict
from dataclasses import dataclass
import getpass
import gzip
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import socket
import subprocess
from threading import Lock
import time
from typing import Any, Callable, Optional

from .agent_script import LEASE_AGENT_SHA256, LEASE_AGENT_SOURCE
from .batch_offer import add_batch_offers
from .broker_script import LEASE_BROKER_SHA256, LEASE_BROKER_SOURCE

try:
    from scheduler_cpu.capacity import reserved_cpu_slots_for_task
    from scheduler_cpu.lease_capacity import gpu_lease_slots
    from scheduler_node.gates import task_user_thread_policy
    from scheduler_transport.budget import TransportBusy
except ModuleNotFoundError:
    from ..scheduler_cpu.capacity import reserved_cpu_slots_for_task
    from ..scheduler_cpu.lease_capacity import gpu_lease_slots
    from ..scheduler_node.gates import task_user_thread_policy
    from ..scheduler_transport.budget import TransportBusy


DEFAULT_LEASE_ROOT = "~/scheduleurm_work/.slurm_leases"
DEFAULT_SLURM_BIN_DIR = ""


def _completion_wrapper(inner: str, status_path: str, status_token: str) -> str:
    try:
        from scheduler_backend.local_launch import _completion_wrapper as _impl
    except ModuleNotFoundError:
        from ..scheduler_backend.local_launch import _completion_wrapper as _impl
    return _impl(inner, status_path, status_token)


def node_uses_slurm_lease(node: Optional[str], node_configs: dict) -> bool:
    if not node:
        return False
    info = (node_configs or {}).get(node) or {}
    return bool(info.get("slurm_lease"))


def lease_settings_for_node(node: str, node_configs: dict) -> dict:
    info = (node_configs or {}).get(node) or {}
    if "slurm_lease_qos" in info:
        qos = str(info.get("slurm_lease_qos") or "").strip()
    else:
        qos = str(os.environ.get("SCHEDULEURM_SLURM_LEASE_QOS", "normal") or "").strip()
    raw_max_total = info.get("slurm_lease_max_total_cpus")
    if raw_max_total is None:
        max_total_cpus = 48 if qos == "research" else 0
    else:
        max_total_cpus = max(0, int(raw_max_total))
    default_max_lease = max_total_cpus if max_total_cpus > 0 else 48
    max_lease_cpus = max(
        1,
        int(info.get("slurm_lease_max_lease_cpus") or default_max_lease),
    )
    if max_total_cpus > 0:
        max_lease_cpus = min(max_lease_cpus, max_total_cpus)
    gpus_enabled = bool(info.get("slurm_lease_gpus_enabled"))
    raw_max_total_gpus = info.get("slurm_lease_max_total_gpus")
    if raw_max_total_gpus is None:
        max_total_gpus = 2 if (gpus_enabled and qos == "research") else 0
    else:
        max_total_gpus = max(0, int(raw_max_total_gpus))
    max_tasks_per_gpu = max(0, int(info.get("max_tasks_per_gpu") or 0))
    explicit_root = str(
        info.get("slurm_lease_root") or os.environ.get("SCHEDULEURM_SLURM_LEASE_ROOT") or ""
    ).strip()
    if explicit_root:
        lease_root = explicit_root
    elif info.get("remote_workspace_root"):
        lease_root = f"{str(info['remote_workspace_root']).rstrip('/')}/.slurm_leases"
    else:
        lease_root = DEFAULT_LEASE_ROOT
    slurm_bin_dir = str(
        info.get("slurm_bin_dir") or os.environ.get("SCHEDULEURM_SLURM_BIN_DIR") or DEFAULT_SLURM_BIN_DIR
    ).strip()
    return {
        "target_node": str(info.get("slurm_lease_node") or node),
        "lease_root": lease_root,
        "slurm_bin_dir": slurm_bin_dir,
        "partition": str(info.get("slurm_lease_partition") or "cpu"),
        "qos": qos,
        "cpus_per_slot": max(1, int(info.get("slurm_lease_cpus_per_slot") or 1)),
        "max_total_cpus": max_total_cpus,
        "max_jobs": max(0, int(info.get("slurm_lease_max_jobs") or 0)),
        "chunk_cpus": max(1, int(info.get("slurm_lease_chunk_cpus") or 8)),
        "max_lease_cpus": max_lease_cpus,
        "idle_timeout_s": max(30, int(info.get("slurm_lease_idle_timeout_s") or 180)),
        "walltime": str(info.get("slurm_lease_walltime") or ""),
        "lease_start_timeout_s": max(5, int(info.get("slurm_lease_start_timeout_s") or 20)),
        "agent_python": str(info.get("slurm_lease_agent_python") or info.get("resume_scan_python") or ""),
        "gpus_enabled": gpus_enabled,
        "batch_steps": bool(gpus_enabled and info.get("slurm_lease_batch_steps")
                            and not info.get("slurm_lease_gpu_monitor_only")),
        "gpu_gres": str(info.get("slurm_lease_gpu_gres") or "gpu"),
        "gpu_lease_cpus": max(1, int(info.get("slurm_lease_gpu_lease_cpus") or 8)),
        "gpu_vram_mb": max(0, int(info.get("slurm_lease_gpu_vram_mb") or 0)),
        "gpu_monitor_only": bool(info.get("slurm_lease_gpu_monitor_only")),
        "max_total_gpus": max_total_gpus,
        "max_tasks_per_gpu": max_tasks_per_gpu,
        "nvidia_smi_path": str(info.get("nvidia_smi_path") or ""),
        "nvidia_ld_path": str((info.get("launch_extra_env") or {}).get("LD_LIBRARY_PATH") or ""),
    }


def _client_id() -> str:
    host = re.sub(r"[^A-Za-z0-9_.-]+", "_", socket.gethostname() or "host")[:32]
    try:
        user = re.sub(r"[^A-Za-z0-9_.-]+", "_", getpass.getuser() or "user")[:24]
    except Exception:
        user = "user"
    return f"{host}:{user}"


def _lease_log_path(lease_root: str, task_id: Any, launch_token: str) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task_id or "task"))
    short_tok = re.sub(r"[^A-Za-z0-9]+", "", str(launch_token or ""))[:8] or "tok"
    return f"{lease_root.rstrip('/')}/logs/{safe_id}_{short_tok}.log"


def _lease_exit_status_path(lease_root: str, task_id: Any, launch_token: str) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task_id or "task"))
    digest = hashlib.sha256(str(launch_token or "").encode("utf-8", errors="replace")).hexdigest()[:24]
    return f"{lease_root.rstrip('/')}/status/exit_{safe_id}_{digest}.status"


def _apply_lease_exit_status(task: dict, entry: dict, status: Any) -> None:
    """Expose the per-launch sentinel using the running lifecycle's probe fields."""
    token = task.get("exit_status_token")
    if not token or not isinstance(status, dict) or status.get("token") != token:
        return
    # The broker decodes the shell return code as a JSON integer. Never
    # coerce a malformed value (e.g. false or a fractional number) to zero.
    rc = status.get("exit_code")
    if type(rc) is not int:
        return
    try:
        finished_at = float(status["finished_at"]) + float(task.get("remote_clock_offset_s") or 0)
    except (KeyError, TypeError, ValueError, OverflowError):
        return
    if not math.isfinite(finished_at) or finished_at <= 0:
        return
    entry["exit_status"] = status
    # A stale heartbeat can be unknown even though the wrapper already
    # wrote the status file. Do not supersede a positive liveness probe.
    if entry["state"] not in ("dead", "unknown"):
        return
    entry.update(
        state="dead",
        exit_code=rc,
        terminal_ok=rc == 0,
        backend_finished_at=finished_at,
        backend_state="SLURM_LEASE_EXIT_STATUS",
        terminal_reason=f"Slurm lease task exit-status sentinel recorded rc={rc}",
        terminal_diagnosis_deferred=True,
    )


def _deploy_scripts_command(lease_root: str) -> str:
    root_q = shlex.quote(lease_root)
    version_tag = f"{LEASE_AGENT_SHA256[:16]}:{LEASE_BROKER_SHA256[:16]}"
    # The complete deployment travels in one SSH argv entry (Linux MAX_ARG_STRLEN).
    def pack(source: str) -> str:
        return base64.b64encode(gzip.compress(source.encode("utf-8"), mtime=0)).decode("ascii")
    agent_b64, broker_b64 = pack(LEASE_AGENT_SOURCE), pack(LEASE_BROKER_SOURCE)
    return (
        f"root={root_q}; ver={shlex.quote(version_tag)}; "
        "mkdir -p \"$root/leases\" \"$root/logs\" \"$root/status\" && "
        "if [ \"$(cat \"$root/.scripts_version\" 2>/dev/null || true)\" != \"$ver\" ] || "
        "[ ! -x \"$root/lease_agent.py\" ] || [ ! -x \"$root/lease_broker.py\" ]; then "
        "tmp_a=\"$root/.lease_agent.py.tmp.$$\"; tmp_b=\"$root/.lease_broker.py.tmp.$$\"; "
        f"printf '%s' {agent_b64} | base64 -d | gzip -dc > \"$tmp_a\" && "
        f"printf '%s' {broker_b64} | base64 -d | gzip -dc > \"$tmp_b\" && "
        f"test \"$(sha256sum < \"$tmp_a\" | cut -d' ' -f1)\" = {LEASE_AGENT_SHA256} && "
        f"test \"$(sha256sum < \"$tmp_b\" | cut -d' ' -f1)\" = {LEASE_BROKER_SHA256} && "
        "chmod 0755 \"$tmp_a\" \"$tmp_b\" && mv -f \"$tmp_a\" \"$root/lease_agent.py\" && "
        "mv -f \"$tmp_b\" \"$root/lease_broker.py\" && "
        "printf '%s\\n' \"$ver\" > \"$root/.scripts_version.tmp.$$\" && mv -f \"$root/.scripts_version.tmp.$$\" \"$root/.scripts_version\"; "
        "fi"
    )


_RESOLVED_LEASE_ROOT_CACHE: dict[tuple[str, str], str] = {}
_RESOLVED_LEASE_ROOT_LOCK = Lock()


def _resolve_remote_lease_root(
    node: str,
    lease_root: str,
    *,
    run_on: Callable[..., tuple[int, str, str]],
) -> tuple[bool, str, str]:
    raw = str(lease_root or "").strip()
    if not raw:
        return False, "", "slurm_lease_root is empty"
    if not (raw == "~" or raw.startswith("~/") or raw.startswith("$HOME/") or raw == "$HOME"):
        return True, raw, ""
    key = (node, raw)
    with _RESOLVED_LEASE_ROOT_LOCK:
        cached = _RESOLVED_LEASE_ROOT_CACHE.get(key)
        if cached:
            return True, cached, ""
    rc, out, err = run_on(node, 'printf "%s\\n" "$HOME"', timeout=15, check=False)
    home = (out or "").strip().splitlines()[-1].strip() if (out or "").strip() else ""
    if rc != 0 or not home.startswith("/"):
        return False, "", f"failed to resolve remote $HOME for slurm_lease_root (rc={rc}): {(err or out).strip()[:160]}"
    home = home.rstrip("/")
    if raw in ("~", "$HOME"):
        resolved = home
    elif raw.startswith("~/"):
        resolved = f"{home}/{raw[2:]}"
    else:
        resolved = f"{home}/{raw[len('$HOME/'):]}"
    with _RESOLVED_LEASE_ROOT_LOCK:
        _RESOLVED_LEASE_ROOT_CACHE[key] = resolved
    return True, resolved, ""


def _ensure_remote_scripts(
    node: str,
    lease_root: str,
    *,
    run_on: Callable[..., tuple[int, str, str]],
    deploy_cache: dict,
    deploy_lock: Lock,
) -> tuple[bool, str]:
    version_tag = f"{LEASE_AGENT_SHA256[:16]}:{LEASE_BROKER_SHA256[:16]}"
    key = lease_root
    with deploy_lock:
        if deploy_cache.get(key) == version_tag:
            return True, ""
        cmd = _deploy_scripts_command(lease_root)
        rc, _out, err = run_on(node, cmd, timeout=20, check=False)
        if rc != 0:
            return False, f"failed to deploy slurm lease scripts to {lease_root} (rc={rc}): {err.strip()[:200]}"
        deploy_cache[key] = version_tag
        return True, ""


def _invoke_broker(
    node: str,
    lease_root: str,
    slurm_bin_dir: str,
    subcmd_args: list[str],
    *,
    payload: Optional[dict],
    timeout: int,
    run_on: Callable[..., tuple[int, str, str]],
    deploy_cache: dict,
    deploy_lock: Lock,
) -> tuple[bool, dict, str]:
    ok_root, resolved_root, root_err = _resolve_remote_lease_root(node, lease_root, run_on=run_on)
    if not ok_root:
        return False, {}, root_err
    lease_root = resolved_root
    ok_dep, dep_err = _ensure_remote_scripts(
        node, lease_root, run_on=run_on, deploy_cache=deploy_cache, deploy_lock=deploy_lock
    )
    if not ok_dep:
        return False, {}, dep_err
    broker_path = f"{lease_root.rstrip('/')}/lease_broker.py"
    quoted_args = " ".join(
        shlex.quote(str(a))
        for a in [broker_path, "--lease-root", lease_root, "--slurm-bin-dir", slurm_bin_dir, *subcmd_args]
    )
    py_cmd = f"PY=$(command -v python3 || command -v python); \"$PY\" {quoted_args}"
    if payload is not None:
        raw_b64 = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
        full_cmd = f"printf '%s' {shlex.quote(raw_b64)} | base64 -d | ({py_cmd})"
    else:
        full_cmd = f"({py_cmd}) </dev/null"
    rc, out, err = run_on(node, full_cmd, timeout=timeout, check=False)
    if rc != 0:
        detail = (err.strip() or out.strip())[:240]
        return False, {}, f"lease_broker rc={rc}: {detail}"
    text = (out or "").strip()
    if not text:
        return False, {}, f"lease_broker returned empty output: {(err or '').strip()[:200]}"
    # Parse the last JSON line in case login profile printed noise.
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    return True, parsed, ""
            except ValueError:
                continue
    return False, {}, f"lease_broker invalid JSON: {text[:200]}"


_SHARED_DEPLOY_CACHE: dict = {}
_SHARED_DEPLOY_LOCK = Lock()


@dataclass(frozen=True)
class SlurmLeaseProbeDeps:
    node_configs: dict
    run_on: Callable[..., tuple[int, str, str]]
    now: Callable[[], float] = time.time
    load_probe_cache: Optional[Callable[..., dict]] = None


def probe_slurm_lease_nodes_batch(
    names: list[str],
    *,
    deps: SlurmLeaseProbeDeps,
) -> dict[str, dict]:
    eligible = [n for n in names if node_uses_slurm_lease(n, deps.node_configs)]
    if not eligible:
        return {}
    # Group by (lease_root, slurm_bin_dir, partition, qos, cpus_per_slot, max_total_cpus, max_jobs, gpu_settings)
    groups: dict[tuple, list[str]] = defaultdict(list)
    for name in eligible:
        cfg = lease_settings_for_node(name, deps.node_configs)
        gkey = (
            cfg["lease_root"],
            cfg["slurm_bin_dir"],
            cfg["partition"],
            cfg["qos"],
            cfg["cpus_per_slot"],
            cfg["max_total_cpus"],
            cfg["max_jobs"],
            cfg["gpus_enabled"],
            cfg["max_total_gpus"],
            cfg["gpu_lease_cpus"],
            cfg["gpu_vram_mb"],
        )
        groups[gkey].append(name)

    results: dict[str, dict] = {}
    for gkey, group_names in groups.items():
        (
            lease_root,
            slurm_bin_dir,
            partition,
            qos,
            cpus_per_slot,
            max_total_cpus,
            max_jobs,
            gpus_enabled,
            max_total_gpus,
            gpu_lease_cpus,
            gpu_vram_mb,
        ) = gkey
        rep = group_names[0]
        target_names = [lease_settings_for_node(n, deps.node_configs)["target_node"] for n in group_names]
        probe_started_at = deps.now()
        probe_args = [
            "probe",
            "--nodes", *target_names,
            "--qos", qos,
            "--partition", partition,
            "--cpus-per-slot", str(cpus_per_slot),
            "--max-total-cpus", str(max_total_cpus),
            "--max-jobs", str(max_jobs),
        ]
        if gpus_enabled:
            if any(lease_settings_for_node(n, deps.node_configs)["batch_steps"] for n in group_names):
                probe_args.append("--batch-steps")
            probe_args.extend([
                "--gpu-enabled",
                "--max-total-gpus", str(max_total_gpus),
                "--gpu-lease-cpus", str(gpu_lease_cpus),
                "--gpu-vram-mb", str(gpu_vram_mb),
            ])
        try:
            ok, data, err = _invoke_broker(
                rep,
                lease_root,
                slurm_bin_dir,
                probe_args,
                payload=None,
                timeout=20,
                run_on=deps.run_on,
                deploy_cache=_SHARED_DEPLOY_CACHE,
                deploy_lock=_SHARED_DEPLOY_LOCK,
            )
        except TransportBusy as exc:
            for name in group_names:
                results[name] = {
                    "name": name,
                    "alive": None,
                    "transport_waiting": True,
                    "error": str(exc),
                }
            continue
        except subprocess.TimeoutExpired:
            for name in group_names:
                results[name] = {
                    "name": name,
                    "alive": False,
                    "error": f"slurm lease batch probe timed out on {rep}",
                }
            continue
        except Exception as exc:
            for name in group_names:
                results[name] = {
                    "name": name,
                    "alive": False,
                    "error": f"slurm lease batch probe failed: {str(exc)[:180]}",
                }
            continue

        if not ok or not data.get("ok"):
            msg = err or str(data.get("error") or "slurm lease probe error")
            for name in group_names:
                results[name] = {"name": name, "alive": False, "error": msg[:200]}
            continue

        raw_nodes = data.get("nodes") or {}
        for name in group_names:
            info = deps.node_configs.get(name) or {}
            tname = lease_settings_for_node(name, deps.node_configs)["target_node"]
            row = raw_nodes.get(tname)
            if not isinstance(row, dict) or not row.get("alive"):
                results[name] = {
                    "name": name,
                    "alive": False,
                    "error": (row or {}).get("error") or f"node {tname} unavailable in slurm",
                }
                continue

            cfg = lease_settings_for_node(name, deps.node_configs)
            if cfg["batch_steps"] and row.get("batch_parents") and deps.load_probe_cache:
                sample = deps.load_probe_cache(max_age_s=60).get(name) or {}
                row = add_batch_offers(row, sample, deps.now())
            total_cpu = int(info.get("cpu_cores") or row.get("slurm_total_cpus") or 1)
            free_slots = max(0, min(total_cpu, int(row.get("free_slots") or 0)))
            reserved_cpu = max(0, int(info.get("reserved_cpu_cores") or 0))
            try:
                loadavg = float(row.get("loadavg") or 0.0)
                if not math.isfinite(loadavg) or loadavg < 0.0:
                    loadavg = 0.0
            except (TypeError, ValueError):
                loadavg = 0.0
            try:
                load_pending = float(row.get("load_pending_cpus") or 0.0)
                if not math.isfinite(load_pending) or load_pending < 0.0:
                    load_pending = 0.0
            except (TypeError, ValueError):
                load_pending = 0.0
            observed_used = int(round(loadavg + load_pending))
            # Budget one physical core per worker against both Slurm allocations
            # and real host loadavg (catching out-of-Slurm shadow processes or
            # oversubscribed jobs). An idle slot in our own allocation remains
            # available for reuse.
            physical = int(info.get("physical_cores") or 0)
            load_capped = False
            if physical and row.get("slurm_alloc_cpus") is not None:
                committed = max(0, int(row["slurm_alloc_cpus"])
                                - int(row.get("lease_slots_free") or 0) * cpus_per_slot)
                alloc_free = max(0, physical - committed - reserved_cpu)
                load_free = max(0, physical - observed_used - reserved_cpu)
                load_capped = load_free < min(free_slots, alloc_free)
                free_slots = min(free_slots, alloc_free, load_free)
            else:
                load_free = max(0, total_cpu - observed_used - reserved_cpu)
                load_capped = load_free < free_slots
                free_slots = min(free_slots, load_free)
            expandable_slots = min(int(row.get("expandable_slots") or 0), free_slots)
            probed_total_ram = int(row.get("total_ram_mb") or 0)
            free_ram = int(row.get("free_ram_mb") or 0)
            declared_ram = int(info.get("ram_mb") or 0)
            if declared_ram and probed_total_ram:
                total_ram = min(declared_ram, probed_total_ram)
            elif probed_total_ram:
                total_ram = probed_total_ram
            elif declared_ram:
                total_ram = declared_ram
            else:
                total_ram = free_ram + 1
            sched_free_ram = min(free_ram, total_ram) if total_ram else free_ram

            gpu_cards: list[dict] = []
            monitor_gpus: list[dict] = []
            expandable_gpus = int(row.get("expandable_gpus") or 0)
            if free_slots <= 0 or expandable_slots <= 0:
                expandable_gpus = 0
            if cfg["gpus_enabled"]:
                raw_lease_cards = list(row.get("lease_gpu_cards") or [])
                used_indices: set[int] = set()
                for card in raw_lease_cards:
                    if not isinstance(card, dict):
                        continue
                    idx = int(card.get("idx") or 0)
                    used_indices.add(idx)
                    t_mb = int(card.get("total_mb") or cfg["gpu_vram_mb"] or 0)
                    u_mb = int(card.get("used_mb") or 0)
                    f_mb = int(card.get("free_mb") if card.get("free_mb") is not None else max(0, t_mb - u_mb))
                    available = int(card.get("lease_slots_free") or 0)
                    if card.get("batch_client") and (not cfg["batch_steps"] or card["batch_client"] != _client_id()):
                        available = 0
                    gpu_cards.append({
                        **{k: card[k] for k in ("batch_parent", "slurm_step_id", "reserved_peak_mb", "batch_client")
                           if card.get(k) is not None},
                        "idx": idx,
                        "used_mb": u_mb,
                        "total_mb": t_mb,
                        "free_mb": f_mb,
                        "util_pct": int(max(card.get("util_pct") or 0, card.get("admission_util_pct") or 0)),
                        "gpu_telemetry_unavailable": bool(card.get("gpu_telemetry_unavailable") or card.get("util_pct") is None),
                        "lease_id": card.get("lease_id"),
                        "slurm_job_id": card.get("slurm_job_id"),
                        "lease_slots_free": available,
                        "lease_task_count": int(card.get("lease_task_count") or 0),
                        "lease_phase_group": str(card.get("lease_phase_group") or ""),
                        "lease_phase_peak_mb": int(card.get("lease_phase_peak_mb") or 0),
                        "lease_phase_peer_mb": int(card.get("lease_phase_peer_mb") or 0),
                        "gpu_monitor_only": bool(card.get("gpu_monitor_only")),
                    })
                total_gpus = max(
                    int(row.get("slurm_total_gpus") or 0),
                    len(gpu_cards) + expandable_gpus,
                )
                default_vram = (
                    cfg["gpu_vram_mb"]
                    or (gpu_cards[0]["total_mb"] if gpu_cards else 0)
                    or 11264
                )
                unused_indices = [i for i in range(total_gpus) if i not in used_indices]
                # Other users typically occupy low indices first; pick from the
                # upper unused indices so displayed slots match Slurm's order.
                picked = sorted(unused_indices[-expandable_gpus:]) if expandable_gpus > 0 else []
                for idx in picked:
                    gpu_cards.append({
                        "idx": idx,
                        "used_mb": 0,
                        "total_mb": default_vram,
                        "free_mb": default_vram,
                        "util_pct": 0,
                        "slurm_lease_expandable": True,
                    })
                gpu_cards.sort(key=lambda g: int(g.get("idx") or 0))
                lease_driver_monitor_only = (
                    bool(raw_lease_cards)
                    and all(bool(c.get("gpu_monitor_only")) for c in raw_lease_cards if isinstance(c, dict))
                )
                if cfg["gpu_monitor_only"] or lease_driver_monitor_only:
                    monitor_gpus = gpu_cards
                    gpu_cards = []

            node_res = {
                "name": name,
                "alive": True,
                "gpus": gpu_cards,
                "free_ram_mb": sched_free_ram,
                "actual_free_ram_mb": free_ram,
                "total_ram_mb": total_ram,
                "free_ram_source": str(row.get("free_ram_source") or ""),
                "slurm_version": str(row.get("slurm_version") or ""),
                "slurm_freemem_excludes_cache": bool(row.get("slurm_freemem_excludes_cache")),
                "free_cpu": free_slots,
                "total_cpu": total_cpu,
                "loadavg": loadavg,
                "cores": int(row.get("cores") or row.get("slurm_total_cpus") or total_cpu),
                "probe_source": "slurm_lease",
                "cpu_probe_started_at": probe_started_at,
                "slurm_lease_active": True,
                "slurm_state": row.get("slurm_state"),
                "slurm_total_cpus": int(row.get("slurm_total_cpus") or 0),
                "slurm_alloc_cpus": int(row.get("slurm_alloc_cpus") or 0),
                "slurm_idle_cpus": int(row.get("slurm_idle_cpus") or 0),
                "slurm_lease_count": int(row.get("lease_count") or 0),
                "slurm_lease_slots_total": int(row.get("lease_slots_total") or 0),
                "slurm_lease_slots_used": int(row.get("lease_slots_used") or 0),
                "slurm_lease_slots_free": int(row.get("lease_slots_free") or 0),
                "slurm_lease_free_by_job": list(row.get("lease_free_by_job") or []),
                "slurm_cpus_per_slot": cpus_per_slot,
                "slurm_lease_pool": lease_root,
                "slurm_lease_max_cpus": cfg["max_lease_cpus"],
                "slurm_lease_chunk_cpus": int(info.get("slurm_lease_chunk_cpus") or 8),
                "slurm_lease_job_ids": list(row.get("lease_job_ids") or []),
                "slurm_lease_expandable_slots": expandable_slots,
                "slurm_qos": data.get("qos"),
                "slurm_qos_cpus_used": int(data.get("qos_cpus_used") or 0),
                "slurm_qos_max_total_cpus": int(data.get("qos_max_total_cpus") or 0),
                "slurm_qos_remaining_cpus": data.get("qos_remaining_cpus"),
                "slurm_user_jobs": int(data.get("user_slurm_jobs") or 0),
                "slurm_max_jobs": int(data.get("max_slurm_jobs") or 0),
            }
            if load_capped:
                node_res["slurm_load_capped_cpu"] = True
            if load_pending > 0:
                node_res["slurm_load_pending_cpus"] = load_pending
            if monitor_gpus:
                node_res["monitor_gpus"] = monitor_gpus
            if cfg["gpus_enabled"] or int(row.get("slurm_total_gpus") or 0) > 0:
                node_res.update({
                    "slurm_total_gpus": int(row.get("slurm_total_gpus") or 0),
                    "slurm_alloc_gpus": int(row.get("slurm_alloc_gpus") or 0),
                    "slurm_idle_gpus": int(row.get("slurm_idle_gpus") or 0),
                    "slurm_gpu_lease_count": int(row.get("gpu_lease_count") or 0),
                    "slurm_gpu_lease_cpus": cfg["gpu_lease_cpus"],
                    "slurm_expandable_gpus": expandable_gpus,
                    "slurm_gpu_lease_free_by_job": list(row.get("gpu_lease_free_by_job") or []),
                    "slurm_qos_gpus_used": int(data.get("qos_gpus_used") or 0),
                    "slurm_qos_max_total_gpus": int(data.get("qos_max_total_gpus") or 0),
                    "slurm_qos_remaining_gpus": data.get("qos_remaining_gpus"),
                })
            user_threads = row.get("user_threads")
            user_thread_limit = row.get("user_thread_limit")
            if user_threads is not None:
                node_res["user_threads"] = int(user_threads)
            if user_thread_limit is not None:
                node_res["user_thread_limit"] = int(user_thread_limit)
                if user_threads is not None:
                    node_res["free_user_threads"] = max(0, int(user_thread_limit) - int(user_threads))
            results[name] = node_res
    return results


@dataclass(frozen=True)
class SlurmLeaseBackendDeps:
    node_configs: dict
    remote_path_for_node: Callable[[str, str], str]
    apply_node_cmd_rewrites: Callable[[str, str], str]
    rewrite_command_paths_for_node: Callable[[str, str], str]
    inject_python_u: Callable[[str], str]
    maybe_wrap_docker: Callable[[dict, str, str], tuple[str, Optional[str]]]
    run_on: Callable[..., tuple[int, str, str]]
    node_launch_extra_env: Callable[[dict], dict]
    safe_extra_env_items: Callable[[dict], list[tuple[str, str]]]
    remember_last_placement: Callable[[dict], Any]
    set_current_usage: Callable[[dict, int, int, float], Any]
    task_pids: Callable[[dict], list[int]]
    task_process_groups: Callable[[dict], list[int]]
    running_probe_timeout_s: int = 30
    now: Callable[[], float] = time.time
    sleep: Callable[[float], Any] = time.sleep
    vram_margin_mb: int = 500
    load_probe_cache: Optional[Callable[..., dict]] = None


def _recover_lease_usage(task: dict, entry: dict, snapshot: dict) -> bool:
    """Recover descendant metrics for live agents whose ps returned no rows.

    The other process on a shared GPU may be an independent Slurm batch job.
    Attribute by the launcher's descendants only, never by the whole card.
    """
    if entry["state"] != "alive" or entry["ram_mb"] or entry["pcpu"] or entry["vram_mb"]:
        return False
    received = float(snapshot.get("received_at") or 0)
    if not 0 <= time.time() - received <= 60 or received < float(task.get("started_at") or 0):
        return False
    roots = set(task.get("remote_pids") or [])
    rows = [p for p in snapshot.get("processes") or []
            if p.get("pgid") in roots and (p.get("pid") in roots
                                          or roots.intersection(p.get("ancestors") or []))]
    if not rows:
        return False
    ram = sum(p.get("pss_kb", int(p.get("rss_mb") or 0) * 1024) for p in rows) // 1024
    entry["ram_mb"] = ram
    entry["pcpu"] = round(sum(p.get("pcpu", 0) for p in rows), 2)
    entry["vram_mb"] = sum(g["used_mb"] for p in rows for g in p.get("gpus", [])
                            if g["idx"] == task.get("gpu_idx"))
    return True


class SlurmLeaseBackend:
    """Backend dispatching tasks into shared Slurm lease jobs (zero sudo)."""

    name = "slurm_lease"

    def __init__(self, deps: SlurmLeaseBackendDeps | Callable[[], SlurmLeaseBackendDeps]):
        self._deps_source = deps
        self._cwd_probe_cache: dict = {}
        self._cwd_probe_locks: dict = defaultdict(Lock)

    @property
    def deps(self) -> SlurmLeaseBackendDeps:
        if callable(self._deps_source):
            return self._deps_source()
        return self._deps_source

    def requires_local_capacity_check(
        self,
        node: str,
        task: Optional[dict] = None,
        node_state: Optional[dict] = None,
    ) -> bool:
        return True

    def _probe_cwd(self, node: str, remote_cwd: str, deps: SlurmLeaseBackendDeps) -> tuple[bool, str]:
        info = deps.node_configs.get(node) or {}
        cache_key = (info.get("shared_workspace_group") or node, remote_cwd)
        with self._cwd_probe_locks[cache_key]:
            checked_at = self._cwd_probe_cache.get(cache_key)
            if checked_at is not None and 0 <= deps.now() - checked_at < 60:
                return True, ""
            rc = 1
            err = ""
            for attempt, timeout_s in enumerate((10, 20), start=1):
                try:
                    rc, _, err = deps.run_on(
                        node,
                        f"test -d {shlex.quote(remote_cwd)}",
                        timeout=timeout_s,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    rc, err = 124, f"timeout after {timeout_s}s"
                except Exception as exc:
                    rc, err = 255, str(exc)
                if rc == 0:
                    self._cwd_probe_cache[cache_key] = deps.now()
                    return True, ""
                if attempt == 1:
                    deps.sleep(0.5)
            return False, f"cwd missing or probe failed on {node}: {remote_cwd} (rc={rc} {err.strip()[:160]})"

    def launch(self, task: dict, node_state: Optional[dict] = None) -> tuple[bool, str]:
        deps = self.deps
        node = str(task["node"])
        cfg = lease_settings_for_node(node, deps.node_configs)
        remote_cwd = deps.remote_path_for_node(node, task["cwd"])

        inner = deps.apply_node_cmd_rewrites(node, task["cmd"])
        inner = deps.rewrite_command_paths_for_node(node, inner)
        inner = deps.inject_python_u(inner)
        resume_path = task.get("resume_from")
        resume_flag = task.get("resume_flag") or ""
        if resume_path and resume_flag:
            inner = f"{inner} {resume_flag} {shlex.quote(deps.remote_path_for_node(node, resume_path))}"
        inner, docker_err = deps.maybe_wrap_docker(task, inner, remote_cwd)
        if docker_err:
            return False, docker_err

        ok_cwd, cwd_msg = self._probe_cwd(node, remote_cwd, deps)
        if not ok_cwd:
            return False, cwd_msg

        ok_root, resolved_lease_root, root_err = _resolve_remote_lease_root(
            node, cfg["lease_root"], run_on=deps.run_on
        )
        if not ok_root:
            return False, root_err

        launch_token = str(task.get("launch_token") or secrets.token_hex(16))
        client_id = _client_id()
        task_id = str(task.get("id") or "task")
        task_key = f"{client_id}:{task_id}:{launch_token[:12]}"
        log_path = _lease_log_path(resolved_lease_root, task_id, launch_token)
        progress_file = f"{log_path}.progress.json"
        status_path = _lease_exit_status_path(resolved_lease_root, task_id, launch_token)
        wrapped_cmd = _completion_wrapper(inner, status_path, launch_token)

        wants_gpu = bool(
            cfg["gpus_enabled"]
            and (task.get("gpu_idx") is not None or int(task.get("est_vram_mb") or 0) > 0)
        )
        need_gpus = max(1, int(task.get("gpu_count") or 1)) if wants_gpu else 0
        if wants_gpu and cfg["gpu_monitor_only"]:
            return False, "slurm_lease_capacity: GPU dispatch is monitor-only"
        target_gpu_idx = (
            int(task["gpu_idx"])
            if (wants_gpu and task.get("gpu_idx") is not None)
            else None
        )

        env_dict: dict[str, str] = {
            "SCHEDULEURM_TASK_ID": task_id,
            "SCHEDULEURM_LAUNCH_TOKEN": launch_token,
            "SCHEDULEURM_PROGRESS_FILE": progress_file,
        }
        if need_gpus == 0:
            env_dict["CUDA_VISIBLE_DEVICES"] = ""
        for key, value in deps.safe_extra_env_items(deps.node_launch_extra_env(task)):
            env_dict[str(key)] = str(value)

        reserved_slots = (gpu_lease_slots(task) if wants_gpu else
                          max(1, reserved_cpu_slots_for_task(task, default_cpu_cores=1)))
        if wants_gpu and task.get("gpu_step_cpu_cores"):
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                value = env_dict.get(var, "")
                if not value.isdigit() or not 0 < int(value) <= reserved_slots:
                    env_dict[var] = str(reserved_slots)
            threads_env = str(task.get("gpu_phase_threads_env") or "").strip()
            if threads_env and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", threads_env):
                env_dict[threads_env] = str(reserved_slots)
        info = deps.node_configs.get(node) or {}
        gpu_cap = cfg["max_tasks_per_gpu"]
        est_vram = int(task.get("est_vram_mb") or 0)
        if (0 < est_vram <= int(info.get("small_vram_task_threshold_mb") or 0)
                and info.get("small_vram_max_tasks_per_gpu") is not None):
            gpu_cap = int(info["small_vram_max_tasks_per_gpu"])
        thread_min_free, thread_max_frac, thread_reserve = task_user_thread_policy(task, info)
        selected_card = next((g for g in ((node_state or {}).get("gpus") or [])
                              if g.get("idx") == target_gpu_idx), {})
        broker_payload = {
            "node": cfg["target_node"],
            "task_key": task_key,
            "task_id": task_id,
            "client_id": client_id,
            "cwd": remote_cwd,
            "wrapped_cmd": wrapped_cmd,
            "log_path": log_path,
            "exit_status_path": status_path,
            "exit_status_token": launch_token,
            "env": env_dict,
            "reserved_slots": reserved_slots,
            "cpus_per_slot": cfg["cpus_per_slot"],
            "need_gpus": need_gpus,
            "target_gpu_idx": target_gpu_idx,
            "gpu_gres": cfg["gpu_gres"],
            "gpu_lease_cpus": cfg["gpu_lease_cpus"],
            "max_total_gpus": cfg["max_total_gpus"],
            "max_tasks_per_gpu": gpu_cap,
            "target_lease_id": selected_card.get("lease_id"),
            "batch_parent": selected_card.get("batch_parent") if cfg["batch_steps"] else None,
            "new_gpu_lease": bool(selected_card.get("slurm_lease_expandable")),
            "est_vram_mb": est_vram,
            "gpu_phase_group": str(task.get("gpu_phase_group") or ""),
            "gpu_phase_peer_mb": int(task.get("gpu_phase_peer_mb") or 0),
            "vram_margin_mb": deps.vram_margin_mb,
            "gpu_util_limit": info.get("gpu_util_saturation_pct"),
            "min_free_user_threads": thread_min_free,
            "max_user_thread_fraction": thread_max_frac,
            "launch_user_thread_reserve": thread_reserve,
            "default_user_thread_limit": int(info.get("default_user_thread_limit") or 0),
            "nvidia_smi": cfg["nvidia_smi_path"],
            "nvidia_ld_path": cfg["nvidia_ld_path"],
            "qos": cfg["qos"],
            "partition": cfg["partition"],
            "max_total_cpus": cfg["max_total_cpus"],
            "max_jobs": cfg["max_jobs"],
            "chunk_cpus": cfg["chunk_cpus"],
            "max_lease_cpus": cfg["max_lease_cpus"],
            "idle_timeout_s": cfg["idle_timeout_s"],
            "walltime": cfg["walltime"],
            "lease_start_timeout_s": cfg["lease_start_timeout_s"],
            "agent_python": cfg["agent_python"],
        }
        worker_budget = int(info.get("physical_cores") or info.get("cpu_cores") or 0)
        if worker_budget > 0:
            broker_payload["physical_worker_limit"] = max(
                0, worker_budget - int(info.get("reserved_cpu_cores") or 0)
            )
        needed_ram_mb = max(0, int(task.get("ram_mb") or 0))
        fixed_headroom = info.get("ram_headroom_mb")
        if fixed_headroom is not None:
            ram_headroom_mb = max(0, int(fixed_headroom))
        else:
            frac_raw = info.get("ram_headroom_frac")
            frac = 0.10 if frac_raw is None else float(frac_raw)
            total_for_headroom = int(
                (node_state or {}).get("total_ram_mb") or info.get("ram_mb") or 0
            )
            ram_headroom_mb = max(0, int(total_for_headroom * frac))
        if needed_ram_mb > 0 or ram_headroom_mb > 0:
            broker_payload["needed_ram_mb"] = needed_ram_mb
            broker_payload["ram_headroom_mb"] = ram_headroom_mb

        try:
            ok, resp, err = _invoke_broker(
                node,
                resolved_lease_root,
                cfg["slurm_bin_dir"],
                ["launch"],
                payload=broker_payload,
                timeout=cfg["lease_start_timeout_s"] + 25,
                run_on=deps.run_on,
                deploy_cache=_SHARED_DEPLOY_CACHE,
                deploy_lock=_SHARED_DEPLOY_LOCK,
            )
            received_at = deps.now()
        except subprocess.TimeoutExpired:
            return False, f"slurm lease launch timed out on {node}"
        except Exception as exc:
            return False, f"slurm lease launch error on {node}: {str(exc)[:200]}"

        if not ok or not resp.get("ok"):
            return False, str(resp.get("error") or err or "slurm lease launch failed")

        pid = int(resp.get("pid") or 0)
        if pid <= 0:
            return False, f"slurm lease launch returned invalid pid: {resp}"

        task["remote_pids"] = [pid]
        task["process_group"] = int(resp.get("pgid") or pid)
        start_ticks = resp.get("start_ticks")
        if start_ticks and int(start_ticks) > 0:
            task["remote_pid_start_ticks"] = {str(pid): int(start_ticks)}
        else:
            task.pop("remote_pid_start_ticks", None)
        task["exit_status_path"] = status_path
        task["exit_status_token"] = launch_token
        task["log_path"] = log_path
        task["progress_file"] = progress_file
        task["status"] = "running"
        task["started_at"] = received_at
        remote_started = resp.get("started_at")
        remote_now = resp.get("remote_now")
        if remote_started is not None and remote_now is not None:
            try:
                offset = received_at - float(remote_now)
                task["remote_clock_offset_s"] = round(offset, 6)
                task["remote_started_at"] = float(remote_started)
                task["started_at"] = float(remote_started) + offset
            except (TypeError, ValueError):
                pass
        task["lease_id"] = str(resp.get("lease_id") or "")
        task["lease_slurm_job_id"] = str(resp.get("slurm_job_id") or "")
        task["lease_reserved_slots"] = reserved_slots
        if resp.get("slurm_step_id") is not None:
            task["lease_slurm_step_id"] = str(resp["slurm_step_id"])
        else:
            task.pop("lease_slurm_step_id", None)
        task["lease_task_key"] = task_key
        task["lease_client_id"] = client_id
        if need_gpus > 0 and resp.get("gpu_idx") is not None:
            task["gpu_idx"] = int(resp["gpu_idx"])
        deps.remember_last_placement(task)
        deps.set_current_usage(task, 0, 0, 0.0)
        gpu_note = f" gpu={task['gpu_idx']}" if need_gpus > 0 and task.get("gpu_idx") is not None else ""
        return True, f"lease={task['lease_id']} slurm_job={task['lease_slurm_job_id']}{gpu_note} pid={pid}"

    def batch_probe(self, state: dict) -> dict:
        deps = self.deps
        groups: dict[tuple[str, str], tuple[str, list[dict]]] = {}
        for task in state.get("tasks", []):
            if task.get("status") != "running":
                continue
            node = str(task.get("node") or "")
            if not (task.get("lease_id") or node_uses_slurm_lease(node, deps.node_configs)):
                continue
            cfg = lease_settings_for_node(node, deps.node_configs)
            gkey = (cfg["lease_root"], cfg["slurm_bin_dir"])
            if gkey not in groups:
                groups[gkey] = (node, [])
            groups[gkey][1].append(task)

        merged: dict = {}
        for (lease_root, slurm_bin_dir), (rep_node, tasks) in groups.items():
            specs = [
                {
                    "task_id": str(t["id"]),
                    "task_key": str(t.get("lease_task_key") or ""),
                    "lease_id": str(t.get("lease_id") or ""),
                    "lease_slurm_job_id": str(t.get("lease_slurm_job_id") or ""),
                    "exit_status_path": str(t.get("exit_status_path") or ""),
                    "exit_status_token": str(t.get("exit_status_token") or ""),
                }
                for t in tasks
            ]
            try:
                ok, resp, err = _invoke_broker(
                    rep_node,
                    lease_root,
                    slurm_bin_dir,
                    ["task-probe"],
                    payload={"tasks": specs},
                    timeout=max(15, int(deps.running_probe_timeout_s or 30)),
                    run_on=deps.run_on,
                    deploy_cache=_SHARED_DEPLOY_CACHE,
                    deploy_lock=_SHARED_DEPLOY_LOCK,
                )
            except Exception as exc:
                ok, resp, err = False, {}, str(exc)

            if not ok or not resp.get("ok"):
                msg = err or str(resp.get("error") or "slurm lease task-probe failed")
                for t in tasks:
                    merged[t["id"]] = {
                        "state": "unknown",
                        "alive_pids": [],
                        "vram_mb": 0,
                        "ram_mb": 0,
                        "pcpu": 0.0,
                        "error": msg[:200],
                    }
                continue

            rows = resp.get("results") or {}
            cache = None
            load_cache = getattr(deps, "load_probe_cache", None)
            for t in tasks:
                tid = str(t["id"])
                row = rows.get(tid)
                if not isinstance(row, dict):
                    merged[tid] = {
                        "state": "unknown",
                        "alive_pids": [],
                        "vram_mb": 0,
                        "ram_mb": 0,
                        "pcpu": 0.0,
                        "error": "missing task-probe result from lease broker",
                    }
                    continue
                entry = {
                    "state": str(row.get("state") or "unknown"),
                    "alive_pids": list(row.get("alive_pids") or []),
                    "vram_mb": int(row.get("vram_mb") or 0),
                    "ram_mb": int(row.get("ram_mb") or 0),
                    "pcpu": float(row.get("pcpu") or 0.0),
                }
                # Capacity samples intentionally omit process snapshots. Use
                # the display cache here, outside the dispatcher's state lock.
                if (load_cache and entry["state"] == "alive" and t.get("gpu_idx") is not None
                        and not entry["ram_mb"] and not entry["pcpu"] and not entry["vram_mb"]):
                    if cache is None:
                        cache = load_cache(max_age_s=60)
                    snapshot = (cache.get(t["node"]) or {}).get("process_snapshot") or {}
                    _recover_lease_usage(t, entry, snapshot)
                _apply_lease_exit_status(t, entry, row.get("exit_status"))
                if row.get("pid_identity_mismatch"):
                    entry["pid_identity_mismatch"] = True
                if row.get("error"):
                    entry["error"] = str(row["error"])
                merged[tid] = entry
        return merged

    def kill(self, task: dict, timeout: int = 15) -> tuple[bool, str]:
        tid = str(task.get("id") or "")
        res = self.kill_many([task], timeout=timeout)
        return res.get(tid, (False, "no kill result returned"))

    def kill_many(self, tasks: list[dict], timeout: int = 15) -> dict[str, tuple[bool, str]]:
        deps = self.deps
        groups: dict[tuple[str, str], tuple[str, list[dict]]] = {}
        for task in tasks:
            tid = str(task.get("id") or "")
            if not tid:
                continue
            node = str(task.get("node") or "")
            cfg = lease_settings_for_node(node, deps.node_configs)
            gkey = (cfg["lease_root"], cfg["slurm_bin_dir"])
            if gkey not in groups:
                groups[gkey] = (node, [])
            groups[gkey][1].append(task)

        out: dict[str, tuple[bool, str]] = {}
        for (lease_root, slurm_bin_dir), (rep_node, group_tasks) in groups.items():
            specs = [
                {
                    "task_id": str(t["id"]),
                    "task_key": str(t.get("lease_task_key") or ""),
                    "lease_id": str(t.get("lease_id") or ""),
                    "lease_slurm_job_id": str(t.get("lease_slurm_job_id") or ""),
                    "pgids": deps.task_process_groups(t),
                    "pids": deps.task_pids(t),
                    "timeout": timeout,
                }
                for t in group_tasks
            ]
            try:
                ok, resp, err = _invoke_broker(
                    rep_node,
                    lease_root,
                    slurm_bin_dir,
                    ["kill"],
                    payload={"tasks": specs},
                    timeout=max(20, int(timeout) + 10),
                    run_on=deps.run_on,
                    deploy_cache=_SHARED_DEPLOY_CACHE,
                    deploy_lock=_SHARED_DEPLOY_LOCK,
                )
            except Exception as exc:
                ok, resp, err = False, {}, str(exc)

            if not ok or not resp.get("ok"):
                msg = err or str(resp.get("error") or "slurm lease kill failed")
                for t in group_tasks:
                    out[str(t["id"])] = (False, msg[:200])
                continue
            rows = resp.get("results") or {}
            for t in group_tasks:
                tid = str(t["id"])
                row = rows.get(tid) or {}
                if row.get("ok"):
                    out[tid] = (True, str(row.get("message") or "killed"))
                else:
                    out[tid] = (False, str(row.get("error") or "lease kill failed"))
        return out

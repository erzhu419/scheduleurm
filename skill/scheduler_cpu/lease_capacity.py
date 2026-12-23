"""Slurm lease budgets shared by the CPU batch planner and dispatch wave."""
from __future__ import annotations

from math import ceil

from .capacity import reserved_cpu_slots_for_task


def gpu_lease_slots(task: dict, default_cpu_cores: int = 1) -> int:
    """CPU slots for a GPU lease, reduced only by an explicit step request."""
    return max(1, reserved_cpu_slots_for_task(
        task, default_cpu_cores=default_cpu_cores, gpu_lease=True,
    ))


def _expansion_slots(node: dict, gpu_task: bool) -> int:
    if gpu_task and not node.get("slurm_expandable_gpus"):
        return 0
    free = max(0, int(node.get("free_cpu") or 0))
    return min(free, int(node.get("slurm_lease_expandable_slots") or 0),
               node["slurm_lease_max_cpus"] // node["slurm_cpus_per_slot"])


def lease_fit(node: dict, *, gpu_task: bool = False) -> int:
    """A single process must fit one existing allocation or one new job."""
    free = int(node.get("free_cpu") or 0)
    if not node.get("slurm_lease_active") or "slurm_lease_free_by_job" not in node:
        return free
    kind = "slurm_gpu_lease_free_by_job" if gpu_task else "slurm_lease_free_by_job"
    existing = max(node.get(kind) or [], default=0)
    expand = _expansion_slots(node, gpu_task)
    return max(0, min(free, max(existing, expand)))


def gpu_task_count(gpu: dict) -> int:
    # The local scheduler tracks workers, while the broker also counts the
    # enclosing batch. A newer local launch can precede the next heartbeat.
    local = int(gpu.get("running_task_count") or 0)
    if gpu.get("batch_parent") or gpu.get("slurm_step_id") is not None:
        local += 1
    return max(local, int(gpu.get("lease_task_count") or 0))


def gpu_lease_block_reason(task: dict, gpu: dict, node: dict) -> str:
    """The node's largest available cpuset might belong to a different GPU."""
    if not node.get("slurm_lease_active"):
        return ""
    if gpu.get("gpu_monitor_only") or gpu.get("gpu_telemetry_unavailable"):
        return "lease GPU not verified"
    if gpu.get("batch_parent") and gpu.get("running_task_count"):
        return "waiting for new GPU step heartbeat"
    if gpu.get("slurm_lease_expandable"):
        # An expansion is a placeholder, not an assigned physical GPU. Do not
        # co-locate until the agent confirms the GPU and its memory counters.
        slots = 0 if gpu.get("slurm_lease_pending") else _expansion_slots(node, True)
    else:
        slots = min(max(0, int(node.get("free_cpu") or 0)), int(gpu.get("lease_slots_free") or 0))
    need = gpu_lease_slots(task)
    return f"lease slots {slots}<{need}" if slots < need else ""


def debit_lease(nodes: list, selected: dict, slots: int, *, gpu_idx: int | None = None) -> None:
    """Reserve a best-fit job or charge a new allocation once across peers.

    The caller separately debits free_cpu for the selected node. Lists are
    replaced so a shallow copy of a probe cannot change the original sample.
    """
    if not selected.get("slurm_lease_active") or "slurm_lease_free_by_job" not in selected:
        return
    unit = selected["slurm_cpus_per_slot"]
    limit = min(selected["slurm_lease_max_cpus"], selected["slurm_lease_expandable_slots"] * unit)
    if gpu_idx is not None:
        card = next((g for g in selected["gpus"] if g["idx"] == gpu_idx), None)
        if card is None:
            # In synchronous dispatch Slurm can assign a different physical
            # index from the provisional one before the in-wave debit.
            card = next((g for g in selected["gpus"] if g.get("slurm_lease_expandable")
                         and not g.get("slurm_lease_pending")), None)
            if card is None:
                return
            card["idx"] = gpu_idx
        if not card.get("slurm_lease_expandable"):
            # One cpuset per job, even if a lease exposes several cards.
            for g in selected["gpus"]:
                if g is card or (card.get("lease_id") and g.get("lease_id") == card["lease_id"]):
                    g["lease_slots_free"] = max(0, int(g.get("lease_slots_free") or 0) - slots)
            card["lease_task_count"] = int(card.get("lease_task_count") or 0) + 1
            selected["slurm_gpu_lease_free_by_job"] = list({
                g.get("lease_id") or g["idx"]: g["lease_slots_free"]
                for g in selected["gpus"] if "lease_slots_free" in g
            }.values())
            return
        card["slurm_lease_pending"] = True
        selected["slurm_expandable_gpus"] = max(0, selected["slurm_expandable_gpus"] - 1)
        cpus = min(limit, max(slots * unit, int(selected.get("slurm_gpu_lease_cpus") or 8)))
    else:
        jobs = list(selected["slurm_lease_free_by_job"])
        fit = min(((n, i) for i, n in enumerate(jobs) if n >= slots), default=None)
        if fit:
            jobs[fit[1]] -= slots
            selected["slurm_lease_free_by_job"] = jobs
            return
        # Mirror the broker's 8/16/24 CPU minimum for successive allocations.
        chunk = max(int(selected.get("slurm_lease_chunk_cpus") or 8), min(24, 8 * (len(jobs) + 1)))
        cpus = min(limit, max(slots * unit, chunk))
        jobs.append(max(0, cpus // unit - slots))
        selected["slurm_lease_free_by_job"] = jobs
    selected["slurm_lease_expandable_slots"] = max(
        0, selected["slurm_lease_expandable_slots"] - ceil(cpus / unit))
    for peer in nodes:
        if not peer.get("slurm_lease_active") or peer.get("slurm_lease_pool") != selected["slurm_lease_pool"]:
            continue
        peer["slurm_user_jobs"] += 1
        if peer.get("slurm_max_jobs") and peer["slurm_user_jobs"] >= peer["slurm_max_jobs"]:
            peer["slurm_lease_expandable_slots"] = 0
        if gpu_idx is not None and peer.get("slurm_qos") == selected.get("slurm_qos"):
            gpu_remaining = peer.get("slurm_qos_remaining_gpus")
            if gpu_remaining is not None:
                gpu_remaining = max(0, gpu_remaining - 1)
                peer["slurm_qos_remaining_gpus"] = gpu_remaining
                peer["slurm_expandable_gpus"] = min(peer.get("slurm_expandable_gpus", 0), gpu_remaining)
        remaining = peer.get("slurm_qos_remaining_cpus")
        if remaining is not None and peer.get("slurm_qos") == selected.get("slurm_qos"):
            remaining = max(0, remaining - cpus)
            peer["slurm_qos_remaining_cpus"] = remaining
            peer["slurm_lease_expandable_slots"] = min(
                peer["slurm_lease_expandable_slots"], remaining // peer["slurm_cpus_per_slot"])


def batch_lease_caps(caps: list, states: dict) -> list:
    """Simulate one shard per host, sharing job and CPU limits across hosts."""
    sample = {name: dict(states[name], free_cpu=available)
              for name, available, _ in caps if states.get(name, {}).get("slurm_lease_active")
              and "slurm_lease_free_by_job" in states[name]}
    if not sample:
        return caps
    peers = list(sample.values())
    # When job count is binding, give the most useful hosts first choice.
    ordered = sorted(peers, key=lambda n: (-lease_fit(n), n.get("loadavg", 0)))
    limits = {}
    for i, node in enumerate(ordered):
        slots = lease_fit(node)
        remaining = node.get("slurm_qos_remaining_cpus")
        if remaining is not None:
            contenders = sum(1 for other in ordered[i:]
                             if other["slurm_lease_pool"] == node["slurm_lease_pool"]
                             and other["slurm_qos"] == node["slurm_qos"]
                             and other["slurm_lease_expandable_slots"] > 0
                             and lease_fit(other) > 0)
            share = ceil(remaining / max(1, contenders)) // node["slurm_cpus_per_slot"]
            slots = min(slots, max(share, max(node["slurm_lease_free_by_job"], default=0)))
        if slots:
            debit_lease(peers, node, slots)
        limits[node["name"]] = slots
    return [(name, limits.get(name, cap), total) for name, cap, total in caps
            if limits.get(name, cap) > 0]


def gpu_admission_budget(task: dict, gpu: dict) -> tuple[int, int]:
    """Return additional VRAM and effective free VRAM for this placement."""
    peak = int(task.get("est_vram_mb") or 0)
    free = int(gpu.get("free_mb") or 0)
    if gpu.get("lease_id") and gpu.get("reserved_peak_mb") and not gpu.get("lease_phase_group"):
        free = min(free, max(0, int(gpu.get("total_mb") or 0) - int(gpu["reserved_peak_mb"])))
    if not gpu.get("lease_id") or not (task.get("gpu_phase_group") or gpu.get("lease_phase_group")):
        return peak, free
    from scheduler_slurm_lease.phase_budget import phase_cost
    cost = phase_cost(task, gpu_task_count(gpu), gpu.get("lease_phase_group"),
                      gpu.get("lease_phase_peak_mb"), gpu.get("lease_phase_peer_mb"),
                      int(gpu.get("total_mb") or 0))
    # Only an explicitly locked peer can reuse the first worker's reserved peak.
    if 0 < cost < peak:
        free = int(gpu.get("observed_free_mb", free))
    return cost, free


def unavailable_lease_reason(task: dict, node: dict, info: dict) -> str:
    if (not node.get("slurm_lease_active") or node.get("gpus")
            or not info.get("slurm_lease_gpus_enabled") or int(task.get("est_vram_mb") or 0) <= 0):
        return ""
    if info.get("slurm_lease_gpu_monitor_only"):
        return "Slurm GPU monitor-only"
    total = int(node.get("slurm_total_gpus") or 0)
    allocated = int(node.get("slurm_alloc_gpus") or 0)
    if total and allocated >= total and not node.get("slurm_gpu_lease_count"):
        return f"Slurm GPU {allocated}/{total} allocated outside lease pool"
    return "no reusable or expandable Slurm GPU lease"

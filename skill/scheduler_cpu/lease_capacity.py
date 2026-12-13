"""Slurm lease budgets shared by the CPU batch planner and dispatch wave."""
from __future__ import annotations

from math import ceil


def lease_fit(node: dict) -> int:
    """A single process must fit one existing allocation or one new job."""
    free = int(node.get("free_cpu") or 0)
    if not node.get("slurm_lease_active") or "slurm_lease_free_by_job" not in node:
        return free
    existing = max(node["slurm_lease_free_by_job"], default=0)
    expand = min(int(node.get("slurm_lease_expandable_slots") or 0),
                 node["slurm_lease_max_cpus"] // node["slurm_cpus_per_slot"])
    return max(0, min(free, max(existing, expand)))


def debit_lease(nodes: list, selected: dict, slots: int) -> None:
    """Reserve a best-fit job or charge a new allocation once across peers.

    The caller separately debits free_cpu for the selected node. Lists are
    replaced so a shallow copy of a probe cannot change the original sample.
    """
    if not selected.get("slurm_lease_active") or "slurm_lease_free_by_job" not in selected:
        return
    jobs = list(selected["slurm_lease_free_by_job"])
    fit = min(((n, i) for i, n in enumerate(jobs) if n >= slots), default=None)
    if fit:
        jobs[fit[1]] -= slots
        selected["slurm_lease_free_by_job"] = jobs
        return
    unit = selected["slurm_cpus_per_slot"]
    # Mirror the broker's 8/16/24 CPU minimum for successive allocations.
    chunk = max(int(selected.get("slurm_lease_chunk_cpus") or 8), min(24, 8 * (len(jobs) + 1)))
    limit = min(selected["slurm_lease_max_cpus"], selected["slurm_lease_expandable_slots"] * unit)
    cpus = min(limit, max(slots * unit, chunk))
    jobs.append(max(0, cpus // unit - slots))
    selected["slurm_lease_free_by_job"] = jobs
    selected["slurm_lease_expandable_slots"] = max(
        0, selected["slurm_lease_expandable_slots"] - ceil(cpus / unit))
    for peer in nodes:
        if not peer.get("slurm_lease_active") or peer.get("slurm_lease_pool") != selected["slurm_lease_pool"]:
            continue
        peer["slurm_user_jobs"] += 1
        if peer["slurm_user_jobs"] >= peer["slurm_max_jobs"]:
            peer["slurm_lease_expandable_slots"] = 0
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
                             and other["slurm_lease_expandable_slots"] > 0)
            share = ceil(remaining / max(1, contenders)) // node["slurm_cpus_per_slot"]
            slots = min(slots, max(share, max(node["slurm_lease_free_by_job"], default=0)))
        if slots:
            debit_lease(peers, node, slots)
        limits[node["name"]] = slots
    return [(name, limits.get(name, cap), total) for name, cap, total in caps
            if limits.get(name, cap) > 0]

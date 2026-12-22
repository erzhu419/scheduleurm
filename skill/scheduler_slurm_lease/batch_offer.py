"""Join Slurm allocations with independent physical GPU measurements."""
from __future__ import annotations

from collections import Counter


def add_batch_offers(row: dict, sample: dict, now: float) -> dict:
    """Offer a fresh single-GPU batch allocation without starting an agent."""
    snapshot = sample.get("process_snapshot") or {}
    received = snapshot.get("received_at")
    if not isinstance(received, (float, int)) or not 0 <= now - received <= 60:
        return row
    parents = row.get("batch_parents") or []
    counts = Counter(p.get("gpu_idx") for p in parents)
    cards = list(row.get("lease_gpu_cards") or [])
    occupied = {g.get("idx") for g in cards}
    readings = {g["idx"]: g for g in sample.get("monitor_gpus") or [] if isinstance(g, dict) and "idx" in g}
    recent = snapshot.get("gpu_util_10s") or {}
    spare = []
    for p in parents:
        idx = p["gpu_idx"]
        g = readings.get(idx)
        if (idx in occupied or counts[idx] != 1 or not g or g.get("gpu_telemetry_unavailable")
                or any(type(g.get(k)) is not int for k in ("total_mb", "free_mb", "used_mb"))
                or not 0 <= g["free_mb"] <= g["total_mb"] or not 0 <= g["used_mb"] <= g["total_mb"]):
            continue
        profile = p.get("profile") or {}
        if not profile and (g.get("used_mb") or 0) <= 100:
            continue
        samples = (g.get("util_pct"), recent.get(str(idx), 0))
        if not all(type(u) in (float, int) and 0 <= u <= 100 for u in samples):
            continue
        cards.append(dict(g, util_pct=int(max(samples)), lease_id="offer-" + p["job_id"],
                          slurm_job_id=p["slurm_job_id"], batch_parent=p,
                          lease_slots_free=p["slots"], lease_task_count=1,
                          lease_phase_group=profile.get("group", ""),
                          lease_phase_peak_mb=profile.get("peak_mb", 0),
                          lease_phase_peer_mb=profile.get("peer_mb", 0)))
        spare.append(p["slots"])
    if not spare:
        return row
    return dict(row, lease_gpu_cards=cards,
                gpu_lease_free_by_job=list(row.get("gpu_lease_free_by_job") or []) + spare,
                free_slots=int(row.get("free_slots") or 0) + sum(spare),
                lease_slots_free=int(row.get("lease_slots_free") or 0) + sum(spare),
                lease_slots_total=int(row.get("lease_slots_total") or 0) + sum(spare))

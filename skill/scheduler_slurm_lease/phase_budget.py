"""Shared by placement and the standalone Python 3.6 Slurm broker."""


def phase_cost(task, active_count, group, peak_mb, peer_mb, total_mb):
    """Return full peak, a single coordinated sibling's cost, or -1 to refuse.

    A phase group promises a device-wide lock around high-memory subprocesses.
    Never discount a normal task, a third worker or a mismatched reservation.
    """
    peak = int(task.get("est_vram_mb") or 0)
    incoming = task.get("gpu_phase_group")
    if not active_count or not (incoming or group):
        return peak
    peer = int(task.get("gpu_phase_peer_mb") or 0)
    if (active_count != 1 or not group or incoming != group or not 0 < peer < peak
            or peer != peer_mb or peak != peak_mb or peak + peer > total_mb):
        return -1
    return peer

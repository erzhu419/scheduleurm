"""Publish a local shadow of Scheduleurm SSH CPU commitments."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

try:
    from scheduler_cpu.capacity import reserved_cpu_slots_for_task
    from scheduler_state.io import atomic_write_json
except ModuleNotFoundError:
    from ..scheduler_cpu.capacity import reserved_cpu_slots_for_task
    from ..scheduler_state.io import atomic_write_json


SHARED_NODES = tuple(f"node{i:03d}" for i in range(1, 7))
MAX_SAMPLE_AGE_S = 180


def publish_cpu_shadow(output_dir, state, nodes, *, now):
    """Publish eligible observations without inferring SSH usage from host load."""
    counts = {node: {"launching": 0, "running": 0} for node in SHARED_NODES}
    for task in state["tasks"]:
        node = task.get("node") or task.get("assigned_node")
        status = task.get("status")
        if (node not in counts or status not in counts[node]
                or task.get("origin") != "scheduleurm"
                or task.get("auto_adopted") or task.get("slurm_job_id")):
            continue
        counts[node][status] += reserved_cpu_slots_for_task(
            task, default_cpu_cores=1
        )

    by_name = {node.get("name"): node for node in nodes}
    rows = []
    for name, committed in counts.items():
        probe = by_name.get(name, {})
        sampled_at = probe.get("cpu_probe_started_at")
        physical = probe.get("total_cpu")
        logical = probe.get("cores")
        eligible = (
            probe.get("alive") is True
            and not probe.get("transport_waiting")
            and isinstance(sampled_at, (float, int))
            and 0 <= now - sampled_at <= MAX_SAMPLE_AGE_S
            and isinstance(physical, int) and physical > 0
            and isinstance(logical, int) and logical >= physical
            and logical % physical == 0
        )
        rows.append({
            "node": name,
            "probe_started_at": sampled_at,
            "physical_cpus": physical,
            "logical_cpus": logical,
            "launching_physical_cpus": committed["launching"],
            "running_physical_cpus": committed["running"],
            "external_logical_cpus": (
                sum(committed.values()) * (logical // physical)
                if eligible else None
            ),
        })

    output_dir = Path(output_dir)
    atomic_write_json(
        output_dir / "cpu-shadow.json", {"written_at": now, "nodes": rows}, indent=None
    )
    usable = [row for row in rows if row["external_logical_cpus"] is not None]
    if not usable:
        return
    oldest = min(row["probe_started_at"] for row in usable)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output_dir, prefix=".external-cpu.", delete=False
    ) as staged:
        path = Path(staged.name)
        try:
            for row in usable:
                staged.write(f"{row['node']} {row['external_logical_cpus']}\n")
            staged.flush()
            os.utime(path, (oldest, oldest))
            os.replace(path, output_dir / "external-cpu.tsv")
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True, type=Path, help="Queue JSON with a tasks list")
    parser.add_argument("--probes", required=True, type=Path, help="JSON list of node observations")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    with args.queue.open(encoding="utf-8") as handle:
        state = json.load(handle)
    with args.probes.open(encoding="utf-8") as handle:
        nodes = json.load(handle)
    publish_cpu_shadow(args.output_dir, state, nodes, now=time.time())


if __name__ == "__main__":
    main()

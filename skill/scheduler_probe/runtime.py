"""Runtime-bound node probe wrappers for scheduler.py."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

from .all import WatchCapacityProbes
from .sudo_cpu import with_lease_process_snapshots
from .running_wiring import build_slurm_lease_probe_deps as _build_slurm_lease_probe_deps
from scheduler_slurm_lease.backend import (
    probe_slurm_lease_nodes_batch as _probe_slurm_lease_nodes_batch_impl,
)

try:
    from algorithm.experiments.theorem_measurement_reservation import (
        fold_measurement_reservations_into_probe as _fold_measurement_reservations,
    )
except Exception:
    def _fold_measurement_reservations(nodes):
        return nodes


def _ns(namespace: Mapping[str, Any], name: str) -> Any:
    return namespace[name]


def build_probe_runtime_exports(namespace: dict[str, Any]) -> dict[str, Any]:
    watch_capacity = WatchCapacityProbes()
    watch_leases = WatchCapacityProbes()
    def _windows_host_extras_deps():
        return _ns(namespace, "_build_windows_host_extras_deps")(namespace)

    def _probe_windows_host_extras(timeout_s: float = 4.0) -> dict:
        return _ns(namespace, "_probe_windows_host_extras_impl")(
            timeout_s,
            deps=_ns(namespace, "_windows_host_extras_deps")(),
        )

    def _windows_node_probe_deps():
        return _ns(namespace, "_build_windows_node_probe_deps")(namespace)

    def _probe_windows_node(name: str) -> dict:
        return _ns(namespace, "_probe_windows_node_impl")(
            name,
            deps=_ns(namespace, "_windows_node_probe_deps")(),
        )

    def _cpu_only_sudo_probe_cmd() -> str:
        return _ns(namespace, "_cpu_only_sudo_probe_cmd_impl")()

    def _parse_cpu_only_sudo_probe(name: str, body: str) -> dict:
        return _ns(namespace, "_parse_cpu_only_sudo_probe_impl")(
            name,
            body,
            node_configs=_ns(namespace, "NODES"),
        )

    def _sudo_cpu_batch_probe_deps():
        return _ns(namespace, "_build_sudo_cpu_batch_probe_deps")(namespace)

    def _probe_sudo_cpu_nodes_batch(names: list[str]) -> dict:
        return _ns(namespace, "_probe_sudo_cpu_nodes_batch_impl")(
            names,
            deps=_ns(namespace, "_sudo_cpu_batch_probe_deps")(),
        )

    def _slurm_lease_probe_deps():
        return _build_slurm_lease_probe_deps(namespace)

    def _probe_slurm_lease_nodes_batch(names: list[str]) -> dict:
        return _probe_slurm_lease_nodes_batch_impl(
            names,
            deps=_slurm_lease_probe_deps(),
        )

    def probe_node(name):
        return _ns(namespace, "_probe_node_impl")(
            name,
            deps=_ns(namespace, "_probe_node_deps")(),
        )

    def _probe_node_deps():
        return _ns(namespace, "_build_probe_node_deps")(namespace)

    def _probe_all_deps():
        return _ns(namespace, "_build_probe_all_deps")(namespace)

    def probe_all(*, publish=None, watch_lease_names=()):
        deps = _ns(namespace, "_probe_all_deps")()
        if watch_lease_names:
            deps = replace(deps, node_configs={
                name: info for name, info in deps.node_configs.items() if name not in watch_lease_names
            })
        nodes = _ns(namespace, "_probe_all_nodes_impl")(
            deps=deps,
            publish=publish,
        )
        if watch_lease_names:
            # Display takes the last completed sample. Only the independent
            # broker worker can publish CPU lease capacity to the dispatcher.
            fresh = {row["name"]: row for row in watch_leases.samples()}
            if len(fresh) < len(watch_lease_names):
                cached = deps.load_probe_cache()
                for name in watch_lease_names:
                    if name not in fresh and name in cached:
                        fresh[name] = {**cached[name], "transport_waiting": True}
            nodes.extend(fresh.values())
        # Capacity has already been published. Only the display/cache copies
        # receive the optional process telemetry.
        nodes = with_lease_process_snapshots(
            nodes, node_configs=namespace["NODES"], run_on=namespace["run_on"],
        )
        _ns(namespace, "_save_node_probe_cache")({
            str(node.get("name")): node
            for node in nodes
            if node.get("name")
        })
        return nodes

    def _start_watch_capacity_probes() -> bool:
        names = [name for name, info in namespace["NODES"].items()
                 if info.get("slurm_lease") and not info.get("retired") and not info.get("monitor_only")]
        notify = _ns(namespace, "notify")
        probe = _ns(namespace, "probe_all")
        if not names:
            return watch_capacity.start(probe, notify)

        def lease_sweep(*, publish):
            rows = _ns(namespace, "_probe_slurm_lease_nodes_batch")(names)
            for node in _ns(namespace, "_fold_claims_into_probe")(list(rows.values())):
                if not node.get("transport_waiting"):
                    publish(node)

        # Slow display or GPU routes must not prevent a fresh CPU broker RPC.
        started = watch_leases.start(lease_sweep, notify)
        other = watch_capacity.start(
            lambda publish: probe(publish=publish, watch_lease_names=names), notify)
        return started or other

    def _watch_capacity_samples(*, consume=False):
        return (watch_capacity.samples(consume=consume)
                + watch_leases.samples(consume=consume))

    def probe_all_cached(max_age_s: int = 30):
        cached = _ns(namespace, "_load_node_probe_cache")(max_age_s=max_age_s)
        expected = [
            name
            for name, info in _ns(namespace, "NODES").items()
            if not (info or {}).get("monitor_only")
            and not (info or {}).get("retired")
        ]
        if cached and all(name in cached for name in expected):
            return [cached[name] for name in expected]
        return probe_all()

    def _claim_probe_fold_deps():
        return _ns(namespace, "_build_claim_probe_fold_deps")(namespace)

    def _fold_claims_into_probe(nodes: list) -> list:
        folded = _ns(namespace, "_fold_claims_into_probe_impl")(
            nodes,
            deps=_ns(namespace, "_claim_probe_fold_deps")(),
        )
        return _fold_measurement_reservations(folded)

    return {
        "_windows_host_extras_deps": _windows_host_extras_deps,
        "_probe_windows_host_extras": _probe_windows_host_extras,
        "_windows_node_probe_deps": _windows_node_probe_deps,
        "_probe_windows_node": _probe_windows_node,
        "_cpu_only_sudo_probe_cmd": _cpu_only_sudo_probe_cmd,
        "_parse_cpu_only_sudo_probe": _parse_cpu_only_sudo_probe,
        "_sudo_cpu_batch_probe_deps": _sudo_cpu_batch_probe_deps,
        "_probe_sudo_cpu_nodes_batch": _probe_sudo_cpu_nodes_batch,
        "_slurm_lease_probe_deps": _slurm_lease_probe_deps,
        "_probe_slurm_lease_nodes_batch": _probe_slurm_lease_nodes_batch,
        "probe_node": probe_node,
        "_probe_node_deps": _probe_node_deps,
        "_probe_all_deps": _probe_all_deps,
        "probe_all": probe_all,
        "_start_watch_capacity_probes": _start_watch_capacity_probes,
        "_watch_capacity_samples": _watch_capacity_samples,
        "probe_all_cached": probe_all_cached,
        "_claim_probe_fold_deps": _claim_probe_fold_deps,
        "_fold_claims_into_probe": _fold_claims_into_probe,
    }

from __future__ import annotations

import threading
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from time import monotonic
from typing import Callable

try:
    from scheduler_transport.budget import TransportBusy
except ModuleNotFoundError:
    from ..scheduler_transport.budget import TransportBusy


@dataclass(frozen=True)
class ProbeAllDeps:
    node_configs: dict
    max_workers: int
    route_max_workers: int
    outer_ssh_route_key: Callable[[str], object]
    probe_all_route_failures: Callable[[], dict]
    probe_node: Callable[[str], dict]
    fold_claims_into_probe: Callable[[list], list]
    load_probe_cache: Callable[[], dict] = lambda: {}
    probe_slurm_lease_batch: Callable[[list[str]], dict] | None = None


def probe_all_nodes(*, deps: ProbeAllDeps, publish=None) -> list:
    try:
        route_failures = deps.probe_all_route_failures()
    except TransportBusy:
        route_failures = {}
    precomputed = {}
    route_limits = {
        key: threading.Semaphore(deps.route_max_workers)
        for key in {deps.outer_ssh_route_key(name) for name in deps.node_configs}
        if key
    }
    probe_names = [
        name for name, info in deps.node_configs.items()
        if not (info or {}).get("monitor_only")
        and not (info or {}).get("retired")
    ]
    if deps.probe_slurm_lease_batch is not None:
        lease_names = [
            name for name in probe_names
            if (deps.node_configs.get(name) or {}).get("slurm_lease")
            and deps.outer_ssh_route_key(name) not in route_failures
        ]
        if lease_names:
            try:
                batch_res = deps.probe_slurm_lease_batch(lease_names) or {}
                if isinstance(batch_res, dict):
                    precomputed.update(batch_res)
            except Exception:
                pass
    workers = max(1, min(len(probe_names), deps.max_workers))

    def probe_or_route_down(name):
        if name in precomputed:
            return precomputed[name]
        key = deps.outer_ssh_route_key(name)
        if key in route_failures:
            return {
                "name": name,
                "alive": False,
                "error": f"ssh login route down: {route_failures[key]}",
            }
        if key in route_limits:
            with route_limits[key]:
                return deps.probe_node(name)
        return deps.probe_node(name)

    if publish is not None:
        # Fold claims before a sample is eligible for dispatch. Waiting on one
        # route must not delay the publication of peer nodes.
        def probe_and_publish(name):
            node = probe_or_route_down(name)
            if not node.get("transport_waiting"):
                node = deps.fold_claims_into_probe([node])[0]
                publish(node)
            return node

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(probe_and_publish, name): name for name in probe_names}
            by_name = {futures[future]: future.result() for future in as_completed(futures)}
        nodes = [by_name[name] for name in probe_names]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            nodes = list(executor.map(probe_or_route_down, probe_names))
    cached = deps.load_probe_cache()
    for index, node in enumerate(nodes):
        if node.get("transport_waiting") and node["name"] in cached:
            nodes[index] = {**cached[node["name"]],
                            "transport_waiting": True, "error": node["error"]}
    return nodes if publish is not None else deps.fold_claims_into_probe(nodes)


class WatchCapacityProbes:
    """Single-flight capacity sweep with independently consumable node samples."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ready = {}
        self._consumed = set()
        self._worker = None

    def start(self, probe, notify):
        def publish(node):
            with self._lock:
                self._ready[node["name"]] = (monotonic(), node)
                self._consumed.discard(node["name"])

        def run():
            try:
                probe(publish=publish)
            except Exception as exc:
                notify("watch_capacity_probe_error", {"error": str(exc)[:200]}, feishu_enabled=False)

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return False
            self._worker = threading.Thread(target=run, name="scheduleurm-capacity-probes", daemon=True)
            self._worker.start()
            return True

    def samples(self, *, consume=False):
        with self._lock:
            now = monotonic()
            self._ready = {name: row for name, row in self._ready.items() if now - row[0] <= 60}
            self._consumed.intersection_update(self._ready)
            nodes = [
                copy.deepcopy(row[1]) for name, row in sorted(self._ready.items())
                if not consume or name not in self._consumed
            ]
            if consume:
                self._consumed.update(node["name"] for node in nodes)
            return nodes

from __future__ import annotations

from dataclasses import replace
from threading import Event

from skill.scheduler_probe import all as probe_module
from skill.scheduler_probe.all import ProbeAllDeps, WatchCapacityProbes, probe_all_nodes


def _deps(
    *,
    node_configs,
    route_failures=None,
    probe_results=None,
    calls=None,
    folded=None,
    max_workers=1,
):
    route_failures = route_failures or {}
    probe_results = probe_results or {}
    calls = calls if calls is not None else []
    folded = folded if folded is not None else []

    def probe_node(name):
        calls.append(name)
        return probe_results.get(name, {"name": name, "alive": True, "gpus": []})

    def fold(nodes):
        folded.append(list(nodes))
        return [{"folded": True, **node} for node in nodes]

    return ProbeAllDeps(
        node_configs=node_configs,
        max_workers=max_workers,
        route_max_workers=2,
        outer_ssh_route_key=lambda name: (node_configs.get(name) or {}).get("route_key"),
        probe_all_route_failures=lambda: dict(route_failures),
        probe_node=probe_node,
        fold_claims_into_probe=fold,
    )


def test_probe_all_skips_monitor_only_and_folds_probe_results():
    calls = []
    folded = []
    deps = _deps(
        node_configs={
            "local": {},
            "dashboard-only": {"monitor_only": True},
        },
        calls=calls,
        folded=folded,
    )

    result = probe_all_nodes(deps=deps)

    assert calls == ["local"]
    assert folded == [[{"name": "local", "alive": True, "gpus": []}]]
    assert result == [{"folded": True, "name": "local", "alive": True, "gpus": []}]


def test_probe_all_collapses_outer_route_failures_without_calling_probe_node():
    calls = []
    folded = []
    deps = _deps(
        node_configs={
            "node001": {"route_key": ("jump", "hpc")},
            "node002": {"route_key": ("jump", "hpc")},
            "node007": {"route_key": ("direct", "node007")},
        },
        route_failures={("jump", "hpc"): "outer ssh route timed out"},
        calls=calls,
        folded=folded,
    )

    result = probe_all_nodes(deps=deps)

    assert calls == ["node007"]
    assert result == [
        {
            "folded": True,
            "name": "node001",
            "alive": False,
            "error": "ssh login route down: outer ssh route timed out",
        },
        {
            "folded": True,
            "name": "node002",
            "alive": False,
            "error": "ssh login route down: outer ssh route timed out",
        },
        {"folded": True, "name": "node007", "alive": True, "gpus": []},
    ]
    assert folded and len(folded[0]) == 3


def test_probe_all_handles_empty_inventory():
    folded = []
    deps = _deps(node_configs={}, folded=folded)

    assert probe_all_nodes(deps=deps) == []
    assert folded == [[]]


def test_transport_wait_preserves_known_node_health():
    deps = _deps(node_configs={"node001": {}}, probe_results={
        "node001": {"name": "node001", "alive": None, "transport_waiting": True,
                    "error": "TRANSPORT_WAIT: gpu2"}})
    deps = replace(deps, load_probe_cache=lambda: {
        "node001": {"name": "node001", "alive": True, "free_cpu": 10}})
    node = probe_all_nodes(deps=deps)[0]
    assert node["alive"] is True
    assert node["transport_waiting"] is True


def test_watch_consumes_fast_node_without_waiting_and_never_uses_stale_capacity(monkeypatch):
    release = Event()
    published = Event()
    clock = [0]
    monkeypatch.setattr(probe_module, "monotonic", lambda: clock[0])
    batch = WatchCapacityProbes()

    def sweep(*, publish):
        publish({"name": "fast", "alive": True})
        published.set()
        assert release.wait(3)
        publish({"name": "slow", "alive": True})

    assert batch.start(sweep, notify=lambda *_a, **_kw: None)
    try:
        assert published.wait(3)
        assert not batch.start(sweep, notify=lambda *_a, **_kw: None)
        assert batch.samples(consume=True) == [{"name": "fast", "alive": True}]
        assert batch.samples(consume=True) == []
    finally:
        release.set()
        batch._worker.join(3)
    assert batch.samples() == [{"name": "fast", "alive": True}, {"name": "slow", "alive": True}]
    clock[0] = 61
    assert batch.samples(consume=True) == []


def test_watcher_refreshes_lease_capacity_while_other_inventory_is_blocked():
    from skill.scheduler_probe.runtime import build_probe_runtime_exports
    import time
    started, release = Event(), Event()
    calls = []

    def sweep(*, publish, watch_lease_names):
        assert watch_lease_names == ["node001"]
        started.set()
        assert release.wait(3)

    def leases(names):
        calls.append(1)
        return {"node001": {"name": "node001", "free_cpu": len(calls)}}

    runtime = build_probe_runtime_exports({
        "NODES": {"node001": {"slurm_lease": True}, "other": {}},
        "_probe_slurm_lease_nodes_batch": leases, "probe_all": sweep,
        "_fold_claims_into_probe": lambda rows: rows, "notify": lambda *a, **k: None,
    })
    try:
        for iteration in (1, 2):
            assert runtime["_start_watch_capacity_probes"]()
            assert started.wait(3)
            deadline = time.monotonic() + 2
            while runtime["_watch_capacity_samples"]() != [
                    {"name": "node001", "free_cpu": iteration}] and time.monotonic() < deadline:
                time.sleep(.01)
            assert runtime["_watch_capacity_samples"](consume=True) == [
                {"name": "node001", "free_cpu": iteration}]
            assert runtime["_watch_capacity_samples"](consume=True) == []
    finally:
        release.set()

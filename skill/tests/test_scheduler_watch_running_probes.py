import threading

from skill.scheduler_running.watch_probe import WatchRunningProbes
from skill.scheduler_watch.loop_runtime import build_watch_loop_runtime_exports


def test_fast_node_is_published_while_slow_node_is_still_running():
    state = {"tasks": [
        {"id": "fast", "node": "node002", "status": "running", "launch_token": "a"},
        {"id": "slow", "node": "node003", "status": "running", "launch_token": "b"},
    ]}
    fast_ready = threading.Event()
    release_slow = threading.Event()
    probes = WatchRunningProbes()

    def probe(snapshot):
        task = snapshot["tasks"][0]
        if task["id"] == "slow":
            assert release_slow.wait(3)
        return {task["id"]: {"state": "dead"}}

    def notify(event, data, **kwargs):
        if event == "watch_running_probe_node" and data["node"] == "node002":
            fast_ready.set()

    kwargs = dict(
        snapshot=lambda _purpose: state,
        due=lambda _state: True,
        probe=probe,
        diagnose=lambda results, ids, **kwargs: {tid: {"diagnosis": "ok"} for tid in ids},
        notify=notify,
        max_workers=2,
    )
    assert probes.start(**kwargs)
    try:
        assert fast_ready.wait(3)
        assert not probes.start(**kwargs)
        assert probes.take(state) == (
            {"fast": {"state": "dead"}}, {"fast"}, {"fast": {"diagnosis": "ok"}},
        )
        assert probes.take(state) == ({}, set(), {})
    finally:
        release_slow.set()
        probes._worker.join(3)
    changed = {"tasks": [dict(state["tasks"][1], launch_token="new")]}
    assert probes.take(changed) == ({}, set(), {})


def test_auto_adopt_returns_without_waiting_for_process_scan(tmp_path):
    release = threading.Event()
    entered = threading.Event()
    calls = []

    def collect(**kwargs):
        calls.append(kwargs)
        entered.set()
        assert release.wait(3)
        return {"completed": True}

    runtime = build_watch_loop_runtime_exports({
        "STATE_DIR": tmp_path,
        "_collect_external_task_probe_data": collect,
        "AUTO_ADOPT_INTERVAL_S": 60,
        "notify": lambda *_args, **_kwargs: None,
    })
    poll = runtime["_poll_watch_auto_adopt"]
    nodes = [{"name": "ready", "alive": True}, {"name": "down", "alive": False}]
    assert poll(nodes) is None
    try:
        assert entered.wait(3)
        assert poll(nodes) is None
        assert calls == [{"eligible_node_names": {"ready"}}]
    finally:
        release.set()
        for worker in threading.enumerate():
            if worker.name == "scheduleurm-auto-adopt":
                worker.join(3)
    assert poll(nodes) == {"completed": True}


def test_lease_tasks_share_one_broker_probe_and_keep_per_node_diagnostics():
    tasks = [{"id": name, "node": name, "status": "running", "lease_id": name + "_job"}
             for name in ("node001", "node003", "node005")]
    probes = WatchRunningProbes()
    calls, nodes = [], []

    def probe(snapshot):
        calls.append([t["id"] for t in snapshot["tasks"]])
        return {t["id"]: {"state": "alive"} for t in snapshot["tasks"]}

    assert probes.start(
        snapshot=lambda _: {"tasks": tasks}, due=lambda _: True, probe=probe,
        diagnose=lambda *a, **kw: {},
        notify=lambda event, data, **kwargs: nodes.append(data["node"]), max_workers=4,
    )
    probes._worker.join(3)
    assert calls == [["node001", "node003", "node005"]]
    assert sorted(nodes) == calls[0]
    assert probes.take({"tasks": tasks})[1] == set(calls[0])


def test_claim_cleanup_cannot_stall_dispatch_or_release_new_launch(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    state = {"tasks": []}
    stale = []
    calls = []

    def maintain(tasks, nodes, *, deps):
        calls.append(1)
        entered.set()
        assert release.wait(3)
        stale.extend(deps.stale_claim_task_ids([]))
        done.set()

    runtime = build_watch_loop_runtime_exports({
        "STATE_DIR": tmp_path, "NODES": {}, "load_state": lambda: state,
        "state_lock": lambda **kw: nullcontext(), "_tend_scheduler_claims": maintain,
        "_claim_tending_deps": lambda: SimpleNamespace(stale_claim_task_ids=lambda _: ["new", "old"]),
        "notify": lambda *a, **kw: None,
    })
    runtime["_tend_claims_for_watch"]()
    assert entered.wait(3)
    runtime["_tend_claims_for_watch"]()
    state["tasks"] = [{"id": "new", "status": "launching"}]
    release.set()
    assert done.wait(3) and stale == ["old"] and calls == [1]

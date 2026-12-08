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

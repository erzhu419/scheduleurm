import gc
import json
import math
from pathlib import Path

import pytest

from skill.scheduler_state import io
from skill.scheduler_tui_snapshot import active_path, read_active_state


def _save(path, state):
    io.save_scheduler_state(
        state, queue_file=path, allow_env="TEST_QUEUE_ALLOW_RESET",
        empty_guard_min_tasks=10, empty_guard_min_active=1,
    )


def _large_state():
    return {
        "next_id": 502,
        "tasks": [
            {"id": f"t{i}", "status": "done", "result_dir": f"/remote/{i}",
             "description": "x" * 8500}
            for i in range(500)
        ] + [{"id": "t500", "status": "running", "description": "测试"}],
    }


def test_large_queue_uses_matching_view_and_preserves_all_unsynced_tasks(tmp_path, monkeypatch):
    path = tmp_path / "queue.json"
    state = _large_state()
    _save(path, state)
    assert json.loads(path.read_bytes()) == state
    assert active_path(path).stat().st_size < 1024
    assert len(state["tasks"]) == 501
    with monkeypatch.context() as m:
        m.setattr(json, "load", lambda *_: pytest.fail("full queue read"))
        assert read_active_state(path) == {"next_id": 502, "tasks": state["tasks"][-1:]}
    replacement = tmp_path / "replacement"
    new = {"tasks": [{"id": "t501", "status": "launching"}]}
    replacement.write_text(json.dumps(new))
    replacement.replace(path)
    assert read_active_state(path) == new
    active_path(path).write_text("broken")
    assert read_active_state(path) == new


def test_view_write_failure_does_not_invalidate_queue(tmp_path, monkeypatch):
    path = tmp_path / "queue.json"
    state = _large_state()
    replace = io.os.replace

    def fail_view(src, dst):
        if Path(dst) == active_path(path):
            raise OSError("cache unavailable")
        return replace(src, dst)

    monkeypatch.setattr(io.os, "replace", fail_view)
    _save(path, state)
    assert json.loads(path.read_bytes()) == state
    assert read_active_state(path)["tasks"] == state["tasks"][-1:]


def test_queue_numbers_and_surrogates_roundtrip_in_both_encoders(tmp_path):
    path = tmp_path / "queue.json"
    state = {"tasks": [{"status": "done", "id": str(i)} for i in range(500)],
             "values": [10**35, -(10**40), float("inf"), -float("inf"), float("nan")]}
    for text in ("记录😀", "bad\udfff"):
        state["label"] = text
        _save(path, state)
        roundtrip = json.loads(path.read_bytes())
        assert roundtrip["label"] == text
        assert roundtrip["values"][:4] == state["values"][:4]
        assert math.isnan(roundtrip["values"][4])


@pytest.mark.parametrize("enabled", [True, False])
def test_queue_decode_restores_gc_after_corruption(enabled):
    previous = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(json.JSONDecodeError):
            io._decode_queue("[" + " " * (4 * 1024 * 1024))
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if previous else gc.disable)()

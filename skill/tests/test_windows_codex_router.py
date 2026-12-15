"""Exercise the native Windows router without accessing any installed CLI."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
import threading
import time

import pytest

from skill.scheduler_windows import codex_cli as cli, codex_router as router


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root = tmp_path / "native accounts"
    monkeypatch.setenv("SCHEDULEURM_CODEX_ACCOUNTS_ROOT", str(root))
    monkeypatch.delenv("SCHEDULEURM_CODEX_ROUTER_PY", raising=False)
    monkeypatch.setattr(router, "find_cli", lambda: pytest.fail("unexpected quota probe"))
    entries = {}
    for alias, used in zip("abcd", (25, 50, 75, 100)):
        home = root / alias
        home.mkdir(parents=True)
        (home / "auth.json").write_text("{}")
        entries[alias] = dict(alias=alias, codex_home=str(home), fetched_at=time.time(),
                              primary_used_pct=used)
    state = router.get_state_dir(root)
    state.mkdir()
    router._write(state / "quota_cache.json", {"entries": entries})
    return root


def reserve(stack, root, **kwargs):
    home, _ = stack.enter_context(router.slot(root, **kwargs))
    return home.name


def test_eight_slots_move_only_as_they_are_released(pool, monkeypatch):
    router.set_manual_override("a", accounts_root=pool)
    entered = threading.Event()
    select = router._select

    def choose(*args, **kwargs):
        result = select(*args, **kwargs)
        if result is None:
            entered.set()
        return result

    monkeypatch.setattr(router, "_select", choose)
    with ThreadPoolExecutor(1) as executor, ExitStack() as stack:
        old = [stack.enter_context(ExitStack()) for _ in range(8)]
        assert [reserve(item, pool) for item in old] == ["a"] * 8
        waiting = executor.submit(reserve, stack, pool)
        assert entered.wait(3) and not waiting.done()
        router.set_manual_override("b", accounts_root=pool)
        for i, item in enumerate(old):
            item.close()
            assert (waiting.result(timeout=3) if i == 0 else reserve(stack, pool)) == "b"
            active = router._live(router.get_state_dir(pool))
            assert Counter(r["alias"] for r in active.values()) == Counter(a=7-i, b=i+1)
    assert not router._live(router.get_state_dir(pool))


def test_batch_preserves_capacity_and_ignores_manual(pool):
    router.set_manual_override("c", accounts_root=pool)
    with ExitStack() as stack:
        assignments = [reserve(stack, pool, batch=True) for _ in range(24)]
        assert Counter(assignments) == {"a": 8, "b": 8, "c": 8}
        assert assignments[:3] == ["a", "b", "c"]
        live = router._live(router.get_state_dir(pool))
        assert router._select(pool, live, dict(router.discover_accounts(pool)),
                              batch=True, owner=None) is None
        assert all(r["kind"] == "standalone" for r in live.values())
    assert router.get_manual_override(pool)["alias"] == "c"


def test_resume_and_fork_never_switch_to_another_profile(pool):
    tid = "abcde123-4567-89ab-cdef-0123456789ab"
    router.set_manual_override("b", accounts_root=pool)
    for alias in ("a", "b"):
        folder = pool / alias / "sessions" / "year"
        folder.mkdir(parents=True)
        (folder / f"rollout-date-{tid if alias == 'a' else 'other'}.jsonl").touch()
    for args in (["resume", tid], ["exec", "--json", "fork", tid],
                 ["exec", "-m", "model", "resume", "--json", tid]):
        owner = cli._thread_owner(pool, args)
        assert owner == "a"
        with ExitStack() as stack:
            assert reserve(stack, pool, owner=owner) == "a"
    assert cli._thread_owner(pool, ["exec", "--", "resume"]) is None
    with pytest.raises(ValueError, match="unique"):
        cli._thread_owner(pool, ["resume", "--last"])


def test_live_child_blocks_logout_and_quota_controls_admission(pool):
    state = router.get_state_dir(pool)
    router._write(state / "reservations.json", {
        "live": dict(alias="a", pid=0, child_pid=os.getpid(), kind="cli"),
        "dead": dict(alias="b", pid=0, kind="cli"),
    })
    with pytest.raises(ValueError, match="in use"), router.slot(pool, login="a"):
        pytest.fail("sign-in must not start")
    router.set_manual_override("d", accounts_root=pool)
    with ExitStack() as stack:
        assert reserve(stack, pool) == "a"
    cache = state / "quota_cache.json"
    data = json.loads(cache.read_text())
    for row in data["entries"].values():
        row["ordinary_usage_allowed"] = False
    router._write(cache, data)
    with pytest.raises(RuntimeError, match="verified quota"), router.slot(pool):
        pytest.fail("no verified account")
    router.invalidate_login(pool, "b", logout=True)
    assert router.get_manual_override(pool)["alias"] == "d"
    router.invalidate_login(pool, "d", logout=True)
    assert router.get_manual_override(pool) is None


@pytest.mark.parametrize("alias", ["..", "bad name", "../outside", r"..\outside", "NUL", "com1", "A:"])
def test_alias_is_one_safe_directory(pool, alias):
    with pytest.raises(ValueError):
        router.account_home(pool, alias)

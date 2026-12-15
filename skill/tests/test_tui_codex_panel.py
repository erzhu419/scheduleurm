import asyncio
import base64
from dataclasses import dataclass
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from textual.widgets import DataTable

from skill import tui, tui_codex_panel as cpanel


@dataclass
class _StubVoucher:
    expires_at: float


@dataclass
class _StubAccountSnapshot:
    alias: str
    codex_home: str
    email: str = ""
    primary_used_pct: float | None = None
    secondary_used_pct: float | None = None
    credits_balance: float | None = None
    reset_credits: list | None = None
    fetched_at: float | None = None
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            alias=data["alias"],
            codex_home=data.get("codex_home", ""),
            email=data.get("email", ""),
            primary_used_pct=data.get("primary_used_pct"),
            secondary_used_pct=data.get("secondary_used_pct"),
            credits_balance=data.get("credits_balance"),
            reset_credits=data.get("reset_credits"),
            fetched_at=data.get("fetched_at"),
            error=data.get("error"),
        )


@dataclass
class _StubRanked:
    snapshot: _StubAccountSnapshot
    tier: int
    tier_label: str


class _StubCodexRouter:
    AccountSnapshot = _StubAccountSnapshot

    def __init__(self):
        self._override = None

    def get_accounts_root(self, explicit=None):
        return Path(explicit or os.environ["CODEX_ACCOUNTS_ROOT"])

    def get_state_dir(self, root: Path):
        return root / "_router_state"

    def discover_accounts(self, root: Path):
        return sorted(
            (p.name, p)
            for p in root.iterdir()
            if p.is_dir() and not p.name.startswith("_")
        )

    def _decode_auth_email(self, auth_path: Path):
        try:
            doc = json.loads(auth_path.read_text(encoding="utf-8"))
            tok = doc["tokens"]["id_token"].split(".")[1]
            tok += "=" * (-len(tok) % 4)
            payload = json.loads(base64.urlsafe_b64decode(tok).decode("utf-8"))
            return payload.get("email"), None
        except Exception:
            return None, None

    def _available_vouchers(self, snap: _StubAccountSnapshot, now: float):
        out = []
        for item in snap.reset_credits or []:
            if item.get("status") == "available" and float(item.get("expires_at") or 0) > now:
                out.append(_StubVoucher(expires_at=float(item["expires_at"])))
        return sorted(out, key=lambda v: v.expires_at)

    def score_accounts(self, snaps, *, now: float, job_size: str = "medium"):
        # Rank higher-used eligible accounts first to mirror burn-before-reset policy
        ordered = sorted(snaps, key=lambda s: (-(s.primary_used_pct or 0.0), s.alias))
        return [_StubRanked(snapshot=s, tier=1, tier_label="READY") for s in ordered]

    def get_manual_override(self, root: Path, *, now: float):
        return self._override

    def set_manual_override(self, alias: str, *, accounts_root: Path, mode: str, transition: str, note: str):
        self._override = {
            "alias": alias,
            "email": f"{alias}@example.com",
            "mode": mode,
            "transition": transition,
            "note": note,
        }
        return dict(self._override)

    def clear_manual_override(self, root: Path):
        self._override = None
        return {"cleared": True}


def _make_pool(tmp_path: Path) -> Path:
    pool = tmp_path / "codex_accounts"
    state_dir = pool / "_router_state"
    state_dir.mkdir(parents=True)
    now = time.time()
    entries = {}
    for alias, email, used in [
        ("acct-alpha", "alpha@example.com", 2.0),
        ("acct-beta", "beta@example.com", 55.0),
        ("acct-gamma", "gamma@example.com", 34.0),
    ]:
        acct_dir = pool / alias
        acct_dir.mkdir(parents=True)
        hdr = base64.urlsafe_b64encode(b'{"alg":"none"}').decode().rstrip("=")
        pay = base64.urlsafe_b64encode(json.dumps({"email": email}).encode()).decode().rstrip("=")
        (acct_dir / "auth.json").write_text(
            json.dumps({"auth_mode": "chatgpt", "tokens": {"id_token": f"{hdr}.{pay}.sig"}}),
            encoding="utf-8",
        )
        entries[alias] = {
            "alias": alias,
            "codex_home": str(acct_dir),
            "email": email,
            "ordinary_usage_allowed": True,
            "primary_used_pct": used,
            "primary_window_mins": 10080,
            "primary_resets_at": int(now + 120 * 3600),
            "credits_has": True,
            "credits_balance": 20000.0,
            "reset_credits": [
                {"id": f"v_{alias}_1", "status": "available", "expires_at": int(now + 18 * 3600)},
                {"id": f"v_{alias}_2", "status": "available", "expires_at": int(now + 240 * 3600)},
            ],
            "fetched_at": now,
            "error": None,
        }
    (state_dir / "quota_cache.json").write_text(
        json.dumps({"generations": {}, "entries": entries}), encoding="utf-8"
    )
    # 2 live reservations on acct-alpha (current PID), 1 dead PID on acct-beta (must be ignored)
    (state_dir / "reservations.json").write_text(
        json.dumps({
            "r1": {"alias": "acct-alpha", "pid": os.getpid(), "cost": 0.02, "created_at": now},
            "r2": {"alias": "acct-alpha", "pid": os.getpid(), "cost": 0.02, "created_at": now},
            "r_dead": {"alias": "acct-beta", "pid": 9999999, "cost": 0.02, "created_at": now},
        }),
        encoding="utf-8",
    )
    return pool


def test_selection_uses_cli_root_and_wsl_returns_only_display_fields(tmp_path, monkeypatch):
    pool = _make_pool(tmp_path)
    stub = _StubCodexRouter()
    stub.resolve_effective_accounts_root = lambda root: (pool, True)
    monkeypatch.setattr(cpanel, "load_codex_router", lambda *_: stub)
    monkeypatch.setattr(cpanel, "_wsl_router", lambda _: None)
    (pool / "_router_state" / "reservations.json").write_text(json.dumps({
        "cli": dict(pid=os.getpid(), alias="acct-alpha", kind="cli"),
        "turn": dict(pid=os.getpid(), alias="acct-beta", kind="desktop_turn"),
    }))
    result = cpanel._wsl_request("select", "/router.py", "/subset", {
        "alias": "acct-beta", "mode": "priority", "transition": "next-gap",
    })
    snap = result["snapshot"]
    assert snap["manual_alias"] == "acct-beta" and snap["accounts"][0]["running_by_kind"]["cli"] == 1
    assert "CLI1" in tui.SchedulerTUI._codex_running_summary(snap)
    assert "email" not in json.dumps(snap) and "accounts_root" not in snap
    assert "note" not in snap["manual_override"]
    assert cpanel._wsl_request("select", "/router.py", "/subset", {"alias": None})["mode"] == "auto"


def test_wsl_panel_protocol_does_not_need_a_second_install(tmp_path, monkeypatch):
    calls = []
    run = subprocess.run
    def simulate_wsl(cmd, **kwargs):
        calls.append(cmd)
        return run([sys.executable, *cmd[cmd.index("python3") + 1:]], cwd=tmp_path, **kwargs)

    monkeypatch.setenv("SCHEDULEURM_CODEX_WSL_DISTRO", "Test Distro")
    monkeypatch.setattr(cpanel.subprocess, "run", simulate_wsl)
    missing = "/missing path/router.py"
    result = cpanel._call_wsl("snapshot", missing, tmp_path)
    assert not result["available"]
    assert calls[0][1:4] == ["--distribution", "Test Distro", "--exec"]
    assert json.loads(calls[0][-1])[1] == missing


def test_fast_clicks_are_serialized_and_last_choice_wins(monkeypatch):
    start, release = threading.Event(), threading.Event()
    calls = []
    def snapshot(alias):
        return dict(available=True, manual_alias=alias, mode="manual" if alias else "auto",
                    accounts=[dict(alias=a) for a in ("A", "B", "C")])
    def select(alias, **kwargs):
        calls.append(alias)
        start.set()
        assert release.wait(3)
        return {"ok": True, "snapshot": snapshot(alias)}

    monkeypatch.setattr(tui.codex_panel, "apply_codex_gear_selection", select)
    monkeypatch.setattr(tui.SchedulerTUI, "on_mount", lambda app: None)
    async def run():
        app = tui.SchedulerTUI()
        async with app.run_test(size=(133, 37)) as pilot:
            app._snap["codex"] = snapshot(None)
            app.action_cycle_codex_gear()
            assert await asyncio.to_thread(start.wait, 2)
            app.action_cycle_codex_gear()
            app.action_cycle_codex_gear()
            assert calls == ["A"] and app._codex_target == "C"
            release.set()
            await app.workers.wait_for_complete()
            assert calls == ["A", "C"]
            assert app._snap["codex"]["manual_alias"] == "C"
            assert not app._codex_switching
    asyncio.run(run())


def test_codex_panel_reads_live_running_counts_and_switches_gears(tmp_path: Path, monkeypatch):
    pool = _make_pool(tmp_path)
    stub_router = _StubCodexRouter()
    monkeypatch.setenv("CODEX_ACCOUNTS_ROOT", str(pool))
    monkeypatch.setattr(cpanel, "load_codex_router", lambda *_a, **_k: stub_router)
    if getattr(tui, "codex_panel", None) is not None:
        monkeypatch.setattr(tui.codex_panel, "load_codex_router", lambda *_a, **_k: stub_router)

    # 1. Pure snapshot check (AUTO mode initially, acct-beta recommended #1, acct-alpha has 2 running tasks)
    snap0 = cpanel.read_codex_panel_snapshot(accounts_root=pool, scan_proc=False)
    assert snap0["available"] is True
    assert snap0["mode"] == "auto"
    assert snap0["auto_alias"] == "acct-beta"
    assert snap0["total_running"] == 2
    by_alias = {a["alias"]: a for a in snap0["accounts"]}
    assert by_alias["acct-alpha"]["running"] == 2
    assert by_alias["acct-alpha"]["remaining_pct"] == 98.0
    assert by_alias["acct-beta"]["running"] == 0
    assert by_alias["acct-beta"]["remaining_pct"] == 45.0
    assert by_alias["acct-gamma"]["running"] == 0
    assert by_alias["acct-gamma"]["remaining_pct"] == 66.0
    assert snap0["needs_refresh"] is False

    # If EVEN ONE account's cached quota is older than 120s (even when another is fresh), needs_refresh must be True
    qc_path = pool / "_router_state" / "quota_cache.json"
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    qc["entries"]["acct-gamma"]["fetched_at"] = time.time() - 180.0
    qc_path.write_text(json.dumps(qc), encoding="utf-8")
    snap_stale = cpanel.read_codex_panel_snapshot(accounts_root=pool, scan_proc=False)
    assert snap_stale["needs_refresh"] is True
    # Restore fresh timestamp before interactive TUI test
    qc["entries"]["acct-gamma"]["fetched_at"] = time.time()
    qc_path.write_text(json.dumps(qc), encoding="utf-8")

    # 2. Interactive TUI test: click account row, click AUTO, press 'g' / 'G'
    monkeypatch.setattr(tui.SchedulerTUI, "on_mount", lambda self: self._apply_table_columns(
        self.query_one(DataTable)))
    monkeypatch.setattr(tui, "_watcher_status_line", lambda: "")
    monkeypatch.setattr(tui, "_safe_codex_snapshot", lambda: cpanel.read_codex_panel_snapshot(accounts_root=pool, scan_proc=False))

    async def run():
        app = tui.SchedulerTUI()
        async with app.run_test(size=(180, 32)) as pilot:
            app._snap = {
                "state": {"tasks": []},
                "hist": {},
                "nodes": [{"name": "local", "alive": True, "free_cpu": 8, "total_cpu": 16}],
                "ts": time.time(),
                "codex": cpanel.read_codex_panel_snapshot(accounts_root=pool, scan_proc=False),
            }
            app._render_from_cache()
            await pilot.pause()

            panel = app.query_one("#codex_panel")
            assert not panel.has_class("hidden")
            assert panel.region.x > 100
            assert app._codex_row_widgets[None].has_class("selected")
            alpha_txt = str(app._codex_row_widgets["acct-alpha"].render())
            assert "run:2" in alpha_txt and "余 98%" in alpha_txt
            summary = "对话 0  子代理 0  其他 2  合计 2"
            footer = app.query_one("#codex_footer")
            assert footer.region.height == 2
            assert summary in str(footer.render())
            assert summary in str(app._codex_row_widgets["acct-alpha"].tooltip)

            # Click `acct-alpha` -> switches to smooth manual mode
            await pilot.click(app._codex_row_widgets["acct-alpha"])
            await pilot.pause()
            assert app._snap["codex"]["mode"] == "manual"
            assert app._snap["codex"]["manual_alias"] == "acct-alpha"
            assert app._snap["codex"]["manual_override"]["transition"] == "next-gap"
            assert app._codex_row_widgets["acct-alpha"].has_class("selected")
            assert not app._codex_row_widgets[None].has_class("selected")

            for fast in (False, True):
                app._finish_snapshot(dict(app._snap, codex=snap0), 0, fast=fast)
                assert app._snap["codex"]["manual_alias"] == "acct-alpha"
            app._finish_codex_quota_refresh(snap0, True, 0)
            assert app._snap["codex"]["manual_alias"] == "acct-alpha"

            # Press 'g' -> cycles cleanly to next account (`acct-beta`)
            await pilot.press("g")
            await pilot.pause()
            assert app._snap["codex"]["manual_alias"] == "acct-beta"
            assert app._codex_row_widgets["acct-beta"].has_class("selected")

            # Click AUTO -> restores pure AUTO mode
            await pilot.click(app._codex_row_widgets[None])
            await pilot.pause()
            assert app._snap["codex"]["mode"] == "auto"
            assert app._codex_row_widgets[None].has_class("selected")

            # Press 'g' then 'G' -> manual acct-alpha then straight back to AUTO
            await pilot.press("g")
            await pilot.pause()
            assert app._snap["codex"]["manual_alias"] == "acct-alpha"
            await pilot.press("G")
            await pilot.pause()
            assert app._snap["codex"]["mode"] == "auto"

    asyncio.run(run())

"""Codex multi-account status reader & smooth gear-shift switcher for `tui-top`.

Designed to run completely non-blocking inside Textual's refresh loop:
  - Normal ticks read cached JSON and check live PIDs in the router's OS.
    Windows can explicitly delegate to a Linux router via wsl.exe.
  - Switching gear (`AUTO` or pinning an account) delegates directly to
    `codex_account_router.set_manual_override` / `clear_manual_override` with
    smooth `mode="priority", transition="next-gap"` (never kills running tasks
    or breaks active `resume` threads).
  - Live quota re-probing (`refresh_codex_quotas`) is triggered only on demand
    (or when cache is missing/stale) inside a background worker thread.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_ROUTER_PATH: Optional[Path] = (
    Path(os.environ["SCHEDULEURM_CODEX_ROUTER_PY"])
    if os.environ.get("SCHEDULEURM_CODEX_ROUTER_PY")
    else None
)

_ROUTER_MOD: Any = None
_ROUTER_LOADED_PATH: Optional[Path] = None


def load_codex_router(router_path: Optional[Path] = None) -> Any:
    """Dynamically load an optional Codex account router (configured via SCHEDULEURM_CODEX_ROUTER_PY)."""
    global _ROUTER_MOD, _ROUTER_LOADED_PATH
    raw = router_path if router_path is not None else (os.environ.get("SCHEDULEURM_CODEX_ROUTER_PY") or DEFAULT_ROUTER_PATH)
    if not raw:
        if os.name == "nt":
            from scheduler_windows import codex_router
            return codex_router
        return None
    target = Path(raw)
    if _ROUTER_MOD is not None and _ROUTER_LOADED_PATH == target:
        return _ROUTER_MOD
    if not target.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_scheduleurm_codex_account_router", str(target))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules before exec_module so @dataclass / typing resolution works cleanly.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _ROUTER_MOD = mod
    _ROUTER_LOADED_PATH = target
    return mod


def _effective_root(router: Any, accounts_root: Optional[Path]) -> Path:
    requested = router.get_accounts_root(str(accounts_root) if accounts_root is not None else None)
    resolve = getattr(router, "resolve_effective_accounts_root", None)
    return resolve(requested)[0] if resolve else requested


def _wsl_router(router_path: Optional[Path]) -> Optional[str]:
    # Native paths keep the local plugin API. A Linux path explicitly opts
    # Windows into the same filesystem locks and PID namespace as the CLI.
    path = str(router_path or os.environ.get("SCHEDULEURM_CODEX_ROUTER_PY", ""))
    return path if os.name == "nt" and path.startswith("/") and not path.startswith("//") else None


def _call_wsl(operation: str, router: str, root: Optional[Path], **options) -> dict:
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wsl.exe"
    cmd = [str(exe)]
    distro = os.environ.get("SCHEDULEURM_CODEX_WSL_DISTRO")
    if distro:
        cmd.extend(["--distribution", distro])
    pool = str(root or os.environ.get("SCHEDULEURM_CODEX_WSL_ACCOUNTS_ROOT", ""))
    # Send the installed panel over stdin. No second Scheduleurm install,
    # shared mount or shell expansion of paths and aliases is required.
    request = json.dumps([operation, router, pool, options], ensure_ascii=True)
    cmd.extend(["--exec", "python3", "-I", "-B", "-", request])
    result = subprocess.run(
        cmd, input=Path(__file__).read_bytes(), capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=90 if operation == "refresh" else 15,
    )
    if result.returncode:
        raise RuntimeError("WSL Codex router unavailable. Check distro, Python and router path.")
    return json.loads(result.stdout)


def _read_json_quiet(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _pid_is_live(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            from scheduler_state.processes import pid_alive
            return pid_alive(pid)
        except Exception:
            return False
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        text = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    rparen = text.rfind(")")
    if rparen < 0:
        return True
    rest = text[rparen + 1 :].lstrip()
    if not rest:
        return True
    return rest[0] not in ("Z", "X", "x")


def _pid_ppid(pid: int) -> Optional[int]:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = text.rfind(")")
    if rparen < 0:
        return None
    parts = text[rparen + 1 :].split()
    if len(parts) >= 2:
        try:
            return int(parts[1])
        except ValueError:
            return None
    return None


def _has_ancestor_in(pid: int, target_pids: Set[int], max_hops: int = 8) -> bool:
    cur = pid
    for _ in range(max_hops):
        if cur in target_pids:
            return True
        ppid = _pid_ppid(cur)
        if not ppid or ppid <= 1 or ppid == cur:
            return False
        cur = ppid
    return False


_RUNNING_KINDS = ("desktop_turn", "desktop_child", "cli", "standalone", "other")


def _count_running_tasks_by_alias(
    accounts_root: Path,
    discovered: Sequence[Tuple[str, Path]],
    *,
    router: Any,
    scan_proc: bool = True,
) -> Dict[str, Dict[str, int]]:
    """Keep each live reservation, even when many turns share one Desktop PID."""
    counts = {alias: dict.fromkeys(_RUNNING_KINDS, 0) for alias, _ in discovered}
    counted_pids: Set[int] = set()

    # 1. Authoritative source: live PID-tracked reservations from codex_routed_bin / router.
    res_path = router.get_state_dir(accounts_root) / "reservations.json"
    raw_res = _read_json_quiet(res_path, {})
    if isinstance(raw_res, dict):
        for rec in raw_res.values():
            if not isinstance(rec, dict):
                continue
            alias = str(rec.get("alias") or "").strip()
            try:
                pid = int(rec.get("pid") or 0)
                if getattr(router, "NATIVE_WINDOWS", False) and rec.get("child_pid") and not _pid_is_live(pid):
                    pid = int(rec["child_pid"])
            except (TypeError, ValueError):
                pid = 0
            if pid > 0 and _pid_is_live(pid):
                counted_pids.add(pid)
                if alias in counts:
                    kind = rec.get("kind")
                    # Older routers have no reliable thread role.
                    counts[alias][kind if kind in _RUNNING_KINDS else "other"] += 1

    if not scan_proc or os.name == "nt" or getattr(router, "NATIVE_WINDOWS", False) or not hasattr(os, "getuid"):
        return counts

    # 2. Supplementary scan: detect any unrouted `codex exec` subprocess whose lineage
    #    is NOT already tracked in reservations.json.
    home_to_alias: Dict[str, str] = {}
    email_to_alias: Dict[str, str] = {}
    for alias, home in discovered:
        home_to_alias[os.path.realpath(str(home))] = alias
        email, _ = router._decode_auth_email(home / "auth.json")
        if email:
            email_to_alias[email.lower()] = alias

    default_codex_alias: Optional[str] = None
    default_auth = Path.home() / ".codex" / "auth.json"
    if default_auth.is_file():
        def_email, _ = router._decode_auth_email(default_auth)
        if def_email:
            default_codex_alias = email_to_alias.get(def_email.lower())

    my_uid = os.getuid()
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return counts

    for entry in entries:
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in counted_pids:
            continue
        try:
            if entry.stat().st_uid != my_uid:
                continue
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
            if "codex" not in comm:
                continue
            raw_cmd = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw_cmd:
            continue
        argv = [part.decode("utf-8", errors="replace") for part in raw_cmd.split(b"\0") if part]
        if not argv:
            continue
        # Only count real `codex exec` tasks — never idle `app-server` or helper daemons.
        if "exec" not in argv or "app-server" in argv or "codex-code-mode-host" in argv[0]:
            continue
        if any("codex_routed_bin" in tok or "codex_account_router" in tok for tok in argv[:2]):
            continue
        if not _pid_is_live(pid):
            continue

        # A batch pool starts separate CLI jobs, even if launched from a
        # reserved Desktop turn. Those jobs do not follow global pin changes.
        codex_home = ""
        standalone = False
        try:
            env_bytes = (entry / "environ").read_bytes()
            for kv in env_bytes.split(b"\0"):
                if kv.startswith(b"CODEX_HOME="):
                    codex_home = kv[11:].decode("utf-8", errors="replace").strip()
                elif kv.startswith(b"CODEX_ROUTER_DISABLED="):
                    standalone = kv.partition(b"=")[2].strip().lower() in (b"1", b"true", b"yes")
        except OSError:
            pass
        if not standalone and _has_ancestor_in(pid, counted_pids):
            continue
        alias = home_to_alias.get(os.path.realpath(codex_home)) if codex_home else default_codex_alias
        if alias in counts:
            counted_pids.add(pid)
            counts[alias]["standalone" if standalone else "other"] += 1

    return counts


def _fmt_short_date(ts: Optional[float]) -> str:
    if not ts:
        return "-"
    try:
        return dt.datetime.fromtimestamp(float(ts)).strftime("%m-%d")
    except Exception:
        return "-"


def read_codex_panel_snapshot(
    *,
    accounts_root: Optional[Path] = None,
    router_path: Optional[Path] = None,
    now: Optional[float] = None,
    scan_proc: bool = True,
) -> Dict[str, Any]:
    """Read a display snapshot without live quota probes."""
    if wsl := _wsl_router(router_path):
        return _call_wsl("snapshot", wsl, accounts_root, now=now, scan_proc=scan_proc)
    t_now = time.time() if now is None else float(now)
    router = load_codex_router(router_path)
    if router is None:
        return {"available": False, "reason": "codex_account_router.py not found", "accounts": []}

    root = _effective_root(router, accounts_root)
    discovered = router.discover_accounts(root)
    if not discovered:
        return {"available": False, "reason": f"no accounts in {root}", "accounts": []}

    state_dir = router.get_state_dir(root)
    cache_doc = _read_json_quiet(state_dir / "quota_cache.json", {})
    cache_entries = cache_doc.get("entries") if isinstance(cache_doc, dict) else {}
    if not isinstance(cache_entries, dict):
        cache_entries = {}

    override = router.get_manual_override(root, now=t_now)
    active_rec = _read_json_quiet(state_dir / "active_account.json", {})
    active_alias = str(active_rec.get("alias") or "").strip() if isinstance(active_rec, dict) else ""

    running_counts = _count_running_tasks_by_alias(root, discovered, router=router, scan_proc=scan_proc)

    # Reconstruct AccountSnapshot objects from cache for AUTO ranking preview (no RPC!).
    snaps = []
    oldest_fetch: Optional[float] = None
    newest_fetch: Optional[float] = None
    row_by_alias: Dict[str, Dict[str, Any]] = {}

    for alias, home in discovered:
        cached = cache_entries.get(alias)
        snap = None
        if isinstance(cached, dict):
            try:
                snap = router.AccountSnapshot.from_dict(cached)
            except Exception:
                snap = None
        # The Windows launcher uses aliases only. It never reads auth tokens.
        email, _ = router._decode_auth_email(home / "auth.json") if hasattr(router, "_decode_auth_email") else (None, None)
        if snap is None:
            snap = router.AccountSnapshot(
                alias=alias,
                codex_home=str(home),
                email=email,
                error="no cached quota",
            )
        snaps.append(snap)

        fetched_at = float(snap.fetched_at or 0.0)
        if fetched_at > 0.0:
            oldest_fetch = fetched_at if oldest_fetch is None else min(oldest_fetch, fetched_at)
            newest_fetch = fetched_at if newest_fetch is None else max(newest_fetch, fetched_at)

        avail_v = router._available_vouchers(snap, t_now)
        next_v_exp = avail_v[0].expires_at if avail_v else None
        rem_pct: Optional[float] = None
        if snap.primary_used_pct is not None:
            rem_pct = max(0.0, min(100.0, 100.0 - float(snap.primary_used_pct)))
            if snap.secondary_used_pct is not None:
                rem_pct = min(rem_pct, max(0.0, min(100.0, 100.0 - float(snap.secondary_used_pct))))
        row_by_alias[alias] = {
            "alias": alias,
            "email": snap.email or email or "",
            "used_pct": snap.primary_used_pct,
            "remaining_pct": rem_pct,
            "vouchers": len(avail_v),
            "next_voucher_exp": next_v_exp,
            "next_voucher_str": _fmt_short_date(next_v_exp),
            "credits_balance": snap.credits_balance,
            "running": sum(running_counts[alias].values()),
            "running_by_kind": running_counts[alias],
            "error": snap.error,
        }

    # Compute pure AUTO recommendation (for display arrow `→` when in AUTO mode)
    auto_alias: Optional[str] = None
    tier_by_alias: Dict[str, Tuple[int, str]] = {}
    try:
        ranked = router.score_accounts(snaps, now=t_now, job_size="medium")
        for r in ranked:
            tier_by_alias[r.snapshot.alias] = (r.tier, r.tier_label)
        if ranked and ranked[0].tier < 4:
            auto_alias = ranked[0].snapshot.alias
    except Exception:
        pass

    # Stable alphabetical order so clickable rows never jump under the user's cursor!
    accounts: List[Dict[str, Any]] = []
    manual_alias = str(override.get("alias") or "").strip() if override else None
    for alias, _ in discovered:
        row = row_by_alias[alias]
        tier, tier_label = tier_by_alias.get(alias, (4, "UNKNOWN"))
        row["tier"] = tier
        row["tier_label"] = tier_label
        row["is_manual_selected"] = bool(manual_alias and alias == manual_alias)
        row["is_auto_recommended"] = bool(auto_alias and alias == auto_alias)
        accounts.append(row)

    cache_age_s = max(0.0, t_now - oldest_fetch) if oldest_fetch else None
    missing_any = any(r["used_pct"] is None for r in accounts)
    needs_refresh = bool(missing_any or cache_age_s is None or cache_age_s > 120.0)
    return {
        "available": True,
        "native_windows": getattr(router, "NATIVE_WINDOWS", False),
        "accounts_root": str(root),
        "mode": "manual" if override else "auto",
        "manual_override": override,
        "manual_alias": manual_alias,
        "auto_alias": auto_alias,
        "active_alias": active_alias,
        "total_running": sum(r["running"] for r in accounts),
        "running_by_kind": {
            kind: sum(r["running_by_kind"][kind] for r in accounts)
            for kind in _RUNNING_KINDS
        },
        "cache_age_s": cache_age_s,
        "needs_refresh": needs_refresh,
        "accounts": accounts,
    }


def apply_codex_gear_selection(
    alias: Optional[str],
    *,
    accounts_root: Optional[Path] = None,
    router_path: Optional[Path] = None,
    mode: str = "priority",
    transition: str = "next-gap",
) -> Dict[str, Any]:
    """Switch Codex routing cleanly without killing any running task.

    - `alias is None` -> AUTO mode (`clear_manual_override`).
    - `alias` set -> Manual gear (`set_manual_override(..., mode=mode, transition=transition)`).
    """
    if wsl := _wsl_router(router_path):
        return _call_wsl("select", wsl, accounts_root, alias=alias, mode=mode, transition=transition)
    router = load_codex_router(router_path)
    if router is None:
        return {"ok": False, "error": "codex_account_router.py not found"}
    root = _effective_root(router, accounts_root)
    if not alias:
        res = router.clear_manual_override(root)
        return {"ok": True, "mode": "auto", "alias": None, "result": res}
    rec = router.set_manual_override(
        alias,
        accounts_root=root,
        mode=mode,
        transition=transition,
        note="Switched smoothly from tui-top",
    )
    return {
        "ok": True,
        "mode": "manual",
        "alias": rec["alias"],
        "email": rec.get("email"),
        "transition": rec.get("transition", transition),
        "result": rec,
    }


def refresh_codex_quotas(
    *,
    accounts_root: Optional[Path] = None,
    router_path: Optional[Path] = None,
) -> bool:
    """Force a live quota refresh into quota_cache.json (call strictly from a background thread!)."""
    if wsl := _wsl_router(router_path):
        return _call_wsl("refresh", wsl, accounts_root)["ok"]
    router = load_codex_router(router_path)
    if router is None:
        return False
    root = _effective_root(router, accounts_root)
    snaps = router.probe_all_accounts(root, use_cache=False)
    return bool(snaps)


def _wsl_request(operation: str, router: str, pool: str, options: dict) -> dict:
    """Run on Linux. Return display fields only, never raw router records."""
    kwargs = dict(router_path=Path(router), accounts_root=Path(pool) if pool else None)
    if operation == "refresh":
        return {"ok": refresh_codex_quotas(**kwargs)}
    if operation == "select":
        result = apply_codex_gear_selection(**kwargs, **options)
        if not result.get("ok"):
            return {"ok": False, "error": "WSL router unavailable"}
    elif operation != "snapshot":
        raise ValueError("Unknown panel operation")
    snap = read_codex_panel_snapshot(**kwargs, **(options if operation == "snapshot" else {}))
    if not snap.get("available"):
        return {"available": False, "accounts": [], "ok": False, "error": "WSL router unavailable"}
    snap.pop("accounts_root", None)
    override = snap.get("manual_override")
    if override:
        snap["manual_override"] = {k: override.get(k) for k in ("alias", "mode", "transition", "until_redeem")}
    for row in snap["accounts"]:
        row.pop("email", None)
        row.pop("error", None)
    if operation == "select":
        return {"ok": True, "mode": snap["mode"], "alias": snap["manual_alias"], "snapshot": snap}
    return snap


if __name__ == "__main__":
    print(json.dumps(_wsl_request(*json.loads(sys.argv[1])), ensure_ascii=True))

"""Local account state shared by the Windows CLI launcher and tui-top.

Only the official CLI handles credentials. Scheduling decisions and live slot
reservations share one short lock. Network probes have a separate lock.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, fields
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace
import uuid

from scheduler_file_lock import LOCK_EX, LOCK_UN, flock
from scheduler_state.processes import pid_alive
from .codex_binary import find_cli
from .codex_quota import probe_account

NATIVE_WINDOWS = True
PER_ACCOUNT = 8
BATCH_ACCOUNTS = 3
CACHE_SECONDS = 120


def get_accounts_root(explicit=None):
    path = explicit or os.environ.get("SCHEDULEURM_CODEX_ACCOUNTS_ROOT")
    state = Path(os.environ.get("SCHEDULEURM_STATE_DIR") or Path.home() / ".scheduleurm")
    root = Path(path or state / "codex-accounts").expanduser()
    if not root.is_absolute():
        raise ValueError("SCHEDULEURM_CODEX_ACCOUNTS_ROOT must be an absolute path.")
    return root.resolve()


def get_state_dir(root):
    return root / "_router_state"


def account_home(root, alias):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,13}", alias) or re.fullmatch(
        r"(?i:con|prn|aux|nul|com[0-9]|lpt[0-9])", alias
    ):
        raise ValueError("Use 1-14 letters, digits, '-' or '_' for an alias, starting with a letter or digit.")
    home = root / alias
    if home.resolve().parent != root.resolve() or home.is_symlink():
        raise ValueError("An account must be a local subdirectory of the Windows pool.")
    return home


def discover_accounts(root):
    if not root.is_dir():
        return []
    result = []
    for home in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        try:
            account_home(root, home.name)
        except ValueError:
            continue
        if (home / "auth.json").is_file() or (home / ".logged-in").is_file():
            result.append((home.name, home))
    return result


@contextmanager
def _locked(root, name="pool"):
    state = get_state_dir(root)
    state.mkdir(parents=True, exist_ok=True)
    with (state / (name + ".lock")).open("a+b") as stream:
        flock(stream, LOCK_EX)
        try:
            yield state
        finally:
            flock(stream, LOCK_UN)


def _read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid router state in {path.name}")
    return data


def _write(path, data):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        # An independent Windows reader can briefly hold the destination open.
        for attempt in range(20):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.01)
    finally:
        tmp.unlink(missing_ok=True)


def get_manual_override(root, *, now=None):
    rec = _read(get_state_dir(root) / "manual_override.json")
    return rec if rec.get("alias") else None


def set_manual_override(alias, *, accounts_root, mode="priority", transition="next-gap", note=""):
    if (mode, transition) != ("priority", "next-gap"):
        raise ValueError("Windows routing supports priority with next-gap")
    with _locked(accounts_root) as state:
        if alias not in dict(discover_accounts(accounts_root)):
            raise ValueError("Unknown Windows account")
        rec = dict(alias=alias, mode=mode, transition=transition, set_at=time.time())
        _write(state / "manual_override.json", rec)
        return rec


def clear_manual_override(root):
    with _locked(root) as state:
        _write(state / "manual_override.json", {})
    return {"ok": True}


@dataclass
class AccountSnapshot:
    alias: str
    codex_home: str
    email: str | None = None
    primary_used_pct: float | None = None
    secondary_used_pct: float | None = None
    ordinary_usage_allowed: bool | None = None
    credits_balance: float | None = None
    fetched_at: float = 0
    reset_credits: list | None = None
    error: str | None = None

    @classmethod
    def from_dict(cls, row):
        return cls(**{f.name: row[f.name] for f in fields(cls) if f.name in row})


def _available_vouchers(snap, now):
    return sorted(
        (SimpleNamespace(expires_at=item["expires_at"]) for item in snap.reset_credits or []
         if item.get("status") == "available" and (item.get("expires_at") or 0) > now),
        key=lambda item: item.expires_at,
    )


def score_accounts(snaps, *, now, job_size="medium"):
    """AUTO uses the larger remaining allowance across eligible accounts."""
    ranked = []
    for snap in snaps:
        used = max(snap.primary_used_pct or 0, snap.secondary_used_pct or 0)
        ready = (not snap.error and snap.ordinary_usage_allowed is not False
                 and snap.primary_used_pct is not None and 0 <= used < 100
                 and now - snap.fetched_at <= CACHE_SECONDS)
        ranked.append(SimpleNamespace(snapshot=snap, tier=1 if ready else 4,
                                      tier_label="READY" if ready else "UNAVAILABLE", used=used))
    return sorted(ranked, key=lambda r: (r.tier, r.used, r.snapshot.alias.lower()))


def probe_all_accounts(root, *, use_cache=True):
    """Coalesce simultaneous cold starts without blocking pin changes."""
    def needs_probe(alias, home):
        prev = entries.get(alias) or {}
        ttl = 10 if prev.get("error") else CACHE_SECONDS
        return (not use_cache or prev.get("codex_home") != str(home)
                or time.time() - prev.get("fetched_at", 0) >= ttl)

    if use_cache:
        entries = _read(get_state_dir(root) / "quota_cache.json").get("entries", {})
        accounts = discover_accounts(root)
        if not any(needs_probe(*pair) for pair in accounts):
            return [AccountSnapshot.from_dict(entries[a]) for a, _ in accounts]
    with _locked(root, "probe") as state:
        entries = _read(state / "quota_cache.json").get("entries", {})
        accounts = discover_accounts(root)
        pending = [pair for pair in accounts if needs_probe(*pair)]
        if pending:
            command = find_cli()
            if not command:
                raise RuntimeError("Run codex-route.cmd login NAME to set up the Windows CLI.")
            with ThreadPoolExecutor(max_workers=3) as executor:
                jobs = {a: executor.submit(probe_account, a, h, command) for a, h in pending}
                for alias, job in jobs.items():
                    entries[alias] = job.result()
            _write(state / "quota_cache.json", {"entries": entries})
        return [AccountSnapshot.from_dict(entries[a]) for a, _ in accounts]


def _live(state):
    return {key: item for key, item in _read(state / "reservations.json").items()
            if pid_alive(item.get("pid")) or pid_alive(item.get("child_pid"))}


def track_child(root, rid, pid):
    with _locked(root) as state:
        live = _live(state)
        live[rid]["child_pid"] = pid
        _write(state / "reservations.json", live)


def _reserve(state, live, alias, kind):
    rid = uuid.uuid4().hex
    live[rid] = dict(alias=alias, pid=os.getpid(), kind=kind, created_at=time.time())
    _write(state / "reservations.json", live)
    return rid


def _select(root, live, accounts, *, batch, owner):
    active = Counter(item["alias"] for item in live.values())
    signing_in = {item["alias"] for item in live.values() if item["kind"] == "login"}
    if not batch and sum(item["kind"] == "cli" for item in live.values()) >= PER_ACCOUNT:
        return None
    if owner:
        if owner not in accounts:
            raise ValueError("The original session account is no longer available.")
        return owner if owner not in signing_in and active[owner] < PER_ACCOUNT else None
    entries = _read(get_state_dir(root) / "quota_cache.json").get("entries", {})
    aliases = list(accounts)[:BATCH_ACCOUNTS] if batch else list(accounts)
    snaps = [AccountSnapshot.from_dict(entries[a]) for a in aliases if a in entries]
    ready = [r.snapshot.alias for r in score_accounts(snaps, now=time.time())
             if r.tier == 1 and r.snapshot.alias in aliases and r.snapshot.alias not in signing_in]
    if not ready:
        raise RuntimeError("No Windows account with verified quota. Check login and refresh the panel.")
    if not batch:
        manual = (get_manual_override(root) or {}).get("alias")
        if manual in ready:
            return manual if active[manual] < PER_ACCOUNT else None
    available = [a for a in ready if active[a] < PER_ACCOUNT]
    if batch:
        return min(available, key=active.__getitem__, default=None)
    return next(iter(available), None)


@contextmanager
def slot(root, *, batch=False, owner=None, login=None):
    """Wait for a free slot. Every admission re-reads the selection under lock."""
    if login:
        home = account_home(root, login)
        with _locked(root) as state:
            live = _live(state)
            if any(r["alias"].lower() == login.lower() for r in live.values()):
                raise ValueError("Account in use. Wait for running calls before logging in or out.")
            rid = _reserve(state, live, login, "login")
    else:
        while True:
            if not owner:
                probe_all_accounts(root)
            with _locked(root) as state:
                accounts = dict(discover_accounts(root))
                live = _live(state)
                alias = _select(root, live, accounts, batch=batch, owner=owner)
                if alias:
                    home = accounts[alias]
                    rid = _reserve(state, live, alias, "standalone" if batch else "cli")
                    break
            time.sleep(0.2)
    try:
        yield home, rid
    finally:
        with _locked(root) as state:
            live = _live(state)
            if not pid_alive(live.get(rid, {}).get("child_pid")):
                live.pop(rid, None)
            _write(state / "reservations.json", live)


def invalidate_login(root, alias, *, logout=False):
    if logout:
        with _locked(root) as state:
            if (get_manual_override(root) or {}).get("alias") == alias:
                _write(state / "manual_override.json", {})
    with _locked(root, "probe") as state:
        cache = _read(state / "quota_cache.json")
        if alias in cache.get("entries", {}):
            del cache["entries"][alias]
            _write(state / "quota_cache.json", cache)

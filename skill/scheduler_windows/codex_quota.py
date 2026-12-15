"""Read Codex rate limits over a short-lived, private stdio session."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import threading
import time

from .codex_binary import profile_env


def _number(value):
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(number := float(value)):
        raise ValueError
    return number


def _limits(result: dict) -> dict:
    # Allowlist display fields. Never cache raw responses, credit IDs or emails.
    limits = result["rateLimits"]
    allowed = result.get("ordinaryUsageAllowed")
    if allowed is not None and not isinstance(allowed, bool):
        raise ValueError
    data = {
        "ordinary_usage_allowed": allowed,
        "credits_balance": _number((limits.get("credits") or {}).get("balance")),
        "reset_credits": [],
    }
    for key in ("primary", "secondary"):
        window = limits.get(key) or {}
        pct = _number(window.get("usedPercent"))
        if pct is None and (key == "primary" or window):
            raise ValueError
        if pct is not None and not 0 <= pct <= 100:
            raise ValueError
        data[key + "_used_pct"] = pct
        data[key + "_resets_at"] = _number(window.get("resetsAt"))
    for row in (result.get("rateLimitResetCredits") or {}).get("credits") or []:
        status = row.get("status")
        data["reset_credits"].append({
            "status": status if status in ("available", "redeemed", "expired", "used") else "unknown",
            "expires_at": _number(row.get("expiresAt")),
        })
    return data


def _read_limits(proc: subprocess.Popen) -> dict:
    def send(method, params, request_id=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            msg["id"] = request_id
        proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        proc.stdin.flush()

    def response(request_id):
        while True:
            line = proc.stdout.readline(1024 * 1024)
            if not line.endswith(b"\n"):
                raise ValueError
            msg = json.loads(line)
            if msg.get("id") != request_id or "method" in msg:
                continue  # Unrelated app-server notification
            if "error" in msg or not isinstance(msg.get("result"), dict):
                raise ValueError
            return msg["result"]

    send("initialize", {
        "clientInfo": {"name": "scheduleurm", "version": "1.0"},
        "capabilities": {"experimentalApi": True},
    }, 1)
    response(1)
    send("initialized", {})
    send("account/rateLimits/read", {"excludeResetCreditDetails": False}, 2)
    return _limits(response(2))


def probe_account(alias: str, home: Path, command: list[str], timeout: float = 15.0) -> dict:
    """Probe one isolated home. Failures expose no child output or credentials."""
    snapshot = dict(
        alias=alias, codex_home=str(home), fetched_at=time.time(),
        primary_used_pct=None, secondary_used_pct=None, ordinary_usage_allowed=None,
        primary_resets_at=None, secondary_resets_at=None, credits_balance=None,
        reset_credits=[], error="Quota probe unavailable",
    )
    if not command or not math.isfinite(timeout) or timeout <= 0:
        return snapshot
    try:
        proc = subprocess.Popen(
            [*command, "app-server", "--stdio", "-c", "mcp_servers={}",
             "-c", "features.memories=false", "-c", "features.plugins=false",
             "-c", "features.remote_plugin=false"],
            env=profile_env(home),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, ValueError):
        return snapshot

    # Windows select() does not support pipes. Keep all buffered I/O (including
    # close) on the worker so a blocked pipe cannot stall timeout handling.
    result = {}

    def exchange():
        try:
            with proc.stdin, proc.stdout:
                result.update(_read_limits(proc))
        except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError):
            pass

    worker = threading.Thread(target=exchange, daemon=True)
    try:
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            snapshot["error"] = "Quota probe timed out"
        elif result:
            snapshot.update(result, error=None)
    finally:
        # Only reap this probe, never an existing CLI, worker or process group.
        try:
            # Once stdin is closed the server can normally exit on its own.
            if not worker.is_alive() and proc.poll() is None:
                try:
                    proc.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)
            if worker.is_alive():
                worker.join(timeout=0.2)
        except (OSError, subprocess.TimeoutExpired):
            snapshot["error"] = "Quota probe cleanup failed"
    return snapshot

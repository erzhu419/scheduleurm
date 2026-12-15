"""Windows CLI front end. Each invocation keeps one CODEX_HOME until exit."""
from __future__ import annotations

import os
import re
import subprocess
import sys

from . import codex_router as router
from .codex_binary import ensure_cli, find_cli, profile_env


HELP = """Scheduleurm native Windows Codex CLI
  codex-route.cmd login NAME          Log in to an isolated profile
  codex-route.cmd logout NAME         Sign out an idle profile
  codex-route.cmd list                Show profiles and current selection
  codex-route.cmd                     Start an interactive session
  codex-route.cmd exec [ARGS]         Run one CLI task (8 concurrent slots)
  codex-route.cmd --batch exec [ARGS] Use the first 3 profiles, 8 slots each
  codex-route.cmd resume SESSION_ID   Continue on the owning profile
  codex-route.cmd fork SESSION_ID     Fork on the owning profile
Open open-tui.cmd and press g to select a profile, G for AUTO.
First login downloads the verified native Windows CLI if it is missing."""


def _skip_options(args):
    values = {"-c", "--config", "-m", "--model", "-p", "--profile", "-s", "--sandbox",
              "-C", "--cd", "-o", "--output-last-message", "-i", "--image", "--color",
              "--add-dir", "--enable", "--disable", "--output-schema", "--local-provider"}
    while args and args[0].startswith("-") and args[0] not in ("-", "--", "--last"):
        args = args[2:] if args[0] in values else args[1:]
    return args


def _thread_owner(root, args):
    """Use only rollout filenames. A missing or ambiguous owner is unsafe."""
    parts = _skip_options(args[1:]) if args[:1] in (["exec"], ["e"]) else args
    if not parts or parts[0] not in ("resume", "fork"):
        return None
    tail = _skip_options(parts[1:])
    if not tail:
        raise ValueError("Specify a session UUID or --last.")
    tid = tail[0]
    if tid != "--last" and not re.fullmatch(
        r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", tid
    ):
        raise ValueError("Pass a session UUID after resume or fork.")
    pattern = "rollout-*.jsonl" if tid == "--last" else f"rollout-*-{tid.lower()}.jsonl"
    owners = [alias for alias, home in router.discover_accounts(root)
              if any((home / "sessions").rglob(pattern))]
    if len(owners) != 1:
        raise ValueError("No unique session owner. Specify a session UUID from this Windows pool.")
    return owners[0]


def _run(root, reservation, argv):
    home, rid = reservation
    # Never change the launcher's own home or replace credentials in place.
    with subprocess.Popen(argv, env=profile_env(home)) as proc:
        router.track_child(root, rid, proc.pid)
        return proc.wait()


def _account(root, args):
    if args == ["login"] and sys.stdin.isatty():
        args = ["login", input("Local account name (for example work): ").strip()]
    if len(args) != 2:
        raise ValueError(f"Usage: codex-route.cmd {args[0]} NAME")
    operation, alias = args
    router.account_home(root, alias)
    aliases = {a.lower(): a for a, _ in router.discover_accounts(root)}
    alias = aliases.get(alias.lower(), alias)
    if operation == "logout" and alias.lower() not in aliases:
        raise ValueError("Unknown Windows account")
    command = find_cli()
    if not command:
        if operation != "login":
            raise ValueError("Windows Codex CLI not found.")
        print("Downloading and verifying the official Windows x64 Codex CLI...", file=sys.stderr, flush=True)
        command = ensure_cli()
    with router.slot(root, login=alias) as reservation:
        home, _ = reservation
        home.mkdir(exist_ok=True)
        rc = _run(root, reservation, [*command, operation])
        if rc == 0:
            marker = home / ".logged-in"
            if operation == "login":
                marker.touch()
            else:
                marker.unlink(missing_ok=True)
            router.invalidate_login(root, alias, logout=operation == "logout")
        return rc


def main(args):
    try:
        if args[:1] in (["--help"], ["-h"], ["help"]):
            print(HELP)
            return 0
        root = router.get_accounts_root()
        if os.environ.get("SCHEDULEURM_CODEX_ROUTER_PY"):
            raise ValueError("This launcher needs the native panel. Unset SCHEDULEURM_CODEX_ROUTER_PY first.")
        if args[:1] in (["login"], ["logout"]):
            return _account(root, args)
        accounts = router.discover_accounts(root)
        if args == ["list"]:
            selected = (router.get_manual_override(root) or {}).get("alias")
            print("Selected:", selected or "AUTO")
            for alias, _ in accounts:
                print(alias)
            return 0
        batch = args[:1] == ["--batch"]
        if batch:
            args = args[1:]
            if not args or args[0] not in ("exec", "e"):
                raise ValueError("Use --batch exec with a new task.")
        if args and args[0] not in ("exec", "e", "review", "resume", "fork"):
            raise ValueError(HELP)
        if not accounts:
            raise ValueError("Run codex-route.cmd login NAME before starting a task.")
        command = find_cli()
        if not command:
            raise ValueError("No Windows Codex CLI found. Run codex-route.cmd login NAME.")
        owner = _thread_owner(root, args)
        if batch and owner:
            raise ValueError("Use resume or fork outside the batch pool.")
        with router.slot(root, batch=batch, owner=owner) as reservation:
            # Preserve stdin, stdout, stderr, cwd and the CLI's exit status.
            return _run(root, reservation, [*command, *args])
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"codex-route: {exc}", file=sys.stderr)
        return 2

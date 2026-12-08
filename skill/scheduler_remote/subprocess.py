from __future__ import annotations

import getpass
import inspect
import os
import shlex
import signal
import subprocess
import time
from typing import Any, Optional

try:
    from scheduler_transport.budget import TransportBusy, transport_child_env, transport_routes
except ModuleNotFoundError:
    from ..scheduler_transport.budget import TransportBusy, transport_child_env, transport_routes


_KILL_DRAIN_TIMEOUT_S = 2.0
_MUX_CHECK_TIMEOUT_S = 2.0


def _drain_killed_process(proc: Any) -> tuple[Any, Any]:
    """Reap a killed transport without allowing pipe cleanup to block forever."""
    try:
        return proc.communicate(timeout=_KILL_DRAIN_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        for name in ("stdin", "stdout", "stderr"):
            stream = getattr(proc, name, None)
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=_KILL_DRAIN_TIMEOUT_S)
        except Exception:
            pass
        return exc.output, exc.stderr
    except Exception:
        return None, None


def ssh_arg_value(args: list, opt: str) -> Optional[str]:
    for idx, arg in enumerate(args):
        if arg == opt and idx + 1 < len(args):
            return str(args[idx + 1])
    return None


def ssh_target_from_args(args: list) -> tuple[str, str]:
    port = ssh_arg_value(args, "-p") or "22"
    opts_with_values = {
        "-b", "-c", "-D", "-E", "-e", "-F", "-I", "-i", "-J", "-L",
        "-l", "-m", "-O", "-o", "-p", "-Q", "-R", "-S", "-W", "-w",
    }
    skip = False
    for arg in list(args)[1:]:
        text = str(arg)
        if skip:
            skip = False
            continue
        if text in opts_with_values:
            skip = True
            continue
        if text.startswith("-"):
            continue
        host = text.rsplit("@", 1)[-1].strip("[]")
        return host, str(port)
    return "", str(port)


def ssh_control_socket_paths(
    args: list,
    *,
    expanduser=os.path.expanduser,
) -> list[str]:
    """Resolve scheduleurm-owned SSH ControlPath socket paths referenced by args."""
    if not args or os.path.basename(str(args[0])) != "ssh":
        return []
    opts_with_values = {
        "-b", "-c", "-D", "-E", "-e", "-F", "-I", "-i", "-J", "-L",
        "-l", "-m", "-O", "-o", "-p", "-Q", "-R", "-S", "-W", "-w",
    }
    control_path = None
    hostname_opt = None
    port_opt = None
    user_opt = None
    proxy_cmd = None
    target = ""

    idx = 1
    while idx < len(args):
        token = str(args[idx])
        if token == "--":
            if idx + 1 < len(args):
                target = str(args[idx + 1])
            break
        if token == "-o" and idx + 1 < len(args):
            opt_val = str(args[idx + 1]).strip()
            idx += 2
        elif token.startswith("-o") and len(token) > 2:
            opt_val = token[2:].strip()
            idx += 1
        elif token == "-p" and idx + 1 < len(args):
            port_opt = str(args[idx + 1]).strip()
            idx += 2
            continue
        elif token == "-l" and idx + 1 < len(args):
            user_opt = str(args[idx + 1]).strip()
            idx += 2
            continue
        elif token == "-S" and idx + 1 < len(args):
            control_path = str(args[idx + 1]).strip()
            idx += 2
            continue
        elif token in opts_with_values:
            idx += 2
            continue
        elif token.startswith("-"):
            idx += 1
            continue
        else:
            target = token
            break

        if "=" in opt_val:
            key, val = opt_val.split("=", 1)
        else:
            parts = opt_val.split(None, 1)
            key, val = (parts[0], parts[1]) if len(parts) == 2 else (opt_val, "")
        key_low = key.strip().lower()
        val = val.strip()
        if key_low == "controlpath":
            control_path = val
        elif key_low == "hostname":
            hostname_opt = val
        elif key_low == "port" and not port_opt:
            port_opt = val
        elif key_low == "user" and not user_opt:
            user_opt = val
        elif key_low == "proxycommand":
            proxy_cmd = val

    resolved_paths: list[str] = []
    if control_path and control_path.lower() != "none":
        if "@" in target:
            target_user, target_host = target.rsplit("@", 1)
        else:
            target_user, target_host = "", target
        user = user_opt or target_user or os.environ.get("USER") or getpass.getuser()
        host = (hostname_opt or target_host).strip("[]")
        port = port_opt or "22"
        expanded = expanduser(control_path)
        expanded = expanded.replace("%r", user).replace("%h", host).replace("%p", port)
        if "%" not in expanded and os.path.basename(expanded).startswith("scheduleurm-"):
            resolved_paths.append(expanded)

    if proxy_cmd:
        try:
            proxy_args = shlex.split(proxy_cmd)
        except ValueError:
            proxy_args = []
        for nested in ssh_control_socket_paths(proxy_args, expanduser=expanduser):
            if nested not in resolved_paths:
                resolved_paths.append(nested)

    return resolved_paths


def evict_hung_control_sockets(
    args: list,
    *,
    deps: Any,
    check_timeout_s: float = _MUX_CHECK_TIMEOUT_S,
) -> list[str]:
    """Probe scheduleurm SSH ControlPath sockets after a timeout and evict hung/dead masters."""
    if os.name == "nt":
        return []
    expanduser = getattr(deps, "expanduser", os.path.expanduser)
    sock_paths = ssh_control_socket_paths(args, expanduser=expanduser)
    if not sock_paths:
        return []
    subprocess_run = getattr(deps, "subprocess_run", subprocess.run)
    sigkill = getattr(deps, "sigkill", getattr(signal, "SIGKILL", signal.SIGTERM))
    evicted: list[str] = []
    ps_out: Optional[str] = None
    for sock_path in sock_paths:
        if not os.path.lexists(sock_path):
            continue
        try:
            probe = subprocess_run(
                ["ssh", "-S", sock_path, "-O", "check", "dummy"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=check_timeout_s,
            )
            healthy = getattr(probe, "returncode", 1) == 0
        except subprocess.TimeoutExpired:
            healthy = False
        except Exception:
            continue
        if healthy:
            continue
        if ps_out is None:
            try:
                ps_out = deps.subprocess_check_output(["ps", "-eo", "pid=,args="], text=True)
            except Exception:
                ps_out = ""
        prefix = f"ssh: {sock_path}"
        for line in ps_out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            pid_s, cmdline = parts
            if cmdline.startswith(prefix) and "[mux]" in cmdline:
                try:
                    deps.kill(int(pid_s), sigkill)
                except Exception:
                    pass
        try:
            os.unlink(sock_path)
        except OSError:
            pass
        evicted.append(sock_path)
    return evicted


def cleanup_proxy_jump_children(args: list, *, deps: Any) -> None:
    jump = ssh_arg_value(args, "-J")
    if not jump:
        return
    host, port = ssh_target_from_args(args)
    if not host:
        return
    jumps = [j.strip() for j in str(jump).split(",") if j.strip()]
    prefixes = tuple(f"ssh -W [{host}]:{port} {j}" for j in jumps) + tuple(
        f"ssh -W {host}:{port} {j}" for j in jumps
    )
    try:
        out = deps.subprocess_check_output(["ps", "-eo", "pid=,args="], text=True)
    except Exception:
        return
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, cmdline = parts
        if not cmdline.startswith(prefixes):
            continue
        try:
            deps.kill(int(pid_s), deps.sigterm)
        except Exception:
            pass


def _run_admitted_subprocess(
    args: list,
    *,
    timeout,
    deps: Any,
    input=None,
    capture_output=False,
    stdout=None,
    stderr=None,
    text=None,
    **popen_kwargs,
):
    deps.raise_if_watcher_shutdown()
    if capture_output:
        stdout = deps.pipe
        stderr = deps.pipe
    stdin = popen_kwargs.pop("stdin", deps.pipe if input is not None else None)
    child_env = transport_child_env(popen_kwargs.get("env"))
    if child_env is not None:
        popen_kwargs["env"] = child_env
    if text:
        popen_kwargs.setdefault("encoding", "utf-8")
        popen_kwargs.setdefault("errors", "replace")
    if os.name == "nt":
        popen_kwargs["creationflags"] = popen_kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
    proc = deps.subprocess_popen(
        args,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        text=text,
        start_new_session=True,
        **popen_kwargs,
    )
    pgid = deps.register_control_subprocess(proc)
    try:
        try:
            out, err = proc.communicate(input=input, timeout=timeout)
        except subprocess.TimeoutExpired:
            deps.terminate_control_process_group(pgid, sig=deps.sigkill)
            try:
                proc.kill()
            except Exception:
                pass
            out, err = _drain_killed_process(proc)
            cleanup_proxy_jump_children(args, deps=deps)
            evict_hung_control_sockets(args, deps=deps)
            raise subprocess.TimeoutExpired(args, timeout, output=out, stderr=err)
        except BaseException:
            deps.terminate_control_process_group(pgid, sig=deps.sigkill)
            try:
                proc.kill()
            except Exception:
                pass
            _drain_killed_process(proc)
            cleanup_proxy_jump_children(args, deps=deps)
            raise
    finally:
        deps.unregister_control_subprocess(pgid)
    cleanup_proxy_jump_children(args, deps=deps)
    deps.raise_if_watcher_shutdown()
    return subprocess.CompletedProcess(args, proc.returncode, out, err)


def _transport_guard_context(guard, args: list, wait_s: float):
    try:
        params = inspect.signature(guard).parameters
    except (TypeError, ValueError):
        params = {}
    if "wait_s" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return guard(args, wait_s=wait_s)
    return guard(args)


def run_ssh_subprocess(args: list, *, timeout, deps: Any, **kwargs):
    started = time.monotonic()
    wait_s = 60 if timeout is None else min(60, max(0, timeout))
    with _transport_guard_context(deps.transport_guard, args, wait_s):
        if timeout is None:
            remaining = None
        else:
            waited = time.monotonic() - started
            remaining = timeout if waited < 0.05 else timeout - waited
            if remaining <= 0:
                raise TransportBusy(transport_routes(args))
        return _run_admitted_subprocess(args, timeout=remaining, deps=deps, **kwargs)

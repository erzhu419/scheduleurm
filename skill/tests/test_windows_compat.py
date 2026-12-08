"""Cross-platform Windows host & Slurm lease compatibility tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from skill.scheduler_file_lock import LOCK_EX, LOCK_NB, LOCK_UN, flock
from skill.scheduler_remote.exec import RemoteExecDeps, run_on
from skill.scheduler_slurm_lease.backend import (
    _RESOLVED_LEASE_ROOT_CACHE,
    _SHARED_DEPLOY_CACHE,
    _deploy_scripts_command,
    _resolve_remote_lease_root,
    lease_settings_for_node,
)
from skill.scheduler_state.processes import pid_alive
from skill.scheduler_transport.path_mapping import (
    remote_path_for_node,
    rewrite_command_paths_for_node,
)
from skill.scheduler_watch.watcher_state import pid_cmdline_is_watcher


def test_file_lock_acquire_and_release(tmp_path):
    lock_path = tmp_path / "test.lock"
    lock_path.write_text("x", encoding="ascii")
    with open(lock_path, "r+") as fh:
        flock(fh, LOCK_EX | LOCK_NB)
        flock(fh, LOCK_UN)


def test_pid_alive_checks_self_and_invalid():
    assert pid_alive(os.getpid()) is True
    assert pid_alive(0) is False
    assert pid_alive(-1) is False
    assert pid_alive("not-a-pid") is False


def test_windows_path_mapping_and_command_rewriting():
    nodes = {
        "node001": {
            "host": "hpc-login",
            "remote_workspace_root": "/home/researcher/scheduleurm_work",
            "remote_path_prefixes": [r"C:\Users\alice\projects"],
        }
    }
    mapped = remote_path_for_node(
        "node001",
        r"C:\Users\alice\projects\demo\sub",
        node_configs=nodes,
        canonical_node_name=lambda n: n,
        node_is_windows=lambda _n: False,
        windows_path_mapper=lambda _n, p: p,
    )
    assert mapped == "/home/researcher/scheduleurm_work/demo/sub"

    rewritten = rewrite_command_paths_for_node(
        "node001",
        r'python C:\Users\alice\projects\demo\train.py --out "C:\Users\alice\projects\demo\out dir"',
        node_configs=nodes,
        node_is_windows=lambda _n: False,
        remote_path_mapper=lambda n, p: remote_path_for_node(
            n,
            p,
            node_configs=nodes,
            canonical_node_name=lambda x: x,
            node_is_windows=lambda _n: False,
            windows_path_mapper=lambda _n, path: path,
        ),
    )
    assert "/home/researcher/scheduleurm_work/demo/train.py" in rewritten
    assert '"/home/researcher/scheduleurm_work/demo/out dir"' in rewritten


def test_windows_run_on_streams_large_slurm_lease_deploy_via_stdin(monkeypatch):
    deploy_cmd = _deploy_scripts_command("/home/researcher/scheduleurm_work/.slurm_leases")
    assert len(deploy_cmd) > 32767, "deploy script should exercise the >32767 Windows streaming path"

    captured = {}

    def fake_run_ssh(args, *, timeout, deps, **kwargs):
        captured["args"] = list(args)
        captured["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(args, 0, "ok", "")

    import skill.scheduler_remote.exec as remote_exec

    monkeypatch.setattr(remote_exec.os, "name", "nt")
    monkeypatch.setattr(remote_exec, "run_ssh_subprocess", fake_run_ssh)

    deps = RemoteExecDeps(
        node_configs={"node001": {"host": "hpc-login", "slurm_lease": True}},
        canonical_node_name=lambda n: n,
        node_is_windows=lambda _n: False,
        raise_if_watcher_shutdown=lambda: None,
        register_control_subprocess=lambda _p: 1,
        unregister_control_subprocess=lambda _pgid: None,
        terminate_control_process_group=lambda _pgid, sig=None: None,
        ssh_route_cache_ttl_s=60,
        ssh_login_preflight_timeout_s=5,
        ssh_login_failure_cache_ttl_s=60,
        ssh_disable_mux=True,
        ssh_proxy_jump_cache={},
        ssh_route_jump_cache={},
        ssh_outer_route_cache={},
    )
    rc, out, _err = run_on("node001", deploy_cmd, deps=deps, timeout=20, check=False)
    assert rc == 0 and out == "ok"
    assert "-n" not in captured["args"]
    assert "bash -s" in captured["args"][-1]
    assert captured["input"] == deploy_cmd


def test_slurm_lease_root_tilde_resolution_and_caching():
    _RESOLVED_LEASE_ROOT_CACHE.clear()
    _SHARED_DEPLOY_CACHE.clear()
    calls = []

    def fake_run_on(node, cmd, timeout=15, check=False):
        calls.append((node, cmd))
        return 0, "/home/alice\n", ""

    ok1, root1, err1 = _resolve_remote_lease_root(
        "node001", "~/scheduleurm_work/.slurm_leases", run_on=fake_run_on
    )
    ok2, root2, err2 = _resolve_remote_lease_root(
        "node001", "~/scheduleurm_work/.slurm_leases", run_on=fake_run_on
    )
    assert ok1 and ok2 and not err1 and not err2
    assert root1 == "/home/alice/scheduleurm_work/.slurm_leases"
    assert root2 == root1
    assert len(calls) == 1

    cfg = lease_settings_for_node("n1", {"n1": {"slurm_lease": True, "slurm_lease_qos": ""}})
    assert cfg["qos"] == ""
    assert cfg["max_total_cpus"] == 0
    assert cfg["lease_root"] == "~/scheduleurm_work/.slurm_leases"


def test_pid_cmdline_is_watcher_accepts_wheel_and_windows_bundle_entrypoints(tmp_path):
    for pid, argv in (
        (101, [b"/home/u/.venvs/scheduleurm/bin/python", b"/home/u/.venvs/scheduleurm/bin/scheduleurm", b"watch", b"--interval", b"60"]),
        (102, [b"python3", b"-m", b"scheduleurm", b"watch"]),
        (103, [b"python.exe", b"C:\\Users\\u\\AppData\\Local\\Scheduleurm\\run.py", b"watch"]),
        (104, [b"python3", b"scheduler.py", b"watch"]),
    ):
        pdir = tmp_path / str(pid)
        pdir.mkdir()
        (pdir / "cmdline").write_bytes(b"\x00".join(argv) + b"\x00")
        assert pid_cmdline_is_watcher(pid, proc_root=tmp_path) is True

    other = tmp_path / "105"
    other.mkdir()
    (other / "cmdline").write_bytes(b"python3\x00train.py\x00")
    assert pid_cmdline_is_watcher(105, proc_root=tmp_path) is False

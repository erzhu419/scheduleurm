"""End-to-end native Windows x64 verification for the portable Scheduleurm ZIP."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile


def _clean_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "SCHEDULER_PY") and not k.startswith("SCHEDULEURM_")
    }


def _run_install(extract_dir: Path, install_dir: Path) -> subprocess.CompletedProcess:
    cmd = [
        "powershell",
        "-NoLogo",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(extract_dir / "install.ps1"),
        "-InstallDir",
        str(install_dir),
        "-NoShortcut",
    ]
    return subprocess.run(
        cmd,
        cwd=extract_dir,
        env=_clean_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=180,
    )


def _check_embedded_runtime(install_dir: Path, expected_version: str) -> None:
    py = install_dir / "runtime" / "python.exe"
    run_py = install_dir / "run.py"
    cmd_shim = install_dir / "scheduleurm.cmd"
    env = _clean_env()

    # 1. CLI --version, --help, status --readonly with empty nodes.json
    res_ver = subprocess.run([str(cmd_shim), "--version"], cwd=install_dir, env=env,
                             capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
    assert res_ver.stdout.strip() == expected_version, res_ver.stdout

    res_help = subprocess.run([str(cmd_shim), "--help"], cwd=install_dir, env=env,
                              capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
    assert "submit" in res_help.stdout and "watch" in res_help.stdout and "tui-top" in res_help.stdout, res_help.stdout

    res_status = subprocess.run([str(cmd_shim), "status", "--readonly"], cwd=install_dir, env=env,
                                capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
    assert "=== nodes ===" in res_status.stdout, res_status.stdout

    # 2. Internal runtime, policies, caches, file locks, pid_alive, Slurm lease Windows >32KB deploy check,
    #    Textual TUI headless mount, and 12-tool MCP stdio client test — ALL executed inside the bundled Python!
    verify_script = r"""
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

install_dir = Path(sys.argv[1]).resolve()
expected_version = sys.argv[2]

import scheduleurm
pkg = Path(scheduleurm.__file__).resolve().parent
assert pkg.is_relative_to((install_dir / "runtime").resolve()), (pkg, install_dir)
sys.path.insert(0, str(pkg / "skill"))

# Set isolated env pointing to install_dir/state just like run.py
os.environ["SCHEDULEURM_STATE_DIR"] = str(install_dir / "state")
os.environ["SCHEDULEURM_NODES_FILE"] = str(install_dir / "state" / "nodes.json")

import scheduler
assert scheduler.NODES == {}, scheduler.NODES

# Verify file lock & Windows pid_alive
from scheduler_file_lock import LOCK_EX, LOCK_NB, LOCK_UN, flock
from scheduler_state.processes import pid_alive
assert pid_alive(os.getpid()) is True
assert pid_alive(0) is False
lp = install_dir / "state" / ".smoke.lock"
lp.write_text("x", encoding="ascii")
with open(lp, "r+") as fh:
    flock(fh, LOCK_EX | LOCK_NB)
    flock(fh, LOCK_UN)
lp.unlink(missing_ok=True)

# Verify placement policies & caches
from algorithm import available_policies, load_placement_policy
for name in available_policies():
    assert load_placement_policy(name) is not None, name
from simulation.defaults import build_default_cache
assert build_default_cache().snapshot()["records"]

# Verify SlurmLeaseBackend + Windows >32767-char stdin streaming for script deploy
from scheduler_slurm_lease.backend import (
    SlurmLeaseBackend,
    SlurmLeaseBackendDeps,
    SlurmLeaseProbeDeps,
    _deploy_scripts_command,
    probe_slurm_lease_nodes_batch,
)
from scheduler_remote.exec import RemoteExecDeps, run_on
import scheduler_remote.exec as remote_exec

deploy_cmd = _deploy_scripts_command("/home/researcher/scheduleurm_work/.slurm_leases")
assert len(deploy_cmd) > 32767
captured = {}
orig_run_ssh = remote_exec.run_ssh_subprocess
try:
    def fake_run_ssh(args, *, timeout, deps, **kwargs):
        captured["args"] = list(args)
        captured["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(args, 0, "ok", "")
    remote_exec.run_ssh_subprocess = fake_run_ssh
    rdeps = RemoteExecDeps(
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
    rc, out, _err = run_on("node001", deploy_cmd, deps=rdeps, timeout=20, check=False)
    assert rc == 0 and out == "ok"
    assert "-n" not in captured["args"]
    assert "bash -s" in captured["args"][-1]
    assert captured["input"] == deploy_cmd
finally:
    remote_exec.run_ssh_subprocess = orig_run_ssh

# Verify Textual TUI headless mount with empty nodes.json
import tui
async def check_tui():
    app = tui.SchedulerTUI()
    async with app.run_test(size=(120, 35)) as pilot:
        await pilot.pause(0.3)
        summary = str(app.query_one("#node_summary").render())
        assert "no nodes configured" in summary or "loading" in summary or "probe" in summary, summary
asyncio.run(check_tui())

# Drive the installed UI and panel against a local fixture, without WSL or a live account.
from types import SimpleNamespace
from textual.widgets import DataTable, TextArea
import time

async def check_panel():
    pool = install_dir / "smoke-pool"
    pool.mkdir()
    reservation = pool / "reservations.json"
    reservation.write_text(json.dumps({"job": dict(alias="alpha", pid=os.getpid(), kind="cli")}))
    original = reservation.read_bytes()
    pin = {}

    def select(alias, *, mode, transition, **kwargs):
        pin.update(alias=alias, mode=mode, transition=transition)
        return pin.copy()

    router = SimpleNamespace(
        get_accounts_root=lambda _: pool, resolve_effective_accounts_root=lambda root: (root, False),
        get_state_dir=lambda root: root, discover_accounts=lambda root: [(a, root / a) for a in ("alpha", "beta")],
        get_manual_override=lambda root, now: pin.copy() or None,
        set_manual_override=select, clear_manual_override=lambda root: pin.clear(),
        _decode_auth_email=lambda path: (None, None), _available_vouchers=lambda snap, now: [],
        score_accounts=lambda *args, **kwargs: [],
        AccountSnapshot=lambda **kw: SimpleNamespace(**kw, primary_used_pct=1, secondary_used_pct=None,
                                                   credits_balance=None, fetched_at=time.time()),
    )
    tui.codex_panel.load_codex_router = lambda *args, **kwargs: router
    tui._watcher_status_line = lambda: ""
    nodes = [dict(name=f"cpu{i}", alive=True, free_cpu=4, total_cpu=8) for i in range(12)]
    nodes.append(dict(name="node007", alive=True, free_cpu=32, total_cpu=32, slurm_lease_active=True,
                      slurm_idle_cpus=64, slurm_total_cpus=64, slurm_idle_gpus=4, slurm_total_gpus=4,
                      monitor_gpus=[dict(idx=i, free_mb=11264, total_mb=11264) for i in range(4)]))
    tui._fast_snapshot = tui._probe_snapshot = lambda: dict(
        nodes=nodes, state={"tasks": []}, codex=tui._safe_codex_snapshot(), ts=time.time())
    app = tui.SchedulerTUI()
    async with app.run_test(size=(133, 37)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.query_one("#codex_panel").region.width == 44
        assert app.query_one(DataTable).region.height == 20
        lines = app.query_one("#node_summary").content.plain.splitlines()
        assert "node007" in lines[1] and "0*" in lines[1] and "1*" in lines[1]
        assert "└─ GPU 2, 3" in lines[2] and "3*" in lines[2] and "Slurm" not in lines[2]
        await pilot.press("n")
        assert "Slurm idle=64/64 logical CPUs  gpu=4/4" in app.screen.query_one(TextArea).text
        await pilot.press("escape", "g", "g")
        await app.workers.wait_for_complete()
        assert pin == dict(alias="beta", mode="priority", transition="next-gap")
        assert app._codex_row_widgets["beta"].has_class("selected")
        assert app._snap["codex"]["accounts"][0]["running_by_kind"]["cli"] == 1
        await pilot.press("G")
        await app.workers.wait_for_complete()
        assert not pin and app._codex_row_widgets[None].has_class("selected")
        assert reservation.read_bytes() == original
asyncio.run(check_panel())

# Verify 12-tool MCP stdio client via run.py --mcp
async def check_mcp():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    def payload(result):
        assert not result.isError, result
        return json.loads(next(item.text for item in result.content if item.type == "text"))

    params = StdioServerParameters(
        command=sys.executable,
        args=["-X", "utf8", "-B", str(install_dir / "run.py"), "--mcp"],
        cwd=str(install_dir),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            names = {tool.name for tool in (await client.list_tools()).tools}
            assert len(names) == 12, names
            res = payload(await client.call_tool("submit_task", {
                "description": "Windows bundle smoke",
                "cmd": "python -c \"print('win-smoke')\"",
                "cwd": str(install_dir),
                "signature": "windows/smoke",
                "vram_mb": 0,
                "ram_mb": 128,
                "cpu_cores": 1,
                "wait_for_files": [str(install_dir / "state" / "not-ready")],
            }))
            assert res["ok"], res
            tid = re.search(r"\bt\d+\b", res["stdout"]).group(0)
            q = payload(await client.call_tool("queue_dump"))
            assert q["ok"] and q["count"] == 1, q
            shown = payload(await client.call_tool("show_task", {"task_id": tid}))
            assert shown["ok"], shown
            cancelled = payload(await client.call_tool("cancel_task", {"task_id": tid}))
            assert cancelled["ok"], cancelled
            q2 = payload(await client.call_tool("queue_dump", {"filter_status": "cancelled"}))
            assert q2["count"] == 1, q2
asyncio.run(check_mcp())

print("EMBEDDED_RUNTIME_VERIFY_OK")
"""
    res = subprocess.run(
        [str(py), "-X", "utf8", "-B", "-c", verify_script, str(install_dir), expected_version],
        cwd=install_dir,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if res.returncode != 0 or "EMBEDDED_RUNTIME_VERIFY_OK" not in res.stdout:
        raise AssertionError(
            f"Embedded runtime verification failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def _check_native_local_windows_launch(install_dir: Path) -> None:
    """Configure a local Windows node in a fresh state copy and launch a real task."""
    py = install_dir / "runtime" / "python.exe"
    with tempfile.TemporaryDirectory(prefix="scheduleurm-win-local-") as td:
        work = (Path(td) / "work").resolve()
        work.mkdir()
        marker = work / "done.txt"
        (work / "hello.py").write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('LOCAL_WIN_OK', encoding='utf-8')\n"
            "print('LOCAL_WIN_OK')\n",
            encoding="utf-8",
        )
        nodes_cfg = {
            "local": {
                "host": None,
                "os": "windows",
                "cpu_cores": 2,
                "reserved_cpu_cores": 0,
                "windows_skip_ht_pair": False,
                "windows_cpu_load_source": "queue",
                "ram_mb": 4096,
                "ram_headroom_mb": 256,
                "windows_python": str(py),
                "capabilities": ["cpu"],
                "disable_auto_adopt": True,
            }
        }
        # Temporarily write nodes.json in install_dir/state (isolated temp install)
        (install_dir / "state" / "nodes.json").write_text(json.dumps(nodes_cfg), encoding="utf-8")
        (install_dir / "state" / "queue.json").write_text('{"tasks":[],"next_id":1}', encoding="utf-8")

        env = _clean_env()
        cmd_shim = install_dir / "scheduleurm.cmd"
        sub = subprocess.run(
            [
                str(cmd_shim), "submit",
                "--description", "Native Windows local execution smoke",
                "--cmd", "python hello.py",
                "--cwd", str(work),
                "--signature", "windows/local-smoke",
                "--vram", "0",
                "--ram-mb", "128",
                "--cpu", "1",
                "--require-node", "local",
            ],
            cwd=install_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert sub.returncode == 0 and re.search(r"\bt\d+\b", sub.stdout), (
            f"submit failed rc={sub.returncode}:\nSTDOUT:\n{sub.stdout}\nSTDERR:\n{sub.stderr}"
        )

        disp = subprocess.run(
            [str(cmd_shim), "dispatch"],
            cwd=install_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert disp.returncode == 0, (
            f"dispatch failed rc={disp.returncode}:\nSTDOUT:\n{disp.stdout}\nSTDERR:\n{disp.stderr}"
        )
        # hello.py writes its marker before it exits. Windows keeps the
        # working directory locked until the child (including cmd.exe) exits.
        # The launcher writes this record only after proc.wait().
        queue = json.loads((install_dir / "state" / "queue.json").read_text(encoding="utf-8"))
        log = Path(queue["tasks"][0]["log_path"])
        deadline = time.monotonic() + 20.0
        while True:
            output = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
            exit_record = re.search(r"scheduleurm child exit rc=(-?\d+) ", output)
            if exit_record:
                assert int(exit_record[1]) == 0, output[-1000:]
                break
            if time.monotonic() >= deadline:
                raise AssertionError(f"Missing Windows child exit record in {log}: {output[-1000:]}")
            time.sleep(0.1)
        assert marker.is_file() and marker.read_text(encoding="utf-8") == "LOCAL_WIN_OK", (
            f"Local Windows task did not write marker; dispatch stdout={disp.stdout!r} stderr={disp.stderr!r}"
        )


def _check_inplace_upgrade(extract_dir: Path, expected_version: str) -> None:
    """Verify upgrading an existing Scheduleurm installation preserves state/ and warns about sudo_ssh_host."""
    with tempfile.TemporaryDirectory(prefix="scheduleurm-win-upgrade-") as td:
        old_dir = (Path(td) / "Scheduleurm").resolve()
        (old_dir / "state").mkdir(parents=True)
        (old_dir / "runtime").mkdir(parents=True)
        (old_dir / "run.py").write_text("# old 0.1.0+win.4 stub\n", encoding="utf-8")
        (old_dir / "runtime" / "old_marker.txt").write_text("stale", encoding="utf-8")
        old_nodes = json.dumps({
            "node001": {"host": "hpc-login", "sudo_ssh_host": "node001", "cpu_cores": 96}
        }, indent=2)
        old_queue = json.dumps({"tasks": [{"id": "t9", "status": "done"}], "next_id": 10})
        (old_dir / "state" / "nodes.json").write_text(old_nodes, encoding="utf-8")
        (old_dir / "state" / "queue.json").write_text(old_queue, encoding="utf-8")

        res = _run_install(extract_dir, old_dir)
        assert res.returncode == 0, f"Upgrade failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert (old_dir / "state" / "nodes.json").read_text(encoding="utf-8") == old_nodes
        assert (old_dir / "state" / "queue.json").read_text(encoding="utf-8") == old_queue
        assert not (old_dir / "runtime" / "old_marker.txt").exists()
        assert "sudo_ssh_host" in (res.stdout + res.stderr)

        ver = subprocess.run(
            [str(old_dir / "scheduleurm.cmd"), "--version"],
            cwd=old_dir,
            env=_clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=60,
        )
        assert ver.stdout.strip() == expected_version, ver.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", dest="zip_path", type=Path, required=True, help="Path to Scheduleurm-*-Windows-x64.zip")
    parser.add_argument("--expected-version", required=True, help="Expected version string, e.g. 0.2.0")
    args = parser.parse_args()

    if os.name != "nt":
        raise SystemExit("windows_bundle_smoke.py must run on Windows")

    zip_path = args.zip_path.resolve()
    assert zip_path.is_file(), f"Missing ZIP: {zip_path}"

    with tempfile.TemporaryDirectory(prefix="scheduleurm-win-smoke-") as tmp:
        tmp_path = Path(tmp).resolve()
        extract_dir = tmp_path / "extracted"
        install_dir = tmp_path / "installed"
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

        print("[1/4] Testing fresh install...", flush=True)
        res = _run_install(extract_dir, install_dir)
        assert res.returncode == 0, f"Fresh install failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        print("[2/4] Testing embedded runtime, CLI, TUI, MCP, and Slurm lease >32KB streaming...", flush=True)
        _check_embedded_runtime(install_dir, args.expected_version)

        print("[3/4] Testing native local Windows task launch...", flush=True)
        _check_native_local_windows_launch(install_dir)

        print("[4/4] Testing in-place upgrade preserving state/...", flush=True)
        _check_inplace_upgrade(extract_dir, args.expected_version)

    print(
        f"Windows x64 bundle smoke ({zip_path.name}): fresh install, CLI, TUI headless, "
        "12-tool MCP, Slurm lease >32KB stdin streaming, native local launch, and in-place upgrade PASSED"
    )


if __name__ == "__main__":
    main()

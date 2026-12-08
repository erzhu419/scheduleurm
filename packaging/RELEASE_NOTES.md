# Scheduleurm 0.2.0

Cross-platform release for **Linux / WSL** (wheel + sdist, Python 3.10+) and
**Windows 10/11 x64** (self-contained portable ZIP bundle).

## Highlights

- **Zero-sudo Slurm Lease backend (no shadow tasks)**: Dispatch compute-node jobs
  through normal-user Slurm lease allocations (`sbatch`) coordinated over a shared
  NFS directory (`slurm_lease_root`). All scheduled processes run inside Slurm
  job cgroups/cpusets so they are fully visible in `squeue` / Slurm accounting,
  multiple clients sharing an account reuse active leases cleanly, and idle leases
  exit automatically.
- **Official Windows x64 support & portable bundle**:
  - Native Windows file locking (`msvcrt`), read-only Win32 process liveness checks,
    non-multiplexed Windows OpenSSH support, `CREATE_NO_WINDOW` / UTF-8 subprocess
    handling, automatic stdin streaming (`bash -s`) for >32KB commands such as
    Slurm lease script deployment, Windows-to-Linux path mapping & `tar` staging,
    and native local Windows node execution.
  - Self-contained `Scheduleurm-0.2.0-Windows-x64.zip` with bundled Python, TUI,
    and MCP dependencies, plus safe **in-place upgrade** in `install.cmd` /
    `install.ps1` that preserves `state\` (`nodes.json`, `queue.json`, logs, and
    history).
- **Non-blocking async watcher & TUI improvements**:
  - Asynchronous per-node capacity, running-task, auto-adopt, and artifact probes
    keep watcher cycles responsive when individual SSH routes are slow.
  - Automatic hung SSH ControlMaster socket eviction on POSIX, safer watcher PID
    cmdline verification (supporting `scheduler.py`, `scheduleurm`, and `run.py`),
    and live `lease=...` summaries in `tui-top`.

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.2.0/scheduleurm-0.2.0-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.2.0-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle (e.g. `0.1.0-win.4`), stop any
   running `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files are preserved).

## Migrating HPC Nodes to Slurm Lease

Update your `nodes.json` for Slurm-managed CPU nodes: remove `sudo_ssh_host` /
`sudo_ssh_run_as`, set `"host"` to your login node SSH alias, and set
`"slurm_lease": true` with `"slurm_lease_node"`, `"slurm_lease_partition"`,
`"slurm_lease_qos"`, `"slurm_lease_max_total_cpus"`, and `"slurm_lease_root"`
(see `docs/CONFIGURATION.md` and `docs/nodes.example.json`). Restart the watcher
after updating `nodes.json`.

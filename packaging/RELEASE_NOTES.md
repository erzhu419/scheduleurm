# Scheduleurm 0.2.1

Cross-platform release for **Linux / WSL** (wheel + sdist, Python 3.10+) and
**Windows 10/11 x64** (self-contained portable ZIP bundle).

## Highlights

- **Full GPU + CPU Zero-Sudo Slurm Lease Backend (no shadow tasks)**:
  - Extends `SlurmLeaseBackend` from CPU compute nodes to **GPU compute nodes**
    (`--partition=gpu --gres=gpu:1`), so both CPU and GPU workloads run inside
    normal-user Slurm lease allocations visible in `squeue` / Slurm cgroups.
  - Maps Slurm `SLURM_JOB_GPUS` physical indices to logical `CUDA_VISIBLE_DEVICES`,
    packs multiple GPU tasks per leased GPU, isolates CPU-only tasks into separate
    zero-GPU leases (`CUDA_VISIBLE_DEVICES=""`), and supports
    `slurm_lease_gpu_monitor_only: true` when a node's CUDA userspace library is
    unavailable (keeping CPU leases and GPU monitoring active without dispatching
    broken GPU jobs).
  - Defaults `slurm_lease_qos` to `normal` (overridable per-node or via
    `SCHEDULEURM_SLURM_LEASE_QOS`), adds per-job lease capacity fitting,
    reliable exit-status sentinel decoding, and non-blocking capacity-wait handling
    that never burns launch retries.
- **Large-Queue, Result-Sync & Telemetry Hardening**:
  - Faster large-queue JSON I/O, bounded result-sync backlog scheduling,
    shared-broker batch running-task probes, and richer `tui-top` display for
    Slurm idle vs. lease slots, monitor-only GPUs, and GPU probe errors.
  - Lightweight native Windows host CPU/GPU monitor (`scheduler_windows/monitor.py`)
    without slow WMI/CIM stalls, plus external Windows process group CPU display.
- **Official Windows x64 Portable Bundle (In-Place Upgrade)**:
  - Self-contained `Scheduleurm-0.2.1-Windows-x64.zip` with bundled Python, TUI,
    and MCP dependencies, plus safe **in-place upgrade** in `install.cmd` /
    `install.ps1` that preserves `state\` (`nodes.json`, `queue.json`, logs, and
    history). Updated `nodes.example.json` includes both CPU and GPU Slurm Lease
    templates.

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.2.1/scheduleurm-0.2.1-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.2.1-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle (e.g. `0.1.0-win.4` or `0.2.0`),
   stop any running `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files are preserved).

## Migrating HPC Nodes (CPU & GPU) to Slurm Lease

Update your `nodes.json` for every Slurm-managed HPC node: remove `sudo_ssh_host`
/ `sudo_ssh_run_as`, set `"host"` to your login node SSH alias, and set
`"slurm_lease": true` (plus `"slurm_lease_partition": "gpu"` and
`"slurm_lease_gpus_enabled": true` for GPU nodes; see `docs/CONFIGURATION.md` and
`docs/nodes.example.json`). Restart the watcher after updating `nodes.json`.

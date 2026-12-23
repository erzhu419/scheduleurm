# Scheduleurm 0.4.1

Cross-platform maintenance release for **Linux / WSL** (wheel + sdist, Python
3.10+) and **Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's fixed in 0.4.1

### Accurate Slurm Lease `CPU free` Accounting & Concurrency Guard
- **Respect real host `loadavg` alongside Slurm allocations**: Previously,
  Slurm lease nodes calculated `free_cpu` solely from Slurm's booked
  `CPUAlloc`, ignoring out-of-Slurm shadow processes or oversubscribed jobs
  (e.g., showing `16/32` free on a host already at `load=32.9`). `free_cpu`
  now uses the conservative lower bound across Slurm allocations, live host
  `loadavg`, and `reserved_cpu_cores` (even when `physical_cores` is omitted).
- **Broker-lock launch race protection without double-counting**: The remote
  Slurm broker now rechecks `max(committed, round(loadavg + pending_ema))`
  under `.broker.lock` so concurrent clients launching onto shadow-loaded
  nodes cannot oversubscribe physical cores during the 1-minute `loadavg`
  ramp-up window (while excluding already-running external `.batch` parents),
  and fixes a fallback bug when a freshly sampled heartbeat reports `loadavg=0.0`.
- **Consistent expandable slots, GPU gating, and QoS batch planning**: Caps
  `slurm_lease_expandable_slots` and per-GPU expansion/lease slot checks by
  `free_cpu`, excludes load-saturated nodes from shared QoS contender counts
  in `cpu_batch_plan`, and annotates CPU rejection reasons with
  `load=<val> slurm_alloc=<n>` when host load is the limiting factor.

Includes all features from **0.4.0** (uncapped client `slurm_lease_max_jobs = 0`
default, demand-driven Slurm GPU batch steps & elastic CPU slots, live multi-GPU
telemetry & 10s NVML averaging, optional `windows_monitor_gpus: false`, accurate
OOM/exit forensics & result-sync disk guard, and native Windows Codex account
routing). See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.1/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.1/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.1/scheduleurm-0.4.1-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.1-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

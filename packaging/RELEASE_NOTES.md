# Scheduleurm 0.4.0

Cross-platform release for **Linux / WSL** (wheel + sdist, Python 3.10+) and
**Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's new in 0.4.0

### Slurm Lease & GPU Scheduling Upgrades
- **Uncapped client lease job budget by default (`slurm_lease_max_jobs = 0`)**:
  Removes the artificial client-side 8-job cap so Slurm's own `MaxJobs` / QoS
  limits govern expansion (still configurable to any positive integer).
- **Demand-driven Slurm GPU batch steps, phase-sharing & elastic CPU slots**:
  Optional `slurm_lease_batch_steps` support for safely sharing eligible
  single-GPU batch allocations via `srun` steps with strict owner, cgroup,
  VRAM, utilization, and thread-pressure verification under the broker lock;
  opt-in `gpu_step_cpu_cores` elastic CPU budgets for leased GPU jobs; optional
  user-configured GPU phase-sharing profiles via `gpu_profiles.json`
  (`SCHEDULEURM_GPU_PROFILES_FILE`); and `gzip` + SHA-256 verified lease
  script deployment.
- **Verified worker exit & recovery guards**: Prevents paired GPU leases and
  Slurm steps from finishing or duplicating work on inconclusive probes, and
  clears stale attempt/step metadata cleanly on launch recovery.

### Live GPU Telemetry & TUI Improvements
- **Full-node GPU telemetry for Slurm lease GPU hosts**: Set
  `"slurm_gpu_telemetry_probe": true` on Slurm GPU compute nodes to display all
  physical GPUs (VRAM free/total + 10s NVML average utilization) in `tui-top`
  and `status` while clearly marking GPUs allocated outside the lease pool
  (`4/4 outside lease`).
- **Hide display-only GPUs on Windows CPU nodes**: Set
  `"windows_monitor_gpus": false` on Windows CPU hosts to skip GPU probing
  (`--no-gpu`) and keep the TUI node table focused on real compute GPUs.
- **10-second NVML utilization ring-buffer & `<1%` pulse display**: Reports
  10-second average GPU utilization when NVML supports it, shows `<1%` for
  brief non-zero pulses, and `--` when telemetry is unavailable.

### Reliability, Failure Forensics & Disk Safety
- **Accurate non-zero exit & OOM forensics (stops spurious retries)**:
  - Preserves positive `peak_vram_mb` during brief idle gaps instead of wiping
    it to `0`.
  - Scans the full log for hard-failure patterns (CUDA OOM, RuntimeError, etc.)
    when a task exits non-zero and the log tail only shows later progress.
  - Stops misdiagnosing long-running tasks with observed progress as
    speculative mid-init OOM, and escalates long-running `UNKNOWN` non-zero
    application exits as `APP_NONZERO_EXIT` instead of blindly auto-requeuing
    completed batches.
  - Uses `errors="replace"` for local/SSH subprocess decoding so mid-character
    UTF-8 byte slices in `tail -c` never raise `UnicodeDecodeError`.
- **Result-sync disk guard & large-file exclusions**: Pauses remote result
  syncing without burning retry attempts when local disk free space drops below
  `SCHEDULEURM_RESULT_SYNC_MIN_FREE_GB` (default `20` GB), and excludes bulky
  transient replay buffers (`replay_buffer*.npz`) by default via
  `SCHEDULEURM_RESULT_SYNC_EXCLUDE_PATTERNS`.

### Native Windows Account Routing (retained from 0.3.0)
The Windows ZIP continues to bundle the native Codex account router
(`codex-login.cmd`, `codex-route.cmd`, `open-tui.cmd` account panel with `g` /
`G` / `b`, and `--batch exec` independent pool) with zero WSL or Node.js
requirement. See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.0/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.0/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.0/scheduleurm-0.4.0-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.0-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

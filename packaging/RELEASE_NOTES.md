# Scheduleurm 0.4.2

Cross-platform maintenance release for **Linux / WSL** (wheel + sdist, Python
3.10+) and **Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's fixed in 0.4.2

### Strict CPU-First Placement for Pure-CPU Tasks
- **Keep pure-CPU tasks off GPU servers unless CPU servers are exhausted**:
  Pure-CPU workloads (`est_vram_mb <= 0`) now prioritize dedicated CPU-only
  servers strictly ahead of GPU servers (`node_is_gpu_server`) before comparing
  CPU load ratios. GPU servers are only used as fallback when no eligible
  CPU-only server can fit the task, while explicit `require_node`,
  `preferred_node`, `staged_node`, `resume_preferred_nodes`, and GPU-only
  `allowed_nodes` pins remain preserved.
- **Automatic non-GPU CPU batch pool & clearer `why` diagnostics**:
  `_cpu_labor_node_names()` automatically falls back to non-GPU, non-Windows
  compute nodes when `cpu_labor_node` is not explicitly tagged, and `why` /
  `build_no_fit_reason` now clearly annotate `(GPU-server fallback only)` and
  `only-when-targeted` exclusions.

### Slurm `< 20.11` Cold-Start `FreeMem` vs `MemAvailable` RAM Handling
- **Stop false RAM rejections on warmed-up Linux page cache**: On Slurm
  `< 20.11` (e.g. `19.05.7`), `scontrol show nodes` `FreeMem` reports Linux
  `MemFree` without reclaimable page/slab cache, causing idle CPU nodes with
  tens of GB of real `MemAvailable` to fail `ram_headroom_frac` before any
  lease starts. The broker now detects Slurm `< 20.11`, persists recent
  heartbeat `MemAvailable` readings (`host_mem_cache.json`, 180s TTL), defers
  cold-start `MemFree`-only admission to the broker's launch-time check against
  real `/proc/meminfo` `MemAvailable` (releasing reservations cleanly with
  `slurm_lease_capacity:` if insufficient), and prevents false post-dispatch
  RAM eviction when only `FreeMem` is present.

Includes all features and fixes from **0.4.1** (host `loadavg`-aware Slurm
lease `CPU free` accounting and broker launch concurrency guard) and **0.4.0**.
See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.2/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.2/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.2/scheduleurm-0.4.2-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.2-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

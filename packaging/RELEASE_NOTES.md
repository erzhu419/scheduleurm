# Scheduleurm 0.4.3

Cross-platform maintenance release for **Linux / WSL** (wheel + sdist, Python
3.10+) and **Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's fixed in 0.4.3

### Smooth Slurm Lease Load Balancing Without Chunk Clumping
- **Score Slurm lease nodes by total free physical CPU cores instead of
  single-job `lease_fit` chunks**: Previously, `pick_placement` computed
  `post_cpu_pressure` from `node_schedulable_cpu_free(...)[0]`, which on Slurm
  lease nodes returns the largest single-job window (`lease_fit`) rather than
  the node's total free physical cores (`free_cpu`). That caused two load
  balancing artifacts:
  1. Within a multi-task dispatch wave, tasks clumped in 2–6 task bursts onto
     one node while draining newly opened 8/16/24-core lease chunks instead of
     alternating smoothly across equal peers.
  2. A node holding multiple warm leases with high total free CPU could score
     worse than a busier peer with a larger single-job window.
- Single-lease admission in `node_resources_ok` continues enforcing `lease_fit`,
  while load-balance scoring now uses total free physical cores (`free_cpu`)
  so waves water-fill smoothly across Slurm lease peers.

Includes all features and fixes from **0.4.2** (strict CPU-first placement for
pure-CPU tasks and Slurm `< 20.11` cold-start `FreeMem` vs `MemAvailable` RAM
handling), **0.4.1** (`loadavg`-aware Slurm lease CPU accounting and broker
concurrency guard), and **0.4.0**. See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.3/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.3/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.3/scheduleurm-0.4.3-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.3-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

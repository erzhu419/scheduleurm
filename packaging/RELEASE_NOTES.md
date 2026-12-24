# Scheduleurm 0.4.7

Cross-platform maintenance release for **Linux / WSL** (wheel + sdist, Python
3.10+) and **Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's new in 0.4.7

### Complete Auto-Migration Engine (Multi-GPU, Remote-to-Remote & Shared NFS)
- **Pool-aware, multi-source, multi-GPU migration policy**: Migration no longer
  uses a single global min/max pair across incompatible node pools. It excludes
  `monitor_only`, `retired`, Windows, `blocked_gpu_projects`, and CPU-only
  nodes from GPU targets, evaluates every overloaded `preferred_node` (not only
  the single heaviest host), falls back to secondary targets after staging
  failures, and detects **immediate-slot** availability on multi-GPU servers
  (e.g. an idle GPU1 qualifies at `0s` effective wait even while GPU0 runs a
  long job).
- **Remote-to-remote & shared-NFS staging**: Both `cwd` and `ckpt_dir`
  migration now support zero-copy fast paths across `shared_workspace_group`
  NFS peers and resumable `source -> control-host spool -> target` rsync relays
  (with size caps, fail-closed post-transfer verification, and spool cleanup).
- **Comprehensive target environment & path verification**: Migration checks
  apply both `rewrite_command_paths_for_node` and `apply_node_cmd_rewrites`
  (now with left path-boundary protection to prevent super-path corruption such
  as `/mnt/data` becoming `/mnt/mnt/data`), verify every referenced Python
  interpreter (including `--worker-python`) and external entry script, and
  persist staged-task markers across `watch` and CLI `dispatch` processes.
- **MCP `allowed_nodes` & cleaner `require_node` diagnostics**: Exposes
  `allowed_nodes` in `scheduler_mcp.py:submit_task` to encourage migratable
  `preferred_node + allowed_nodes` submissions over hard `require_node` locks,
  and leads `build_no_fit_reason` with the pinned node's real blocker instead
  of unrelated `require!=...` rows.

### Zero-Fork Thread Probing & General CPU `RLIMIT_NPROC` Protection (Slurm Lease)
- **Zero-fork `/proc` thread and process-tree telemetry**: `lease_agent.py` now
  counts `user_threads` directly from `/proc/<pid>/status` (`Threads:`) without
  forking `ps` (with a pure-Python `/proc/<pid>/stat` fallback for process
  trees), keeping telemetry accurate even when a shared account approaches
  `RLIMIT_NPROC` (e.g. 4096 threads).
- **General & thread-heavy CPU thread headroom gates**: Adds configurable
  per-node CPU thread admission guards (`min_free_user_threads_for_cpu_task`,
  `min_free_user_threads_for_heavy_cpu_task`,
  `max_user_thread_fraction_for_cpu_task`, `cpu_launch_user_thread_reserve`,
  `heavy_cpu_launch_user_thread_reserve`, `default_user_thread_limit`), active
  in-wave debit (including cold Slurm nodes), fail-closed handling when an
  active lease misses `user_threads`, and broker lock-side
  `used + pending_user_threads` enforcement returning clean
  `slurm_lease_capacity` defers instead of `Errno 11` spawn crashes.

Includes all features and fixes from **0.4.6** (shared-account attribution, DDP
grouping, live `sbatch` ETA), **0.4.5**, **0.4.4**, **0.4.3**, **0.4.2**,
**0.4.1**, and **0.4.0**. See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.7/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.7/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.7/scheduleurm-0.4.7-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.7-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

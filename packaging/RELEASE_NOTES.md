# Scheduleurm 0.4.6

Cross-platform maintenance release for **Linux / WSL** (wheel + sdist, Python
3.10+) and **Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's new in 0.4.6

### Shared-Account Ownership Attribution, DDP Multi-GPU Grouping & Live ETA for Direct `sbatch` Jobs
- **Accurate personal ownership on shared HPC accounts**: On shared-login nodes
  (`ssh_user != local_user`), external and direct `sbatch` jobs whose working
  directory or command lives under the node's dedicated `remote_workspace_root`
  (or `owner_workspace_roots`) are now attributed to `<local_user>:this` (with
  provenance badges such as `[sbatch #<job_id>]` or `[other-sched <task_id>]` in
  `desc`), while labmates sharing the same OS account outside that directory
  stay cleanly separated as `<shared_user>:other-sched` or
  `<shared_user>:external?`.
- **DDP / multi-GPU external job merging**: Multi-rank GPU workers spawned by a
  shared launcher (`torch.distributed.run`, `torchrun`, `accelerate`,
  `deepspeed`, `mpirun`) or the same `(SLURM_JOB_ID, ppid)` are grouped into a
  single display row (`node:GPU0,1,2,3`, aggregated VRAM/RAM/CPU) without
  touching scheduler dispatch or Slurm admission.
- **Live ETA and log viewing for direct `sbatch` & cross-machine tasks**:
  - Process snapshots follow `/proc/<pid>/fd/1` (and ancestor descriptors) to
    locate stdout log paths and extract a compact O(1) progress snippet (first
    8 KB + last 32 KB, deduplicated per log file), feeding directly into the
    universal L1/L2 ETA engine so direct `sbatch` jobs show live ETAs and
    support pressing `l` in `tui-top` to tail their log without entering
    `queue.json`.
  - Auto-adopted tasks launched by another Scheduleurm instance automatically
    recover `other_scheduler_task_id`, `progress_file`, and `/tmp/sched_<id>.log`
    even when the Python parent sleeps while waiting on child processes.
- **Cleaner external list**: Filters Scheduleurm's own `queue_shadow.py` helper
  out of external workload displays.

Includes all features and fixes from **0.4.5** (zero-wait bootstrap ETA and
sampling progress display), **0.4.4** (4-layer universal outer-loop ETA system),
**0.4.3** (smooth Slurm lease load balancing), **0.4.2**, **0.4.1**, and
**0.4.0**. See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.6/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.6/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.6/scheduleurm-0.4.6-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.6-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

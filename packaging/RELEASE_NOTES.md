# Scheduleurm 0.4.5

Cross-platform maintenance release for **Linux / WSL** (wheel + sdist, Python
3.10+) and **Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's new in 0.4.5

### Zero-Wait Slow-Step Bootstrap ETA & Sampling-State TUI Display
- **Immediate bootstrap ETA for non-resumed slow-step tasks**: The remote ETA
  collector (`tail_snapshot.py`) now preserves the earliest
  `SCHEDULEURM_PROGRESS` line in addition to the recent 40 lines. When an
  authoritative progress stream is proven to have started from step 0/1 (no
  `resume_from`), slow-step jobs (e.g. 20–40 min/step) immediately report an
  initial `observed_progress_bootstrap` ETA on poll #1 right after startup or a
  daemon restart instead of waiting a full step for sample #2, then seamlessly
  upgrade to the steady-state rolling window (`observed_progress_window`) as
  soon as the next increment arrives.
- **Surface observed progress during rate-sampling wait**: While a resumed task
  or artifact counter (`--progress-glob` / `--progress-jsonl`) waits for its
  second distinct sample under an overrun history fallback, `tui-top` now shows
  `? live <cur>/<total>` instead of hiding the already-observed progress behind
  `? hist`.

Includes all features and fixes from **0.4.4** (4-layer universal outer-loop
ETA system: `SCHEDULEURM_PROGRESS_FILE`, rolling scheduler progress time-series
with inner-loop reset detection, and `--progress-glob` / `--progress-jsonl`),
**0.4.3** (smooth Slurm lease load balancing by total free physical cores),
**0.4.2** (strict CPU-first placement for pure-CPU tasks and Slurm `< 20.11`
cold-start `FreeMem` vs `MemAvailable`), **0.4.1**, and **0.4.0**. See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.5/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.5/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.5/scheduleurm-0.4.5-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.5-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

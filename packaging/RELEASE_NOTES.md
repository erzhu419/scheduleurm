# Scheduleurm 0.4.4

Cross-platform release for **Linux / WSL** (wheel + sdist, Python 3.10+) and
**Windows 10/11 x64** (self-contained portable ZIP bundle).

## What's new in 0.4.4

### 4-Layer Universal Outer-Loop ETA System
- **Layer 1 — Universal Progress Side-Channel & Broad Structured Parser**:
  - Every launched task across Local, SSH, Slurm lease, and Windows backends
    now automatically receives `SCHEDULEURM_PROGRESS_FILE=<log_path>.progress.json`
    in its environment. Overwrite that file from any Python or Bash outer loop
    with a simple JSON object (`{"current": i, "total": N, "unit": "episode"}`)
    to report authoritative whole-job progress immune to noisy stdout or inner
    `tqdm` bars.
  - The remote ETA collector always scans and preserves `SCHEDULEURM_PROGRESS`
    lines even when verbose logs exceed the 16 KB tail window, and the parser
    now accepts same-row `"total"`, `"fraction"`, and `"pct"` across common
    counter keys (`step`, `epoch`, `episode`, `iter`, `done`, `completed`,
    `shard`, `case`, `sample`, `item`) without requiring `"elapsed_seconds"`.
- **Layer 2 — Scheduler-Side Rolling Progress Time-Series**:
  - New `skill/scheduler_eta/progress_series.py` maintains a rolling buffer of
    progress observations (`eta_progress_samples`) across watcher polls with
    in-flight step credit, automatic checkpoint-resume base exclusion, and
    bidirectional outlier trimming (dropping both slow startup/compile spikes
    and artificially short mid-step attach intervals).
  - Detects non-authoritative inner-loop counter resets (e.g. a per-shard
    `21/21 -> 1/21` sub-loop) and stops reporting misleading sub-loop ETAs.
- **Layer 3 — Zero-Code-Edit Artifact Counting**:
  - New `--progress-glob`, `--progress-jsonl`, and `--progress-total` flags on
    `submit`, `submit-jsonl`, and MCP `submit_task` count matching artifact
    files or non-empty JSONL rows directly on the target node (Linux & Windows)
    and feed straight into the rolling time-series estimator — no script edits
    required.
- **Layer 4 — Honest Overrun Display & Agent Contract**:
  - `format_task_eta` now prints `eta~overrun/hist` instead of a misleading
    fixed floor duration, `tui-top` shows observed `cur/total` progress even
    while sampling rate, and `SKILL.md` / `scheduler_mcp.py` guide AI agents to
    instrument the true outer loop via artifact counting or
    `SCHEDULEURM_PROGRESS_FILE`.

Includes all features and fixes from **0.4.3** (smooth Slurm lease load
balancing by total free physical cores), **0.4.2** (strict CPU-first placement
for pure-CPU tasks and Slurm `< 20.11` cold-start `FreeMem` vs `MemAvailable`),
**0.4.1**, and **0.4.0**. See the
[account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.4.4/packaging/README.md#optional-account-panel)
or the
[Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.4.4/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.4/scheduleurm-0.4.4-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.4.4-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle, stop any running
   `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files and accounts are preserved).

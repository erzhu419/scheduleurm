# scheduleurm

[中文 README](README_CN.md) · English

**Multi-resource (CPU + RAM + VRAM) job scheduler for ML training across heterogeneous nodes.** Ships as a [Claude Code](https://docs.anthropic.com/en/docs/claude-code) skill, but the underlying `scheduler.py` is a plain Python script you can drive from any LLM agent (or by hand).

Built for the real shape of ML research: dozens of multi-hour training runs, mixed GPU/CPU jobs, mixed local/remote nodes, peak-memory uncertainty, processes that get killed and need to resume, externally-launched jobs that need to be tracked retroactively.

## Current algorithm research result

The main research policy is **BG** (`BackgroundCompetitionContinuousLaneRollout`).
Frozen Poisson-arrival simulations using four measured service catalogues and
96 paired tapes in 12 fresh seed blocks show **8.33% lower mean flow time** and
**17.03% lower mean per-tape common-completion P90** relative to exact enumerated
single-lane MaxWeight. The finite continuation branch retains its **HOLD** as
exploratory negative evidence. See the [main result and limitations](md/main_result_BG_20261003.md)
and [algorithm layer](algorithm/README.md) for the research implementation.

## What it actually does

| Problem you have today | What scheduleurm gives you |
|---|---|
| Eyeballing `nvidia-smi` to decide if there's room for one more run | `status` prints free CPU/RAM/VRAM per node; `dispatch` greedily fills capacity |
| Duplicate runs clobbering `--out_dir` / `--ckpt-dir` because you forgot one was running | Same run-identity dedup at dispatch (race-guarded across launching window too); active `--ckpt-dir` is globally exclusive by default |
| 14h of training lost to OOM because the host has no swap left | RAM headroom enforced before placement (fixed 2GB on WSL local; 10% on remote) |
| GPU utilization at 100% but VRAM still low | RL nodes can ignore util and pack by the 1/3+grace VRAM rule; strict nodes can keep a util saturation guard |
| Pre-empted task silently restarts from step 0 instead of resuming | `--ckpt-dir` + `--resume-flag` injects `<flag> <ckpt_path>` on re-dispatch |
| Child started outside the scheduler doesn't show up anywhere | Watcher auto-adopts external GPU + CPU procs every 60s |
| Same task being recommended `5GB RAM` because one bad sibling did | History uses **p80 of last 10 samples** — single outliers don't pin estimates |
| Re-running a config takes manual `--vram` / `--cpu` guessing | Auto-fills resource estimates from per-`--signature` history |
| `Bash run_in_background` doesn't notify when training finishes | `wait-for --signature 'X/*'` blocks until terminal — wrap in bg bash for a wakeup |

## Cluster model

A node is described by a few resource knobs:

```python
NODES = {
    "local":     {"host": None,       "cpu_cores": 16, "ram_mb": 56*1024,  "ram_headroom_mb": 2048, "ram_headroom_frac": 0.20, "max_vram_per_task": None, "max_concurrent_running": 10, "gpu_util_saturation_pct": None},
    "remote-A":  {"host": "remote-A", "cpu_cores": 12, "ram_mb": 200*1024, "ram_headroom_frac": 0.10, "max_vram_per_task": None, "max_concurrent_running": None},
    "remote-B":  {"host": "remote-B", "cpu_cores": 12, "ram_mb": 200*1024, "ram_headroom_frac": 0.10, "max_vram_per_task": None, "max_concurrent_running": None},
}
```

- `host=None` means local; otherwise an SSH alias from `~/.ssh/config` (passwordless required).
- `cpu_cores` / `ram_mb` are the **schedulable** budget. Use physical cores, not hyperthreads, unless you deliberately want to oversubscribe CPU.
- `ram_headroom_mb` / `ram_headroom_frac` — RAM kept unallocated as buffer. Fixed MB wins when set; remotes usually use the fraction.
- `max_vram_per_task` — `None` auto-derives from probed GPU `total_mb`; set a number to cap (e.g. WSL local 4060 8GB caps individual tasks at 4GB so two can share).
- `max_concurrent_running` — defense-in-depth above CPU/RAM bookkeeping (catches under-declared RAM tasks).

GPUs are auto-probed at dispatch via `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu`. CPU/RAM is read from `/proc/loadavg` + `/proc/meminfo` (over SSH for remotes).

Configure your cluster in `~/.claude/scheduler/nodes.json`, outside the repository. Alternatively set `SCHEDULEURM_NODES_FILE` to an absolute JSON path. Without a file, only the local machine is enabled, with a conservative one-core budget. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) and [nodes.example.json](docs/nodes.example.json). Restart the watcher after changing this file.

## Install

Requires: Python 3.10+, `nvidia-smi` on each GPU node, passwordless SSH for remotes, optional `systemd --user` for the watcher daemon.

### Package / Release (`v0.4.1`)

#### Linux / WSL (Python 3.10+)

Fresh install:

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.1/scheduleurm-0.4.1-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

Upgrade an existing wheel install:

```bash
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.1/scheduleurm-0.4.1-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
# Restart your watcher so it loads the new version:
systemctl --user restart scheduler   # or restart your manual `scheduleurm watch` process
```

> **Note for `./install.sh --link` repository installs:** If your machine runs
> directly from a symlinked git clone (`~/.claude/skills/scheduler -> <repo>/skill`),
> do **not** run `pip install` — just `git pull` (if tracking `master`) and restart
> the watcher (`systemctl --user restart scheduler`). If you are already running the
> latest local checkout with `slurm_lease`, no manual upgrade command is needed.

#### Windows 10/11 x64 (Portable ZIP Bundle — Fresh Install & In-Place Upgrade)

1. Download `Scheduleurm-0.4.1-Windows-x64.zip` from
   [Releases](https://github.com/erzhu419/scheduleurm/releases) and **extract the
   entire ZIP** (do not run from inside the Explorer ZIP preview).
2. **If upgrading** from an older Windows bundle (e.g. `0.1.0-win.4` or `0.2.0`), stop any
   running `start-watcher.cmd`, `open-tui.cmd`, and Codex/MCP server pointing to
   the install folder first.
3. Double-click `install.cmd` (or run `.\install.cmd -InstallDir "D:\Apps\Scheduleurm"`
   in PowerShell). It installs or **upgrades in place** to `%LOCALAPPDATA%\Scheduleurm`
   with bundled Python 3.14, `textual`, `mcp`, and `pywin32` (no admin rights
   needed), and **preserves `state\` (`nodes.json`, `queue.json`, logs, history)**
   on upgrade. If `state\nodes.json` still contains legacy `"sudo_ssh_host"` entries,
   the installer warns you to migrate them to `"slurm_lease": true`.
4. Launch from the Start Menu (**Scheduleurm**) or `open-tui.cmd`; start automatic
   dispatch with `start-watcher.cmd`. Optional Codex MCP registration (from the
   install folder in PowerShell):

```powershell
$here = (Get-Location).Path
codex mcp add scheduleurm -- (Join-Path $here 'runtime\python.exe') -X utf8 -B (Join-Path $here 'run.py') --mcp
```

Configure your nodes as above (including `"slurm_lease": true` for zero-sudo
Slurm HPC nodes — see [Slurm Lease Backend](#slurm-lease-backend-zero-sudo-hpc)
below), then run `scheduleurm watch --interval 60` (or `start-watcher.cmd` on
Windows). `scheduleurm-mcp` is the local stdio MCP entry point. Installing the
package never starts services or alters private configuration or existing task
state. See the [package guide](packaging/README.md) and
[Releases](https://github.com/erzhu419/scheduleurm/releases).

#### Terminal view and optional account routing

`scheduleurm tui-top` adapts the node summary to the terminal. Press `n` for
full resource details or `b` to toggle the account panel. The Windows ZIP
includes a native account router. From the install folder, run
`.\codex-route.cmd login work` to enable the panel without WSL or Node.js.
See the [account guide](packaging/README.md#optional-account-panel).
Press `g` to cycle accounts or `G` to return to automatic routing.

### Repository / Claude Skill

```bash
git clone https://github.com/erzhu419/scheduleurm.git
cd scheduleurm
./install.sh                  # LINK mode: ~/.claude/skills/scheduler -> clone/skill
# OR
./install.sh --link           # LINK mode: symlink ~/.claude/skills/scheduler -> clone/skill
                              #            edits in the clone are picked up immediately
                              #            (recommended if you plan to git pull / hack on it)
# OR
./install.sh --copy           # COPY mode: install a snapshot, including algorithm modules
# OR
./install.sh --no-systemd     # skip watcher unit; you'll run watch by hand
                              # (combinable with --link)
```

**COPY vs LINK in one line:** COPY is "install once, forget"; LINK is "develop here, no copy step". After `--link`, `git pull` updates the live skill; `systemctl --user restart scheduler` picks up scheduler.py changes in the running watcher. Don't move/delete the clone in LINK mode — the symlink would break.

Verify:
```bash
python3 ~/.claude/skills/scheduler/scheduler.py status
systemctl --user status scheduler   # if --no-systemd was NOT passed
python3 ~/.claude/skills/scheduler/test_regression.py    # 290+ regression checks
```

Uninstall: `./uninstall.sh` (preserves state) · `./uninstall.sh --purge-state` (wipes queue/history/logs).

## Use it (3 ways)

### From Claude Code as a skill

After install, the skill is auto-discovered. Just say what you want:

> Run this script
>
> Any GPU room left?
>
> Launch these 6 ablation seeds
>
> Cancel t0042
>
> Wake me when it's done

Trigger surface (the skill description routes any of these to the scheduler):

- **Submit / launch a job** — "run a job", "submit a job", "launch a job", "train", "eval", "inference", "run this script", "run this python", "run a sweep", "data prep", "kick off X", "fire off X", "queue up X", "schedule X", "dispatch X", "deploy X", "send to GPU", "put on gpu_a"
- **Status / inspect** — "GPU free?", "any free RAM?", "what's running?", "which node has room?", "node status", "show queue", "show jobs", "show tasks", "how many tasks running"
- **Job control** — "cancel job", "kill job", "stop job", "clear queue", "forget X", "rebalance", "redispatch", "reassign"

(See [`README_CN.md`](README_CN.md) for the Chinese trigger phrases — the skill matches both.)

The skill translates intent → `submit` / `dispatch` / `status` / `wait-for` calls. See [`skill/SKILL.md`](skill/SKILL.md) for the full decision rules.

### From a client supporting local stdio MCP (Codex / Claude / Cursor / Cline)

The MCP wrapper at [`skill/integrations/scheduler_mcp.py`](skill/integrations/scheduler_mcp.py) exposes 12 tools, including bulk CPU submission and cancellation, over stdio JSON-RPC. It uses the same scheduler, queue, watcher and algorithms as the CLI. Installation and client configuration are in [`skill/integrations/README.md`](skill/integrations/README.md).

### Directly from the CLI

```bash
sch=~/.claude/skills/scheduler/scheduler.py

# Submit a training run; resource estimates auto-fill from history (or fall back to defaults)
python3 $sch submit \
  --description "RE-SAC b1 multi-gpu" \
  --cwd /path/to/repo \
  --signature "RE-SAC/b1/multi-gpu" \
  --git-repo /path/to/repo \
  --ckpt-dir /path/to/repo/ckpts \
  --resume-flag '--resume_from' \
  --cmd "/abs/path/to/python -u train.py --seed 42"

# Greedy-fill capacity across all queued tasks
python3 $sch dispatch

# Live status
python3 $sch status

# Wait for a batch (exit 0 when all in-signature reach terminal)
python3 $sch wait-for --signature 'RE-SAC/b1/*' --poll 30

# Cancel a queued task; running needs --force
python3 $sch cancel t0042
```

Full subcommand list: `python3 scheduler.py --help`.

## Shared SSH Transport

Scheduler commands and file transfers share per-route admission across local
processes: eight slots, with two reserved for probes/cancellation and at most
two concurrent bulk transfers. Capacity waits do not consume launch/result
retries or mark a node offline, and never wait while holding the state lock.
SSH sessions reuse route-specific control sockets; gpu1/gpu2 selection considers
the shared route occupancy and retains the alternate route on connection failure.

Project rsync calls using `scheduler._ssh_rsync_shell_for_node(node)` automatically
use the same admission. For other project transport commands, use the common
entrypoint on the scheduler host:

```bash
python3 skill/transport_exec.py --bulk -- rsync -az -e "ssh -J gpu_a" source/ user@host:destination/
python3 skill/transport_exec.py -- ssh gpu_a hostname
```

Clients on other machines and raw SSH calls that bypass this entrypoint are not
covered by the local shared budget. Transport wait timing is recorded in
`~/.claude/scheduler/transport_coord/waits.jsonl`.

## Slurm Lease Backend (Zero-Sudo HPC)

On Slurm-managed HPC clusters where out-of-band ("shadow") SSH processes on
compute nodes are prohibited, Scheduleurm `v0.2.0+` provides **`SlurmLeaseBackend`**
(`skill/scheduler_slurm_lease/`):

- **All workloads are visible in Slurm (`squeue` / cgroup / cpuset)**: Instead of
  `sudo ssh nodeXYZ`, Scheduleurm submits normal-user `sbatch` lease jobs on the
  login node and runs scheduled tasks inside those Slurm allocations.
- **Zero sudo & automatic multi-client sharing**: Multiple Linux, WSL, and Windows
  clients sharing a cluster account coordinate through one shared NFS
  `slurm_lease_root` directory (`flock`), automatically reusing active leases,
  respecting account QoS CPU/job caps, and letting idle leases exit cleanly after
  `slurm_lease_idle_timeout_s`.
- **Windows-safe deployment**: The ~76 KB lease agent/broker deployment payload
  automatically streams over SSH stdin (`bash -s`) on Windows to stay below
  Win32's 32,767-char `CreateProcess` command-line limit.
- **Full CPU + GPU support (`v0.2.1+`)**: `SlurmLeaseBackend` covers **both CPU
  and GPU (`--gres=gpu`) compute nodes**, mapping `SLURM_JOB_GPUS` to logical
  `CUDA_VISIBLE_DEVICES`, packing multiple GPU tasks per leased card, isolating
  CPU-only tasks in zero-GPU leases, and offering `"slurm_lease_gpu_monitor_only": true`
  when a node's CUDA userspace library is broken. Legacy read-only `slurm_job_id`
  records remain inspectable via `LegacyExternalBackend`.

### Migrating HPC Nodes in `nodes.json`

For each Slurm-managed HPC CPU or GPU node in `~/.claude/scheduler/nodes.json`
(Linux/WSL) or `%LOCALAPPDATA%\Scheduleurm\state\nodes.json` (Windows):

1. **Remove** legacy `"sudo_ssh_host"` and `"sudo_ssh_run_as"` fields.
2. Point `"host"` to your normal-user login node SSH alias (with optional
   `"ssh_proxy_jump"` / `"ssh_proxy_jumps"`).
3. Enable `"slurm_lease": true` and configure the Slurm parameters (all clients
   sharing the same cluster account should use the same NFS `"slurm_lease_root"`):

```json
"hpc-node001": {
  "host": "hpc-login",
  "slurm_lease": true,
  "slurm_lease_node": "node001",
  "slurm_lease_partition": "cpu",
  "slurm_lease_qos": "normal",
  "slurm_lease_cpus_per_slot": 1,
  "slurm_lease_max_total_cpus": 0,
  "slurm_lease_max_lease_cpus": 96,
  "slurm_lease_max_jobs": 10,
  "slurm_lease_chunk_cpus": 8,
  "slurm_lease_idle_timeout_s": 45,
  "slurm_lease_root": "~/scheduleurm_work/.slurm_leases",
  "remote_workspace_root": "/home/YOUR_USER/scheduleurm_work",
  "cpu_cores": 96,
  "physical_cores": 96,
  "reserved_cpu_cores": 1,
  "ram_mb": 0,
  "max_vram_per_task": 0,
  "cpu_slot_accounting": true,
  "disable_auto_adopt": true,
  "capabilities": ["cpu"]
},
"hpc-node007": {
  "host": "hpc-login",
  "slurm_lease": true,
  "slurm_lease_node": "node007",
  "slurm_lease_partition": "gpu",
  "slurm_lease_qos": "normal",
  "slurm_lease_gpus_enabled": true,
  "slurm_lease_gpu_gres": "gpu",
  "slurm_lease_gpu_lease_cpus": 8,
  "slurm_lease_gpu_vram_mb": 11264,
  "slurm_lease_gpu_monitor_only": false,
  "slurm_lease_max_lease_cpus": 32,
  "slurm_lease_idle_timeout_s": 45,
  "slurm_lease_root": "~/scheduleurm_work/.slurm_leases",
  "remote_workspace_root": "/home/YOUR_USER/scheduleurm_work",
  "cpu_cores": 32,
  "physical_cores": 32,
  "max_tasks_per_gpu": 4,
  "cpu_slot_accounting": true,
  "disable_auto_adopt": true,
  "capabilities": ["cpu", "cuda", "torch_cuda", "jax_cuda"]
}
```

Set `"slurm_lease_qos": ""` if your cluster does not use `--qos`. If Slurm binaries
are not on the non-interactive login `$PATH`, set `"slurm_bin_dir"` (otherwise
`$PATH` and `/cm/shared/apps/slurm/*/bin` are checked automatically). Restart the
watcher (`systemctl --user restart scheduler` or reopen `start-watcher.cmd`) after
updating `nodes.json`. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) and
[docs/nodes.example.json](docs/nodes.example.json) for all fields.

## Load-balanced migration (Phase 3.0)

When you submit `--preferred-node A` and node A has a long backlog while node B is nearly free, scheduleurm proactively migrates one queued task per dispatch cycle from A to B — **only when all of these hold**:

1. **A is heavily loaded**: A's `eta_load` (sum of remaining-seconds across all in-flight tasks pinned there) > `MIGRATION_LOAD_RATIO × B's eta_load` (default ratio = 2.0)
2. **B is genuinely free**: B's `eta_load` < `MIGRATION_FREE_THRESHOLD_S` (default 10 min). Migrating between two loaded nodes just shifts work, doesn't balance it.
3. **The task is portable**: `--preferred-node A`, no `--require-node`, not `auto_adopted`, ETA ≥ `MIGRATION_MIN_TASK_ETA_S` (300 s — short tasks don't recoup staging cost).
4. **Staging succeeds**: cwd is rsync'd to B if missing; `--ckpt-dir` is rsync'd if ≤ `MIGRATION_MAX_CKPT_SIZE_MB` (default 2048 MB); `python` from cmd is executable on B.

If any check fails → no migration this cycle, task stays on A, the reason is stashed in `task['last_migration_skip']` for inspection.

ETA is the load-imbalance signal, not task count (one 30-hour job ≠ thirty 1-hour jobs). ETA is computed every watcher cycle from log tails:

| Tier | Source | Accuracy | Trigger |
|---|---|---|---|
| 0 | `tqdm` bracket `[<elapsed><<remaining>, <rate>]` — its smoothed-rate estimate | Best | When script uses tqdm |
| 1 | Rate from `(current, total)` parsed in tail (e.g. `[Epoch 22/200]`, `Iter 1234/5000`) | Good | When tail has both numbers |
| 2 | Rate from `Iter N` in tail + `--max_iters N` / `--n_epochs N` / `--max_steps N` in cmd | Decent | When tail only has current |
| 3 | History EWMA − elapsed | Coarse | Fallback for new signatures |
| — | 0 (unknown) | None | No signal at all |

New tasks can expose progress without a project-specific parser:

```text
SCHEDULEURM_PROGRESS {"current": 40, "total": 100, "unit": "iteration", "elapsed_seconds": 240}
```

Emit this flushed JSON record at start, every 30-60 seconds, on phase changes,
and at completion. Use the actual configured total. Recent timestamp deltas
estimate remaining work without counting restored checkpoints as new work.
For multi-phase jobs, include one-based `phase_index` and `phase_count`; add
`remaining_phases_seconds` from measured timings, or report a whole-job
`remaining_seconds`. Without future-phase timing, ETA stays unknown rather than
claiming the training loop finishes the whole job. Existing tqdm and ordinary
JSON/dict epoch, episode, step, and iteration counters remain supported.
If a structured log omits its total, the collector also reads small JSON protocols
from the command's `--out` / `--output` run directory (`results/protocol.json`,
then `protocol.json`), followed by `<entrypoint>_protocol.json` and `protocol.json`
beside the entrypoint. This discovery does not depend on a project or script name.
Counter units must match the budget; an explicit logged or command-line total
takes precedence over a shared default protocol. Multi-phase jobs still need
future-phase timing or a whole-job progress record.
See [the submission skill](skill/SKILL.md#progress-contract-for-new-tasks).

The same progress signal is also folded into `~/.claude/scheduler/runtime_history.json`.
For later scheduler placement and ETA display with the same cmd/cwd/env parameters,
scheduleurm uses runtime-history projections before falling back to the legacy
signature EWMA/default duration. The exact runtime key intentionally ignores
signature/project/description labels so a harmless signature rename does not lose
local timing history.

Tunables (all env-var overridable; no code edit; takes effect after watcher restart):

| Var | Default | Meaning |
|---|---|---|
| `SCHEDULEURM_MIGRATION_LOAD_RATIO` | `2.0` | Source load must exceed this × target load |
| `SCHEDULEURM_MIGRATION_FREE_THRESHOLD_S` | `600` | Target's eta_load must be under this many seconds |
| `SCHEDULEURM_MIGRATION_MAX_PER_DISPATCH` | `1` | Cap on migrations per 60s dispatch cycle |
| `SCHEDULEURM_MIGRATION_MIN_TASK_ETA_S` | `300` | Tasks shorter than this aren't migrated (staging cost > savings) |
| `SCHEDULEURM_MIGRATION_MAX_CKPT_SIZE_MB` | `2048` | Reject migration if ckpt > this size (rsync would take too long) |
| `SCHEDULEURM_MIGRATION_MAX_CWD_SIZE_MB` | `1024` | Reject migration if cwd > this size (excludes .git/__pycache__/*.pyc, mirroring rsync excludes) |
| `SCHEDULEURM_MIGRATION_COOLDOWN_S` | `1800` | Same task cannot be migrated again within this many seconds (anti-oscillation) |
| `SCHEDULEURM_MIGRATION_MIN_SOURCE_LOAD_S` | `600` | Absolute floor on source eta_load — load_ratio alone allows trivial imbalances (target=0s, source=2s, ratio=2x → would migrate a 600s task to save 2s) |
| `SCHEDULEURM_STAGING_TTL_S` | `600` | TTL on _STAGING_CACHE / _STAGED_TASKS entries; older than this forces re-rsync to pick up content edits while the task waited in queue |
| `SCHEDULEURM_STAGING_FAIL_COOLDOWN_S` | `3600` | Per-(task,target) cooldown after a failed staging attempt — prevents the first 2 doomed candidates from permanently starving the rest of the queue |

Migration emits a `task_migrated` event in `~/.claude/scheduler/logs/watcher.log` (JSONL, also pushed to Feishu when configured), prints a `MIGRATE from → to (eta=...s)` line on `scheduler dispatch`, and rewrites the task's `preferred_node` + sets `last_block_reason` so it's visible in `scheduler status` too. Sibling `task_preempted` events surface the same way for high-prio preemption.

`scheduler status` now shows per-node `eta_load` so you can see imbalance directly:

```
=== nodes ===
  local       GPU0=...  cpu=...  ram_free=...  eta_load=8.0d
  gpu_a   GPU0=..., GPU1=...  cpu=...  ram_free=...  eta_load=1.2d
  gpu_b  GPU0=..., GPU1=...  cpu=...  ram_free=...  eta_load=1.9d
```

## Backend routing

All new launches use the scheduler's own backend routing:

- `Backend` (ABC) — `launch(task, node_state=None)` / `kill` / `batch_probe`
- `LocalBackend` — `ssh + nohup` path; calls `_ClaimManager.claim()` first when the node has `enable_claims=True` (Phase 3.2 / 3.4)
- `WindowsBackend` — Windows CPU-node launch/probe path
- `LegacyExternalBackend` — read-only compatibility for old externally-managed records such as historical `slurm_job_id` tasks
- `HybridBackend` — local/windows/legacy routing; this is what `_BACKEND` actually is

**Phase 3.2 / 3.4 cross-scheduler claims (shipped)**:

When a node has `NODES["x"]["enable_claims"] = True`, all scheduleurm
instances on that machine (different state dirs / different OS users)
share `/tmp/scheduleurm/claims.json` mutated under `flock`. Each user
deploys their own `_claims_${USER}.py` (sticky `/tmp/scheduleurm` would
otherwise block cross-user overwrite); the shared `claims.json` and
`claims.lock` are mode 0666; the script writes IN-PLACE under flock
(no `os.rename` — that fails cross-user in sticky dirs).

`LocalBackend.launch` does an atomic capacity check before `ssh+nohup`.
The check enforces the same placement policy as local `_gpu_fits`:
total CPU/RAM/VRAM caps, per-task VRAM cap, VRAM margin, and the 1/3+grace
packing rule. Util saturation isn't replicated cross-scheduler (no shared
util reading). Nodes with `gpu_util_saturation_pct=None` skip that gate and
rely on VRAM/CPU/RAM; strict nodes still gate on util in `pick_placement`
before `claim` is invoked.

Failed claims split: capacity conflicts return `CLAIM_RACE:` (task back
to queue, no fail-count increment, retry next cycle) while transport /
setup errors return `CLAIM_ERROR:` (real launch failure, counts toward
`MAX_LAUNCH_RETRY` so a chronically-broken node escalates). Watcher
periodically `renew_many`s our live claims and `gc_stale`s any expired-
plus-dead ones from any scheduler. PIDs owned by other users count as
alive (`PermissionError` from `kill(pid,0)` means the proc exists).
`scheduler_id` is a persistent UUID stored in `STATE_DIR/claim_owner_id`
so a scheduleurm restart still matches its own pre-restart claims.

`probe_all` subtracts pending (pre-PID) claims from the node's free
resources, so a competing scheduler's `pick_placement` sees the
launch-race window as occupied even before the host process shows up
in `ps`/`nvidia-smi`.

The same shared file also carries an `intents` queue for launch admission:
each claim attempt first registers a FIFO ticket, then may claim only if it
does not delay an older intent that could run now. Smaller/disjoint work can
still backfill behind an older task that is currently blocked by resources.
Intent tickets have their own short TTL (`claim_intent_ttl_s`, default 180s)
so a dead scheduler does not pin the queue. If an older intent waits past
`claim_fifo_strict_after_s` (default 1800s), younger work that would consume
that older task's future slot is blocked even when the older task cannot run
right now; disjoint work can still backfill.

The remote claim script also does a best-effort live resource recheck while
holding the claims lock (`claim_live_check=True` by default): manual/non-
scheduleurm CPU load, RAM pressure, and `nvidia-smi` GPU memory are treated as
synthetic external claims. This closes the probe→claim race with outside users;
if `/proc`/`nvidia-smi` is unavailable, it falls back to claims-only behavior.
Use `scheduler claims [--node NODE]` to inspect both active claims and FIFO
intents; `status`, `why`, and `tui` surface intent counts/head tickets too.

This is still not a full multi-user fairshare system: there is no quota system
or cross-scheduler preemption. The claims layer provides atomic over-commit
prevention plus FIFO-with-backfill launch admission for scheduler-managed
launches.

## Architecture (one screen)

```
                     ┌────────────────────────────────────────────────┐
                     │  scheduler.py — single Python module            │
                     │                                                 │
   user / agent →    │   submit  → queue.json (atomic, fcntl-locked)   │
                     │   dispatch → pick_placement(NODES, history) →   │
                     │              probe_node (ssh or local) →        │
                     │              wrap_cmd_docker / inject -u →      │
                     │              ssh node 'cmd' OR local Popen      │
                     │   watch    → 60s loop:                          │
                     │              - dispatch                         │
                     │              - check_running (peak VRAM/RAM)    │
                     │              - diagnose_terminal (4 rules)      │
                     │              - eviction (mem ≥ 1/3+grace)          │
                     │              - auto-adopt external procs        │
                     └────────────────────────────────────────────────┘
                                          ↕
                              ~/.claude/scheduler/
                                  queue.json          ← live tasks
                                  vram_history.json   ← per-sig p80 samples
                                  escalations.jsonl   ← heal session inbox
                                  logs/watcher.log    ← rotated, JSONL events
```

**State separation:** the `skill/` dir contains code only. All runtime state lives in `~/.claude/scheduler/`. `install.sh` never touches state — re-running upgrades code only.

**Key invariants** (all enforced + regression-tested):
1. Same run identity cannot be in two `running`/`launching` slots simultaneously; broad signatures can run in parallel when `cmd`/`cwd`/env/result identity differs; the same `--ckpt-dir` cannot be shared by active tasks unless explicitly overridden.
2. Tasks killed externally with a usable checkpoint requeue with `--resume-flag` injected (never restart from step 0).
3. Atomic state writes: tmp file → fsync → `os.replace` (no half-written queue.json after SIGKILL).
4. `kill` always uses process group + signal escalation (SIGTERM → wait 10s → SIGKILL); docker tasks `docker stop` first.
5. Single oversized allocation = OOM in <5min (visible). Slow leak protection comes from `peak_ram_mb` upward tracking + post-dispatch eviction.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the deeper version.

## Resource estimation: how p80 history works

When you submit a task with `--signature X`:
1. If `--cpu`/`--ram-mb`/`--vram` explicitly passed → use them.
2. Else look up `vram_history[X]` → use the **p80 of the last 10 peak samples**.
3. Else cascade: same-description-key siblings → same-prefix history → project median → defaults.

When a task finishes, watcher folds `peak_vram_mb` and `peak_ram_mb` into `vram_history[X]["{vram,ram}_samples"]`, recomputes `vram_mb`/`ram_mb` as the p80, and caps the samples list at 10. **One outlier doesn't pin all future estimates** — that was the headline bug in this category before p80.

Legacy single-value records (from before p80) auto-migrate: the existing value is seeded as the first sample on the next write.

## Common request → action

| Phrase | Action |
|---|---|
| "run this" / "submit this" / "launch this" | `submit` + `dispatch`; report node:GPU + log path + resume_from |
| "run these N seeds" / "launch this sweep" / "kick off N seeds" | submit all N with same `--signature` prefix; ONE `dispatch` |
| "GPU free?" / "status" / "what's running?" / "node status" / "show queue" | `status`; highlight GPUs under the 1/3+grace freeze line |
| "rebalance" / "redispatch" / "reassign" | `dispatch` (watcher does this automatically every 60s) |
| "cancel t0042" / "kill t0042" / "stop t0042" | queued: `cancel`. running: confirm + `cancel --force` |
| "clear queue" / "wipe the queue" | `clear-queue` (dry-run) → `clear-queue --confirm` (running tasks NEVER touched) |
| "show t0042" / "details on t0042" | `show t0042` |
| "wake me when done" / "notify me when finished" | wrap `wait-for --signature 'X/*'` in `Bash run_in_background` |
| "adopt the one running outside" / "take over an external job" | watcher auto-adopts every 60s; manual `adopt` for edge cases |
| "show resource history" / "show usage profile" | `history` |

## Hard constraints (the design refuses to do these)

- Never auto-`cancel --force` running tasks. User must confirm.
- Never touch running tasks during `dispatch`/`clear-queue`/`rebalance`.
- Never run image push or env rsync while holding the state lock (would block watcher).
- Never silently restart a task from step 0 — if no `--resume-flag` was set, it's by user choice; if set, the resume path is exercised.
- Never kill a task that has a usable checkpoint (the eviction path picks the youngest, never one with `peak_vram>0` AND a recent ckpt).

## Project layout

```
scheduleurm/
├── README.md / README_CN.md
├── LICENSE
├── install.sh             # idempotent: copies skill, installs systemd unit
├── uninstall.sh           # removes skill (state preserved unless --purge-state)
├── skill/                 # source of truth — what install.sh copies into Claude Code
│   ├── SKILL.md
│   ├── scheduler.py
│   ├── env_deploy.py      # docker / conda env delivery (per --env-spec)
│   ├── tui.py             # tui-top: live cluster view (top-style refresh)
│   ├── test_regression.py # 290+ regression checks (one per known footgun)
│   ├── test_hook.sh       # PostToolUse hook script for Claude Code
│   └── integrations/
│       ├── scheduler_mcp.py    # MCP server wrapper (12 tools)
│       └── README.md
├── systemd/
│   └── scheduler.service  # user unit; install.sh rewrites paths and enables
└── docs/
    ├── ARCHITECTURE.md    # deeper design notes
    ├── CONFIGURATION.md   # NODES dict, env vars, headroom tuning
    └── FOOTGUNS.md        # the war-stories that produced regression tests
```

## Regression tests

`skill/test_regression.py` has 290+ checks, each tied to a real bug that hit production. Examples:

- OOM-pattern false-positives (bare "Killed" matched our own diag text → 50h compute lost)
- Test-state leak into live queue.json (sentinel `ast.walk` test catches future regressions)
- Stale `launching` WAL state after watcher restart (recovery path verified)
- Image digest drift skipping the launch-path push check (P1 bypass)
- p80 outlier resistance + legacy single-value migration

Run before any non-trivial scheduler edit:
```bash
python3 skill/test_regression.py
```

A `PostToolUse` hook (`test_hook.sh`) auto-runs the suite after Edit/Write to scheduler files when integrated with Claude Code.

## Why "scheduleurm"?

`scheduler` + `slurm`. It is not slurm — slurm is for HPC clusters with batch queues; this is for the messier reality of a few personal-dev nodes where you want one tool that survives `Ctrl-C`, manual `kill -9`, host reboots, and externally-spawned children, without losing track of what's running where.

## Status / scope

- Active use: Linux / WSL2 + remote SSH GPU/CPU nodes + Slurm Lease HPC CPU & GPU nodes + Windows 10/11 x64 clients, 24/7 background watcher, several thousand tasks/month.
- Tested with: NVIDIA GPUs (2080Ti/3060/3080Ti/4060/A100), Linux/WSL, native Windows 10/11 x64 portable bundle, and zero-sudo Slurm CPU & GPU lease pools (`sbatch` + shared NFS).
- Not yet covered: macOS native, K8s/RayCluster integration.
- Not a goal: enterprise multi-tenant cluster management (group fairness, billing). Each client owns its own queue and coordinates on shared hosts via claims or shared Slurm leases.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

Designed iteratively with Claude Opus + Codex review. Every regression test has a story behind it; the [`docs/FOOTGUNS.md`](docs/FOOTGUNS.md) file is the changelog of those stories.

# Configuration

## Nodes

The node inventory is loaded from `~/.claude/scheduler/nodes.json`. Set
`SCHEDULEURM_NODES_FILE` to use another absolute path. An explicitly selected
missing or invalid file is an error; it never silently falls back to another cluster.
The JSON object replaces the entire inventory, so omit `local` to prohibit local
dispatch. Without a nodes file, only the local machine is enabled, with a one-core
budget and live RAM/GPU probing.

Start from [nodes.example.json](nodes.example.json), replace the paths and SSH
aliases, and set each node's physical CPU budget before enabling the watcher:

```bash
mkdir -p ~/.claude/scheduler
cp docs/nodes.example.json ~/.claude/scheduler/nodes.json
chmod 600 ~/.claude/scheduler/nodes.json
```

Remote hosts use your existing `~/.ssh/config`. Keep login names, identities,
jump-host addresses and ports there, not in the repository. Check each alias with
`ssh -o BatchMode=yes compute-a true`. No scheduler-specific password or API key
is required.

| Field | Meaning |
|---|---|
| `host` | SSH alias, or `null` for local execution |
| `cpu_cores` | Physical CPU budget, before subtracting reserved cores |
| `reserved_cpu_cores` | Cores left for the OS and other work |
| `ram_mb` | RAM capacity in MB; `0` uses the live probe |
| `ram_headroom_mb` / `ram_headroom_frac` | Fixed or fractional RAM headroom |
| `capabilities` | Only advertise installed runtimes: e.g. `cpu`, `cuda`, `torch_cuda`, `jax_cuda` |
| `max_vram_per_task` | Optional per-task VRAM cap |
| `max_tasks_per_gpu` | Concurrent tasks admitted on each GPU |
| `max_concurrent_running` | Optional per-node task cap |
| `enable_claims` | Cross-scheduler resource claims on shared nodes |
| `remote_workspace_root` | Remote staging destination |
| `remote_path_prefixes` | Absolute local project roots mapped into that destination |
| `ssh_proxy_jump` / `ssh_proxy_jumps` | Optional jump aliases; SSH config can also supply these |
| `monitor_only` | Probe a login node without dispatching tasks there |
| `slurm_lease` | Set `true` to dispatch via zero-sudo shared Slurm lease jobs (CPU and GPU) instead of direct SSH / sudo |
| `slurm_lease_node` | Target Slurm compute node name (defaults to the inventory key) |
| `slurm_lease_partition` | Slurm partition for lease allocations (default: `cpu`; e.g. `gpu` for GPU nodes) |
| `slurm_lease_qos` | Slurm QoS for lease allocations (default: `normal`; set `""` if your cluster uses no `--qos` flag) |
| `slurm_lease_max_total_cpus` | Total CPU budget cap across the account's Slurm jobs (`0` = uncapped; defaults to `48` only for `research` QoS, else `0`) |
| `slurm_lease_max_lease_cpus` | Maximum CPUs in a single Slurm lease job (defaults to `slurm_lease_max_total_cpus` or `48`) |
| `slurm_lease_cpus_per_slot` | Slurm CPUs allocated per Scheduleurm CPU slot (default: `1`) |
| `slurm_lease_max_jobs` | Optional client-side concurrent Slurm job cap (`0` = uncapped by client, letting Slurm enforce `MaxJobs`; default: `0`) |
| `slurm_lease_chunk_cpus` | Minimum CPU chunk size when creating a new Slurm lease job (default: `8`) |
| `slurm_lease_idle_timeout_s` | Seconds an empty lease waits before exiting cleanly (default: `180`, min `30`) |
| `slurm_lease_gpus_enabled` | Set `true` to enable GPU Slurm leases (`--gres=gpu`) on a GPU compute node |
| `slurm_lease_batch_steps` | Set `true` to allow demand-driven `srun` GPU step sharing on eligible single-GPU Slurm batch allocations (default: `false`) |
| `slurm_lease_gpu_gres` | Slurm GRES resource name for GPU leases (default: `gpu`, passed as `--gres=<name>:1`) |
| `slurm_lease_gpu_lease_cpus` | CPUs requested alongside each 1-GPU Slurm lease (default: `8`) |
| `slurm_lease_gpu_vram_mb` | Nominal VRAM per GPU in MB before the first live `nvidia-smi` sample (e.g. `11264`) |
| `slurm_lease_gpu_monitor_only` | Set `true` to monitor GPUs without auto-dispatching GPU tasks (useful if node CUDA userspace driver is broken) |
| `slurm_gpu_telemetry_probe` | Set `true` (with `slurm_process_probe`) to display live VRAM/utilization for all physical GPUs on a Slurm GPU host |
| `slurm_lease_max_total_gpus` | Total GPU budget cap across the account's Slurm jobs (`0` = uncapped) |
| `slurm_lease_root` | Shared NFS directory for lease coordination (defaults to `<remote_workspace_root>/.slurm_leases` or `~/scheduleurm_work/.slurm_leases`) |
| `slurm_bin_dir` | Optional Slurm `bin` directory on the login node (auto-discovers `$PATH` and `/cm/shared/apps/slurm/*/bin` when omitted) |
| `windows_monitor_gpus` | On Windows hosts with `windows_monitor: true`, set `false` to skip GPU probing (`--no-gpu`) and omit display-only GPUs from `tui-top` |

### Slurm Lease Nodes (Zero-Sudo HPC — CPU & GPU)

On Slurm-managed HPC clusters where out-of-band ("shadow") SSH processes on
compute nodes are prohibited, enable `"slurm_lease": true` on each CPU or GPU
compute node and point `"host"` at your normal-user login node SSH alias (remove
any legacy `"sudo_ssh_host"` / `"sudo_ssh_run_as"` fields). Scheduleurm submits
normal `sbatch` lease jobs (`--partition=cpu` or `--partition=gpu --gres=gpu:1`)
and runs all tasks inside those Slurm allocations so every workload is natively
visible and accounted for in `squeue` / Slurm cgroups.

For GPU nodes (`"slurm_lease_gpus_enabled": true`), Scheduleurm maps Slurm's
`SLURM_JOB_GPUS` physical indices to logical `CUDA_VISIBLE_DEVICES`, packs
multiple GPU tasks onto leased cards while keeping CPU-only tasks in separate
zero-GPU leases (`CUDA_VISIBLE_DEVICES=""`), and supports
`"slurm_lease_gpu_monitor_only": true` if a node's CUDA userspace library is
temporarily unavailable.

Multiple Scheduleurm clients (across Linux, WSL, and Windows) sharing the same
cluster account automatically share and pack into the same Slurm leases when
configured with the same NFS `slurm_lease_root`. Leases exit automatically after
`slurm_lease_idle_timeout_s` of inactivity.

An explicit empty `{}` `nodes.json` starts the scheduler with zero configured
nodes (useful for inspecting the TUI on a fresh Windows install before adding
hosts).

Restart `systemctl --user restart scheduler` after changing nodes. When using a
custom file, also supply `SCHEDULEURM_NODES_FILE` to the watcher service and MCP
client; using the default location avoids per-process environment configuration.

## Runtime Settings

Scheduler-wide defaults are in `skill/scheduler_config.py`; supported
`SCHEDULEURM_*` environment settings are read there, including:

- `SCHEDULEURM_RESULT_SYNC_MIN_FREE_GB` (default `20.0`, set `0` to disable): pauses remote result sync before burning retry attempts when local disk free space falls below the threshold.
- `SCHEDULEURM_RESULT_SYNC_EXCLUDE_PATTERNS` (default `replay_buffer*.npz,*.replay_buffer.npz*`, set `none` to disable): comma-separated `rsync --exclude` patterns for result sync.
- `SCHEDULEURM_GPU_PROFILES_FILE` (default `~/.claude/scheduler/gpu_profiles.json`): optional JSON file defining user GPU phase-sharing profiles (`cmd_contains`/`cmd_regex`, `gpu_phase_group`, `gpu_phase_peer_mb`, `est_vram_mb`, `gpu_step_cpu_cores`, `gpu_phase_threads_env`).

The source is modular: the CLI and MCP both load the same modules and algorithm layer.

`./install.sh` defaults to symlinking the repository. `./install.sh --copy`
installs a snapshot of the skill, algorithms and simulation helpers.
`--no-systemd` installs without starting the watcher. Neither mode overwrites
your nodes file or task state.

Training admission, dependency files, resume flags, priorities and resource
hints are task submission parameters. See the CLI `--help` and
[CLI examples](../README.md#directly-from-the-cli). Measured RAM/VRAM history belongs to the user
state directory and is not distributed as cluster configuration.

## State And Publication

Queue, resource/runtime history, logs, launch records and transport budgets live
under `~/.claude/scheduler/`. Do not edit task state while the watcher runs;
use `submit`, `cancel-batch`, `doctor` and the inspection commands.

The public repository includes code, tests, research source and compact evidence,
with anonymized host labels and paths. Raw per-task transport logs, queue snapshots,
large generated replay outputs and private operational configuration are excluded.
Those research outputs can be regenerated with the experiment scripts, but live
hardware experiments require your own configured nodes and environments.

## Known Issues

Archived hardware experiment registrations retain their original provenance
digests. Anonymizing source paths changes the corresponding source bytes, and
some raw outputs are intentionally not distributed. Tests that require those
frozen live-hardware bundles are not a clean-install test suite. Register new
hardware measurements for your own cluster rather than reusing those launch
authorizations. Core scheduler tests are `skill/tests/test_scheduler_*.py`;
the public node configuration tests are `skill/tests/test_public_node_config.py`.

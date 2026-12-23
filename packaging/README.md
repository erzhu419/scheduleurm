# Scheduleurm

Schedule CPU, RAM and GPU jobs across heterogeneous Linux, WSL, Slurm HPC, and
Windows hosts. The CLI, TUI, and optional local stdio MCP server share the same
queue and algorithms.

## Install

### Linux / WSL (Python 3.10+)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.4.6/scheduleurm-0.4.6-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --help
```

Omit `[mcp,tui]` for the standard-library-only CLI.

### Windows 10/11 x64 (Portable Bundle)

Download `Scheduleurm-0.4.6-Windows-x64.zip` from
[GitHub Releases](https://github.com/erzhu419/scheduleurm/releases), extract the
entire archive, and run `install.cmd`. It bundles an isolated Python runtime
with `textual`, `mcp`, and `pywin32`, installs to `%LOCALAPPDATA%\Scheduleurm`
without administrator rights, and preserves `state\` on in-place upgrades.

## Configure and Run

Configure your own nodes in `~/.claude/scheduler/nodes.json` (or
`%LOCALAPPDATA%\Scheduleurm\state\nodes.json` for the Windows portable bundle),
or select a file with `SCHEDULEURM_NODES_FILE`. SSH aliases and identities belong
in your own SSH config. See the
[configuration guide](https://github.com/erzhu419/scheduleurm/blob/master/docs/CONFIGURATION.md)
and [node example](https://github.com/erzhu419/scheduleurm/blob/master/docs/nodes.example.json).

For Slurm-managed HPC CPU and GPU compute nodes where direct SSH / shadow tasks
are prohibited, set `"slurm_lease": true` (and `"slurm_lease_gpus_enabled": true`
for GPU nodes) so Scheduleurm runs all tasks inside normal Slurm lease
allocations (`sbatch`) coordinated through a shared NFS `slurm_lease_root`.

```bash
~/.venvs/scheduleurm/bin/scheduleurm status
~/.venvs/scheduleurm/bin/scheduleurm watch --interval 60
# With the tui extra:
~/.venvs/scheduleurm/bin/scheduleurm tui-top
```

Installing the package does not start a watcher or modify services, credentials
or existing task state. Queue, history and logs use `~/.claude/scheduler/` (or
`SCHEDULEURM_STATE_DIR`). Run `watch` to enable automatic dispatch; retain your
process manager for continuous operation.

## Optional account panel

Windows includes its own router. From the installation folder in PowerShell, run

```powershell
.\codex-route.cmd login work
.\open-tui.cmd
```

Use a different alias for each profile. The launcher reuses an installed Windows
Codex executable or downloads and verifies the official Windows x64 CLI on
first login. No WSL, Node.js or separate Python install is required. Set
`SCHEDULEURM_CODEX_EXE` to an absolute path to use a specific trusted executable.
Keep `state\codex-accounts` private. Use `.\codex-route.cmd list` to see profiles
and `.\codex-route.cmd logout work` to sign out an idle one.

From your project, invoke the installed `codex-route.cmd exec` for up to 8
concurrent calls. The optional `--batch exec` mode distributes separate calls
among the first three profiles in alias order, up to eight per profile across
both modes. It ignores manual selection. Each invocation runs one task.
Use `resume SESSION_UUID` or `fork SESSION_UUID` for an existing session.
The launcher leaves the global `codex` command and Desktop settings alone.

### External router (optional)

Set `SCHEDULEURM_CODEX_ROUTER_PY` to the absolute path of a trusted,
compatible `codex_account_router.py` used by your CLI. A native path loads
the router locally. A Linux path starting with `/` on Windows delegates
the panel to WSL with Python 3.10+ in the selected distribution.
For example, from the Windows installation directory in PowerShell

```powershell
$env:SCHEDULEURM_CODEX_WSL_DISTRO = 'Ubuntu'
$env:SCHEDULEURM_CODEX_ROUTER_PY = '/home/user/tools/codex_account_router.py'
.\open-tui.cmd
```

Replace both values for your setup. Omit the distro to use the WSL default.
If your CLI uses a custom pool, set `SCHEDULEURM_CODEX_WSL_ACCOUNTS_ROOT`
to its absolute Linux path. The panel uses the distribution's default user.
Unset `SCHEDULEURM_CODEX_ROUTER_PY` to restore the built-in Windows launcher.
Without a configured account the panel stays hidden.

Use `n` for node details, `b` to toggle the panel, `g` to cycle accounts and
`G` for automatic routing. Manual priority takes effect at the next fresh
CLI invocation. The router may fall back when quota is insufficient.
Running jobs, thread-bound CLI resumes and independent pools keep their accounts.
External routers and user account files are not part of this distribution.

## MCP

With the `mcp` extra installed, configure a local stdio MCP client to launch
`/ABS/HOME/.venvs/scheduleurm/bin/scheduleurm-mcp` (or on Windows portable:
`runtime\python.exe -X utf8 -B run.py --mcp`) without arguments.
It exposes 12 tools for submission, inspection, dispatch and cancellation.
The [MCP guide](https://github.com/erzhu419/scheduleurm/blob/master/skill/integrations/README.md)
contains client-specific configuration examples.

## Source and License

[Source repository](https://github.com/erzhu419/scheduleurm). MIT license.
The package includes scheduler modules, placement algorithms and portable
service-rate summaries, but not research result directories or cluster login
configuration. The complete research sources remain in the repository.

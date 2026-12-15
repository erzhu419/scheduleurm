# Scheduleurm 0.2.2

Cross-platform release for **Linux / WSL** (wheel + sdist, Python 3.10+) and
**Windows 10/11 x64** (self-contained portable ZIP bundle).

## Highlights

- The node table in `tui-top` now uses the available width. Four-GPU hosts
  group cards in two pairs when space is limited. Press `n` for full Slurm
  allocation details and `b` to toggle the sidebar.
- Windows can use the same optional WSL account router as the CLI. The
  panel distinguishes routed CLI jobs from independent batch jobs. A manual
  choice applies to new calls. Existing jobs and thread-bound CLI resumes
  keep their original account. Use `g` to cycle accounts and `G` for AUTO.
- Account changes are serialized. A delayed refresh cannot undo the latest
  selection. Windows bundle tests cover the installed UI and in-place upgrades.

The [account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.2.2/packaging/README.md#optional-account-panel)
describes configuration. The router is an optional external component.
Ordinary scheduling works without WSL or an account.

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.2.2/scheduleurm-0.2.2-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.2.2-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle,
   stop any running `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files are preserved).

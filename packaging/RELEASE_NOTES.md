# Scheduleurm 0.3.0

Cross-platform release for **Linux / WSL** (wheel + sdist, Python 3.10+) and
**Windows 10/11 x64** (self-contained portable ZIP bundle).

## Native Windows account routing

The Windows ZIP includes a local Codex account router. No WSL, Node.js or
separate Python installation is needed. Scheduling continues to work offline
without signing in.

1. Install the ZIP, then open `codex-login.cmd` in the installation directory.
   Enter a short alias and follow the official CLI sign-in flow. Repeat for
   additional profiles. If the CLI is missing, first login downloads the
   official Windows x64 CLI 0.177.3 and checks its SHA-512 digest.
2. Open `open-tui.cmd`. Click a profile or press `g` to switch and `G` for
   AUTO. New calls follow your choice when quota permits. Running calls and
   thread-bound CLI resumes keep their original profiles.
3. Run tasks through `codex-route.cmd exec` (8 concurrent slots). For an
   independent pool, use `codex-route.cmd --batch exec` for each task, with
   up to 3 profiles and 8 concurrent calls per profile.

Existing Desktop and global CLI settings stay unchanged. Explicit WSL routing
is still available. See the [account panel guide](https://github.com/erzhu419/scheduleurm/blob/v0.3.0/packaging/README.md#optional-account-panel)
or the [Windows guide in Chinese](https://github.com/erzhu419/scheduleurm/blob/v0.3.0/packaging/windows/README.md#可选账号面板).

## Install / Upgrade (Linux & WSL)

```bash
python3 -m venv ~/.venvs/scheduleurm
~/.venvs/scheduleurm/bin/python -m pip install --upgrade \
  'scheduleurm[mcp,tui] @ https://github.com/erzhu419/scheduleurm/releases/download/v0.3.0/scheduleurm-0.3.0-py3-none-any.whl'
~/.venvs/scheduleurm/bin/scheduleurm --version
```

## Install / Upgrade (Windows 10/11 x64)

1. Download `Scheduleurm-0.3.0-Windows-x64.zip` from the assets below and
   **extract the full ZIP**.
2. If upgrading from an older Windows bundle,
   stop any running `start-watcher.cmd`, `open-tui.cmd`, or MCP server first.
3. Run `install.cmd` to install or upgrade `%LOCALAPPDATA%\Scheduleurm` in place
   (existing `state\` files are preserved).

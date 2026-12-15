param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Scheduleurm'),
    [switch]$NoShortcut
)

$ErrorActionPreference = 'Stop'
try {
    if (-not [Environment]::Is64BitOperatingSystem -or
        ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -and $env:PROCESSOR_ARCHITEW6432 -ne 'AMD64')) {
        throw 'This installer is for Windows x64 (AMD64).'
    }

    $InstallDir = [IO.Path]::GetFullPath($InstallDir)
    $source = Join-Path $PSScriptRoot 'app'
    if (-not (Test-Path -LiteralPath (Join-Path $source 'runtime\python.exe') -PathType Leaf)) {
        throw 'Extract the whole ZIP before running install.cmd.'
    }

    $isUpgrade = $false
    if (Test-Path -LiteralPath $InstallDir) {
        if (-not (Test-Path -LiteralPath $InstallDir -PathType Container)) {
            throw "Install path is a file, not a directory: $InstallDir"
        }
        $hasItems = Get-ChildItem -LiteralPath $InstallDir -Force | Select-Object -First 1
        if ($hasItems) {
            $hasRunPy = Test-Path -LiteralPath (Join-Path $InstallDir 'run.py') -PathType Leaf
            $hasState = Test-Path -LiteralPath (Join-Path $InstallDir 'state') -PathType Container
            if ($hasRunPy -and $hasState) {
                $isUpgrade = $true
            } else {
                throw "Install directory is not empty: $InstallDir. Use -InstallDir to choose a new location."
            }
        }
    }

    if ($isUpgrade) {
        $watcherStateFile = Join-Path $InstallDir 'state\.watcher_state.json'
        if (Test-Path -LiteralPath $watcherStateFile -PathType Leaf) {
            try {
                $ws = Get-Content -LiteralPath $watcherStateFile -Raw | ConvertFrom-Json
                if ($ws -and $ws.pid) {
                    $proc = Get-Process -Id ([int]$ws.pid) -ErrorAction SilentlyContinue
                    if ($proc -and $proc.ProcessName -like 'python*') {
                        throw "Scheduleurm watcher (PID $($ws.pid)) appears to be running. Close start-watcher / TUI first, then re-run install.cmd."
                    }
                }
            } catch {
                if ($_.Exception.Message -like 'Scheduleurm watcher*') { throw }
            }
        }

        Write-Host "Upgrading existing Scheduleurm installation in: $InstallDir"
        Write-Host 'Preserving existing state\ (nodes.json, queue.json, logs, history).'

        $runtimeDir = Join-Path $InstallDir 'runtime'
        $backupRuntime = Join-Path $InstallDir 'runtime.prev'
        if (Test-Path -LiteralPath $backupRuntime) {
            Remove-Item -LiteralPath $backupRuntime -Recurse -Force
        }
        if (Test-Path -LiteralPath $runtimeDir) {
            try {
                Move-Item -LiteralPath $runtimeDir -Destination $backupRuntime -Force
            } catch {
                throw "Cannot replace runtime\ (a Scheduleurm TUI, watcher, or MCP server is still using python.exe). Close them and re-run install.cmd."
            }
        }
        try {
            Get-ChildItem -LiteralPath $source | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination $InstallDir -Recurse -Force
            }
            Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README.md') -Destination $InstallDir -Force
        } catch {
            if ((Test-Path -LiteralPath $backupRuntime) -and -not (Test-Path -LiteralPath $runtimeDir)) {
                Move-Item -LiteralPath $backupRuntime -Destination $runtimeDir -Force -ErrorAction SilentlyContinue
            }
            throw
        }
        if (Test-Path -LiteralPath $backupRuntime) {
            Remove-Item -LiteralPath $backupRuntime -Recurse -Force -ErrorAction SilentlyContinue
        }
    } else {
        New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
        Get-ChildItem -LiteralPath $source | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $InstallDir -Recurse
        }
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README.md') -Destination $InstallDir
        New-Item -ItemType Directory -Path (Join-Path $InstallDir 'state') -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $InstallDir 'state\nodes.json') -Value '{}' -Encoding Ascii
        Set-Content -LiteralPath (Join-Path $InstallDir 'state\queue.json') -Value '{"tasks":[],"next_id":1}' -Encoding Ascii
    }

    $ver = (& (Join-Path $InstallDir 'scheduleurm.cmd') --version)
    if ($LASTEXITCODE -ne 0) { throw "Scheduleurm startup failed ($LASTEXITCODE)." }

    if (-not $NoShortcut) {
        $programs = [Environment]::GetFolderPath('Programs')
        $shortcutPath = Join-Path $programs 'Scheduleurm.lnk'
        if (-not (Test-Path -LiteralPath $shortcutPath)) {
            $shell = New-Object -ComObject WScript.Shell
            $shortcut = $shell.CreateShortcut($shortcutPath)
            $shortcut.TargetPath = Join-Path $InstallDir 'open-tui.cmd'
            $shortcut.WorkingDirectory = $InstallDir
            $shortcut.Save()
        }
    }

    if ($isUpgrade) {
        Write-Host "Upgraded Scheduleurm to $ver in: $InstallDir"
        $nodesPath = Join-Path $InstallDir 'state\nodes.json'
        if (Test-Path -LiteralPath $nodesPath -PathType Leaf) {
            $nodesRaw = Get-Content -LiteralPath $nodesPath -Raw
            if ($nodesRaw -match '"sudo_ssh_host"') {
                Write-Warning 'Detected legacy "sudo_ssh_host" in state\nodes.json. For Slurm-managed HPC CPU nodes, switch to "slurm_lease": true (see README.md and nodes.example.json) so all jobs are visible in Slurm.'
            }
        }
    } else {
        Write-Host "Installed Scheduleurm $ver to: $InstallDir"
    }
    Write-Host 'Open Scheduleurm from the Start menu or run open-tui.cmd.'
    Write-Host 'Optional native account panel: run codex-login.cmd, then use codex-route.cmd for CLI tasks.'
    Write-Host 'Read README.md for node / Slurm lease configuration and starting the watcher.'
} catch {
    Write-Error $_ -ErrorAction Continue
    exit 1
}

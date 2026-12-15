"""Locate the native Windows CLI. Only ensure_cli() can download a release."""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path, PureWindowsPath
import shutil
import sys
import tarfile
import tempfile
import urllib.request


# Pinned from https://registry.npmjs.org/@openai%2fcodex/0.177.3-win32-x64
VERSION = "0.177.3"
_URL = f"https://registry.npmjs.org/@openai/codex/-/codex-{VERSION}-win32-x64.tgz"
_SRI = "sha512-g/Z110M+NO7JN0xbQlGmR5WnTWIDSmzReURfSeJ6T7SW96DLQfvYF4GWL8Bh6asHrnAIlUYHugz44W9AFswIfg=="
_TARGET = "x86_64-pc-windows-msvc"
_ENTRY = Path("bin", "codex.exe")


def profile_env(home: Path) -> dict[str, str]:
    """Use the same isolated profile for sign-in, quota lookup and work."""
    env = dict(os.environ, CODEX_HOME=str(home.resolve()))
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"):
        env.pop(name, None)
    return env


def _reserved(part: str) -> bool:
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(part)
    return PureWindowsPath(part).is_reserved()


def _install_dir() -> Path:
    state = Path(os.environ.get("SCHEDULEURM_STATE_DIR") or Path.home() / ".scheduleurm")
    if not state.is_absolute():
        raise ValueError("SCHEDULEURM_STATE_DIR must be an absolute path")
    return state / "codex-cli" / VERSION


def find_cli() -> list[str] | None:
    """Return an argv prefix without invoking a shell, npm, or a PATH shim."""
    override = os.environ.get("SCHEDULEURM_CODEX_EXE")
    if override:
        path = Path(override)
        if path.is_absolute() and path.is_file():
            path = path.resolve()
            if path.suffix.lower() == ".exe":
                return [str(path)]
            if path.suffix.lower() == ".py":
                return [sys.executable, "-B", str(path)]
        raise ValueError("SCHEDULEURM_CODEX_EXE must name an existing absolute .exe or .py file")

    installed = _install_dir() / _ENTRY
    if installed.is_file():
        return [str(installed)]

    # shutil.which may implicitly search the current project on Windows.
    roots = [Path(p.strip('"')) for p in os.get_exec_path() if p]
    if os.environ.get("APPDATA"):
        roots.append(Path(os.environ["APPDATA"]) / "npm")
    cwd = Path.cwd().resolve()
    for root in roots:
        if not root.is_absolute() or root.resolve() == cwd:
            continue
        scope = root / "node_modules" / "@openai"
        native = Path("codex-win32-x64", "vendor", _TARGET) / _ENTRY
        for path in (root / "codex.exe", scope / "codex" / "node_modules" / "@openai" / native, scope / native):
            if path.is_file() and path.resolve().suffix.lower() == ".exe":
                return [str(path)]
    return None


def _download(archive: Path) -> None:
    digest = hashlib.sha512()
    with urllib.request.urlopen(_URL, timeout=90) as response, archive.open("xb") as output:
        if not response.geturl().startswith("https://"):
            raise ValueError("Expected HTTPS for the Codex CLI package")
        while block := response.read(1024 * 1024):
            if output.tell() + len(block) > 200 * 1024 * 1024:
                raise ValueError("Codex CLI download is larger than expected")
            digest.update(block)
            output.write(block)
    if "sha512-" + base64.b64encode(digest.digest()).decode("ascii") != _SRI:
        raise ValueError("Codex CLI package integrity check failed")


def _unpack(archive: Path, stage: Path) -> None:
    # Keep the complete native tree including helper executables and licenses.
    prefix = ["package", "vendor", _TARGET]
    with tarfile.open(archive, "r|gz") as package:
        for member in package:
            parts = member.name.split("/")
            if (member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE) or
                    any(part in ("", ".", "..") or part.endswith((" ", ".")) or
                        ":" in part or "\\" in part or _reserved(part)
                        for part in parts)):
                raise ValueError("Unsafe member in Codex CLI package")
            if parts[:3] != prefix:
                continue
            dest = stage.joinpath(*parts[3:])
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile(member) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
    if not (stage / _ENTRY).is_file() or not (stage / "codex-package.json").is_file():
        raise ValueError("Incomplete Windows x64 Codex CLI package")


def ensure_cli() -> list[str]:
    """Install a verified private copy only when no usable CLI is present."""
    command = find_cli()
    if command:
        return command
    target = _install_dir()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive, stage = Path(tmp) / "codex.tgz", Path(tmp) / "unpacked"
        _download(archive)
        _unpack(archive, stage)
        try:
            stage.rename(target)
        except OSError:
            if not (target / _ENTRY).is_file():  # Concurrent install may have won.
                raise
    return [str(target / _ENTRY)]

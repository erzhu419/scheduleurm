"""Offline tests for native CLI lookup and verified installation."""

import base64
import hashlib
import io
import os
import sys
import tarfile

import pytest

from skill.scheduler_windows import codex_binary as binary


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SCHEDULEURM_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("SCHEDULEURM_CODEX_EXE", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", str(tmp_path), "bin"]))


def test_discovery_never_runs_shims_or_searches_cwd(tmp_path, monkeypatch):
    for file in ("codex.exe", "bin/codex.exe", "tools/codex.cmd", "tools/codex.bat"):
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True)
        path.touch()
    monkeypatch.setenv("PATH", os.environ["PATH"] + os.pathsep + str(tmp_path / "tools"))
    assert binary.find_cli() is None
    npm = (tmp_path / "npm/node_modules/@openai/codex/node_modules/@openai/codex-win32-x64"
           / "vendor/x86_64-pc-windows-msvc/bin/codex.exe")
    npm.parent.mkdir(parents=True)
    npm.touch()
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert binary.ensure_cli() == [str(npm)]
    direct = tmp_path / "tools/codex.exe"
    direct.touch()
    assert binary.find_cli() == [str(direct)]
    for invalid in ("codex.exe", str(tmp_path / "tools/codex.cmd"), str(tmp_path / "missing.exe")):
        monkeypatch.setenv("SCHEDULEURM_CODEX_EXE", invalid)
        with pytest.raises(ValueError):
            binary.ensure_cli()
    fixture = tmp_path / "fake cli.py"
    fixture.touch()
    monkeypatch.setenv("SCHEDULEURM_CODEX_EXE", str(fixture))
    assert binary.find_cli() == [sys.executable, "-B", str(fixture.resolve())]


def test_profile_uses_its_own_login_without_mutating_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", "other")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    env = binary.profile_env(tmp_path)
    assert env["CODEX_HOME"] == str(tmp_path.resolve())
    assert "OPENAI_API_KEY" not in env
    assert os.environ["OPENAI_API_KEY"] == "fixture" and os.environ["CODEX_HOME"] == "other"


def _package(monkeypatch, extra=None):
    stream = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=stream) as tar:
        for name in ("bin/codex.exe", "codex-package.json", "codex-path/rg.exe"):
            item = tarfile.TarInfo("package/vendor/x86_64-pc-windows-msvc/" + name)
            item.size = 4
            tar.addfile(item, io.BytesIO(b"test"))
        if extra is not None:
            tar.addfile(extra)
    stream.seek(0)
    stream.geturl = lambda: binary._URL
    monkeypatch.setattr(binary.urllib.request, "urlopen", lambda url, timeout: stream)
    digest = base64.b64encode(hashlib.sha512(stream.getvalue()).digest()).decode()
    monkeypatch.setattr(binary, "_SRI", "sha512-" + digest)


def test_integrity_checked_before_publish(tmp_path, monkeypatch):
    target = tmp_path / "state/codex-cli" / binary.VERSION
    _package(monkeypatch)
    monkeypatch.setattr(binary, "_SRI", "sha512-bad")
    with pytest.raises(ValueError, match="integrity"):
        binary.ensure_cli()
    assert not target.exists()
    _package(monkeypatch)
    cmd = binary.ensure_cli()
    assert cmd == [str(target / "bin/codex.exe")]
    assert (target / "codex-path/rg.exe").read_bytes() == b"test"
    assert binary.ensure_cli() == cmd


@pytest.mark.parametrize("name", ["../evil", "/absolute", "C:/foo", "sub/../bad", "bad\\path",
                                  "file:ads", "NUL.txt", "link", "hardlink", "fifo"])
def test_reject_unsafe_entries(tmp_path, monkeypatch, name):
    entry = tarfile.TarInfo("package/vendor/x86_64-pc-windows-msvc/" + name)
    if name in ("link", "hardlink"):
        entry.type = tarfile.SYMTYPE if name == "link" else tarfile.LNKTYPE
        entry.linkname = "bin/codex.exe"
    if name == "fifo":
        entry.type = tarfile.FIFOTYPE
    _package(monkeypatch, entry)
    with pytest.raises(ValueError, match="Unsafe member"):
        binary.ensure_cli()
    assert not list((tmp_path / "state/codex-cli").iterdir())

"""Local (and WSL host-drive) disk-space guard for result synchronization."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import shutil
from typing import Callable, Iterable, Optional


LOW_DISK_WAIT_MARKER = "DISK_LOW_WAIT:"
DEFAULT_RESULT_SYNC_EXCLUDE_PATTERNS: tuple[str, ...] = (
    "replay_buffer*.npz",
    "*.replay_buffer.npz*",
    "*replay_buffer*.pkl",
    "*replay_buffer*.pt",
)


def low_disk_waiting(msg: str) -> bool:
    return LOW_DISK_WAIT_MARKER in str(msg or "")


def parse_result_sync_exclude_patterns(
    raw: Optional[str],
    *,
    default: tuple[str, ...] = DEFAULT_RESULT_SYNC_EXCLUDE_PATTERNS,
) -> tuple[str, ...]:
    if raw is None:
        return default
    text = str(raw).strip()
    if not text or text.lower() in ("none", "off", "0", "false"):
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        with open("/proc/version", "r", encoding="utf-8", errors="ignore") as handle:
            return "microsoft" in handle.read(256).lower()
    except OSError:
        return False


@lru_cache(maxsize=1)
def detect_wsl_vhdx_host_mounts() -> tuple[str, ...]:
    """Detect the Windows host mount(s) holding WSL ext4.vhdx (e.g. /mnt/e)."""
    if not _is_wsl():
        return ()
    mnt_root = Path("/mnt")
    if not mnt_root.is_dir():
        return ()
    found: list[str] = []
    try:
        drive_entries = sorted(os.scandir(mnt_root), key=lambda e: e.name)
    except OSError:
        return ()
    for drv in drive_entries:
        if len(drv.name) != 1 or not drv.name.isalpha():
            continue
        if not drv.is_dir(follow_symlinks=False):
            continue
        drv_path = drv.path
        if os.path.isfile(os.path.join(drv_path, "ext4.vhdx")):
            found.append(drv_path)
            continue
        try:
            with os.scandir(drv_path) as sub_it:
                for sub in sub_it:
                    if not sub.is_dir(follow_symlinks=False):
                        continue
                    if os.path.isfile(os.path.join(sub.path, "ext4.vhdx")):
                        found.append(drv_path)
                        break
        except OSError:
            continue
    return tuple(found)


def _nearest_existing_dir(path: str | Path | None) -> Path:
    if path:
        candidate = Path(os.path.expanduser(str(path)))
        while True:
            if candidate.exists():
                return candidate if candidate.is_dir() else candidate.parent
            parent = candidate.parent
            if parent == candidate:
                break
            candidate = parent
    home = Path.home()
    return home if home.exists() else Path("/")


def check_local_disk_space(
    target_path: str | Path | None = None,
    *,
    min_free_gb: float = 20.0,
    extra_check_paths: Iterable[str] = (),
    disk_usage: Callable[[str | Path], object] = shutil.disk_usage,
    wsl_host_mounts: Optional[Iterable[str]] = None,
) -> tuple[bool, str]:
    """Return (ok, message). Blocks with DISK_LOW_WAIT if local or WSL host disk is low."""
    threshold = float(min_free_gb or 0.0)
    if threshold <= 0.0:
        return True, ""

    paths_to_check: list[Path] = [_nearest_existing_dir(target_path)]
    extras = [str(p).strip() for p in (extra_check_paths or ()) if str(p).strip()]
    if extras:
        for extra in extras:
            paths_to_check.append(_nearest_existing_dir(extra))
    else:
        mounts = detect_wsl_vhdx_host_mounts() if wsl_host_mounts is None else tuple(wsl_host_mounts)
        for mount in mounts:
            mp = Path(mount)
            if mp.exists():
                paths_to_check.append(mp)

    seen_devs: set[int] = set()
    for check_path in paths_to_check:
        try:
            dev = os.stat(check_path).st_dev
            if dev in seen_devs:
                continue
            seen_devs.add(dev)
        except OSError:
            pass
        try:
            usage = disk_usage(check_path)
            free_gb = float(getattr(usage, "free")) / float(1024 ** 3)
        except OSError:
            continue
        if free_gb < threshold:
            return (
                False,
                f"{LOW_DISK_WAIT_MARKER} {check_path} free={free_gb:.2f}GB < min={threshold:.1f}GB",
            )
    return True, ""

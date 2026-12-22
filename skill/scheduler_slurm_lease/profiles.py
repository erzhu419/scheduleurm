"""Match submitted commands to user-configured GPU phase-sharing profiles."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re


def _load_gpu_profiles() -> list[dict]:
    """Optionally load user-defined GPU phase-sharing profiles from JSON.

    Default path: ``~/.claude/scheduler/gpu_profiles.json`` (override with
    ``SCHEDULEURM_GPU_PROFILES_FILE``). Missing files return an empty list.
    """
    explicit = str(os.environ.get("SCHEDULEURM_GPU_PROFILES_FILE") or "").strip()
    path = Path(explicit).expanduser() if explicit else Path.home() / ".claude" / "scheduler" / "gpu_profiles.json"
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(raw, dict):
        items = raw.get("profiles") or []
    elif isinstance(raw, list):
        items = raw
    else:
        return []
    return [item for item in items if isinstance(item, dict)]


def apply_gpu_profile(task: dict) -> None:
    """Apply an optional matching GPU phase profile while preserving node pins."""
    cmd = str((task or {}).get("cmd") or "").strip()
    if not cmd:
        return
    for profile in _load_gpu_profiles():
        marker = str(profile.get("cmd_contains") or "")
        pattern = str(profile.get("cmd_regex") or "")
        if marker and marker not in cmd:
            continue
        if pattern:
            try:
                if not re.search(pattern, cmd):
                    continue
            except re.error:
                continue
        if not marker and not pattern:
            continue
        group = str(profile.get("gpu_phase_group") or "").strip()
        if not group:
            continue
        updates: dict = {"gpu_phase_group": group}
        for key in ("gpu_phase_peer_mb", "est_vram_mb", "gpu_step_cpu_cores"):
            val = profile.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                updates[key] = val
        if "est_vram_mb" in updates:
            updates["est_vram_mb_explicit"] = True
        threads_env = str(profile.get("gpu_phase_threads_env") or "").strip()
        if threads_env:
            updates["gpu_phase_threads_env"] = threads_env
        task.update(updates)
        return


def retry_gpu_profile(parent: dict) -> dict:
    """Return the task record to clone on crash retry (hook for profile upgrades)."""
    return parent

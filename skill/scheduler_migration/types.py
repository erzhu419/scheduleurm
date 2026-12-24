"""Shared dataclasses and low-level helpers for migration staging."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

try:
    from scheduler_data_motion.rsync import run_local_rsync
except ModuleNotFoundError:
    from ..scheduler_data_motion.rsync import run_local_rsync


@dataclass(frozen=True)
class MigrationStagingDeps:
    node_configs: dict
    migration_max_cwd_size_mb: int
    staging_cache_hit: Callable[[tuple], bool]
    mark_staging_success: Callable[[tuple], None]
    remote_path_for_node: Callable[[str, str], str]
    rsync_path_for_node: Callable[[str, str], str]
    rsync_shell_for_pair: Callable[[str, str], str | None]
    run_on: Callable[..., tuple[int, str, str]]
    apply_node_cmd_rewrites: Callable[[str, str], str]
    run_subprocess: Callable[..., Any] = subprocess.run
    ssh_rsync_shell_for_node: Optional[Callable[[str], str | None]] = None
    rewrite_command_paths_for_node: Optional[Callable[[str, str], str]] = None
    relay_spool_root: str = os.path.join(
        tempfile.gettempdir(), "scheduleurm-migration-relay"
    )
    relay_spool_stale_s: int = 24 * 60 * 60
    now: Callable[[], float] = time.time


@dataclass(frozen=True)
class MigrationCandidateStagingDeps:
    state_lock: Callable[..., Any]
    load_state: Callable[[], dict]
    probe_all: Callable[[], list]
    identify_migration_candidates: Callable[..., list]
    stage_for_migration: Callable[[dict, str], tuple[bool, str]]
    record_staging_failure: Callable[[str, str], Any]
    notify: Callable[..., Any]
    staged_tasks: dict
    staged_tasks_max: int
    now: Callable[[], float] = time.time
    mark_task_staged: Optional[Callable[[str, str], None]] = None


def node_host(deps: MigrationStagingDeps, node: str | None) -> str | None:
    return (deps.node_configs.get(node or "", {}) or {}).get("host")


def shared_workspace_same_path(
    deps: MigrationStagingDeps,
    source_node: str | None,
    target_node: str | None,
    source_path: str,
    target_path: str,
) -> bool:
    if not source_node or not target_node:
        return False
    src_cfg = deps.node_configs.get(source_node, {}) or {}
    tgt_cfg = deps.node_configs.get(target_node, {}) or {}
    src_group = str(src_cfg.get("shared_workspace_group") or "").strip()
    tgt_group = str(tgt_cfg.get("shared_workspace_group") or "").strip()
    if not src_group or src_group != tgt_group:
        return False
    return os.path.normpath(source_path) == os.path.normpath(target_path)


def rsync_shell_for_node(deps: MigrationStagingDeps, node: str) -> str | None:
    if deps.ssh_rsync_shell_for_node is not None:
        return deps.ssh_rsync_shell_for_node(node)
    return deps.rsync_shell_for_pair("local", node)


def prepare_relay_spool_dir(deps: MigrationStagingDeps, key: tuple) -> str:
    spool_root = os.path.abspath(deps.relay_spool_root)
    os.makedirs(spool_root, mode=0o700, exist_ok=True)
    try:
        os.chmod(spool_root, 0o700)
    except OSError:
        pass
    digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
    spool_dir = os.path.join(spool_root, digest)
    now = deps.now()
    try:
        for entry in os.scandir(spool_root):
            if not entry.is_dir(follow_symlinks=False) or entry.path == spool_dir:
                continue
            if now - entry.stat(follow_symlinks=False).st_mtime > deps.relay_spool_stale_s:
                shutil.rmtree(entry.path, ignore_errors=True)
    except OSError:
        pass
    os.makedirs(spool_dir, mode=0o700, exist_ok=True)
    return spool_dir


def run_migration_rsync(args: list[str], *, kind: str, deps: MigrationStagingDeps) -> tuple[bool, str]:
    return run_local_rsync(
        args,
        operation=f"rsync {kind}",
        run_subprocess=deps.run_subprocess,
        timeout_s=600,
        timeout_human=">10min",
        failure_word=" failed",
        exception_limit=10_000,
    )

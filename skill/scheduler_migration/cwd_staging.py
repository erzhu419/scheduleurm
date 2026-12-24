"""CWD staging for ETA-based task migration."""

from __future__ import annotations

import os
import shlex
import shutil
from pathlib import Path

from .types import (
    MigrationStagingDeps,
    node_host,
    prepare_relay_spool_dir,
    rsync_shell_for_node,
    run_migration_rsync,
    shared_workspace_same_path,
)

try:
    from scheduler_staging.launch_cwd import unsafe_staging_cwd_reason
except ImportError:  # pragma: no cover - package import fallback
    from ..scheduler_staging.launch_cwd import unsafe_staging_cwd_reason


def _extra_exclude_args(task: dict | None) -> list[str]:
    out = []
    for item in ((task or {}).get("stage_excludes") or ()):
        text = str(item or "").strip()
        if text:
            out.append(f"--exclude={text}")
    return out


def _probe_remote_cwd_size_mb(source_node: str, source_cwd: str, *, deps: MigrationStagingDeps) -> tuple[bool, int]:
    try:
        rc_du, out_du, _ = deps.run_on(
            source_node,
            f"du -sm --exclude=.git --exclude=__pycache__ "
            f"--exclude='*.pyc' {shlex.quote(source_cwd)} 2>/dev/null | "
            f"awk '{{print $1}}'",
            timeout=15,
            check=False,
        )
        if rc_du == 0 and out_du.strip().isdigit():
            return True, int(out_du.strip())
    except Exception:
        pass
    return False, 0


def _verify_target_cwd(target_node: str, target_cwd: str, *, deps: MigrationStagingDeps) -> tuple[bool, str]:
    try:
        rc2, _, _ = deps.run_on(
            target_node,
            f"test -d {shlex.quote(target_cwd)}",
            timeout=5,
            check=False,
        )
        if rc2 != 0:
            return False, "cwd still missing after rsync"
    except Exception as exc:
        return False, f"post-rsync ssh check failed: {exc}"
    return True, ""


def stage_cwd(
    source_node: str,
    target_node: str,
    cwd: str,
    *,
    deps: MigrationStagingDeps,
    task: dict | None = None,
) -> tuple[bool, str]:
    unsafe_reason = unsafe_staging_cwd_reason(cwd)
    if unsafe_reason:
        return False, f"UNSAFE_CWD: {unsafe_reason}"
    cwd_key = (source_node, target_node, cwd)
    if deps.staging_cache_hit(cwd_key):
        return True, ""

    src_host = node_host(deps, source_node)
    tgt_host = node_host(deps, target_node)
    source_cwd = deps.remote_path_for_node(source_node, cwd)
    target_cwd = deps.remote_path_for_node(target_node, cwd)

    if shared_workspace_same_path(deps, source_node, target_node, source_cwd, target_cwd):
        try:
            rc_shared, _, _ = deps.run_on(
                target_node,
                f"test -d {shlex.quote(target_cwd)}",
                timeout=5,
                check=False,
            )
        except Exception as exc:
            return False, f"shared workspace cwd check failed: {exc}"
        if rc_shared == 0:
            deps.mark_staging_success(cwd_key)
            return True, ""
        return False, f"shared workspace cwd {target_cwd} missing on {target_node}"

    if (task or {}).get("skip_launch_staging"):
        try:
            rc_skip, _, _ = deps.run_on(
                target_node,
                f"test -d {shlex.quote(target_cwd)}",
                timeout=5,
                check=False,
            )
            if rc_skip == 0:
                deps.mark_staging_success(cwd_key)
                return True, ""
        except Exception:
            pass

    src_path = deps.rsync_path_for_node(source_node, source_cwd.rstrip("/") + "/")
    dst_path = deps.rsync_path_for_node(target_node, target_cwd.rstrip("/") + "/")
    extra_excludes = _extra_exclude_args(task)

    try:
        deps.run_on(target_node, f"mkdir -p {shlex.quote(target_cwd)}", timeout=10, check=False)
    except Exception:
        pass

    # If both endpoints are remote and this queued task has never started on
    # source_node, prefer a direct local→target push when local has the cwd
    # (and source does not). Otherwise relay source→spool→target via local.
    use_local_authoritative = False
    cwd_size_mb = 0
    if source_node:
        du_ok, cwd_size_mb = _probe_remote_cwd_size_mb(source_node, source_cwd, deps=deps)
        if not du_ok and src_host and tgt_host and not (task or {}).get("started_at"):
            local_path = Path(cwd)
            if local_path.is_dir():
                use_local_authoritative = True
                ok_loc, loc_mb = _probe_remote_cwd_size_mb("local", str(local_path), deps=deps)
                if ok_loc:
                    cwd_size_mb = loc_mb

    if cwd_size_mb > deps.migration_max_cwd_size_mb:
        return False, (
            f"cwd {cwd} is {cwd_size_mb}MB > max "
            f"{deps.migration_max_cwd_size_mb}MB; migration aborted "
            f"(rsync would risk hitting the 600s timeout)"
        )

    base_rsync = [
        "rsync",
        "-az",
        "--partial",
        "--exclude=.git",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        *extra_excludes,
    ]

    if src_host and tgt_host and not use_local_authoritative:
        spool_dir = prepare_relay_spool_dir(deps, ("migration_cwd", source_node, target_node, cwd))
        pull_args = list(base_rsync)
        src_shell = rsync_shell_for_node(deps, source_node)
        if src_shell:
            pull_args.extend(["-e", src_shell])
        pull_args.extend([src_path, spool_dir.rstrip("/") + "/"])
        ok, msg = run_migration_rsync(pull_args, kind="cwd remote-to-local", deps=deps)
        if not ok:
            return False, msg

        push_args = list(base_rsync)
        tgt_shell = rsync_shell_for_node(deps, target_node)
        if tgt_shell:
            push_args.extend(["-e", tgt_shell])
        push_args.extend([spool_dir.rstrip("/") + "/", dst_path])
        ok, msg = run_migration_rsync(push_args, kind="cwd local-to-remote", deps=deps)
        if not ok:
            return False, msg

        ok, msg = _verify_target_cwd(target_node, target_cwd, deps=deps)
        if not ok:
            return False, msg
        shutil.rmtree(spool_dir, ignore_errors=True)
        deps.mark_staging_success(cwd_key)
        return True, ""

    rsync_args = list(base_rsync)
    if use_local_authoritative:
        tgt_shell = rsync_shell_for_node(deps, target_node)
        if tgt_shell:
            rsync_args.extend(["-e", tgt_shell])
        rsync_args.extend([os.path.normpath(cwd).rstrip("/") + "/", dst_path])
    else:
        rsync_shell = deps.rsync_shell_for_pair(source_node, target_node)
        if rsync_shell:
            rsync_args.extend(["-e", rsync_shell])
        rsync_args.extend([src_path, dst_path])
    ok, msg = run_migration_rsync(rsync_args, kind="cwd", deps=deps)
    if not ok:
        return False, msg

    ok, msg = _verify_target_cwd(target_node, target_cwd, deps=deps)
    if not ok:
        return False, msg
    deps.mark_staging_success(cwd_key)
    return True, ""

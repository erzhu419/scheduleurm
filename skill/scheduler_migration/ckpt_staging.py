"""Checkpoint staging for ETA-based task migration."""

from __future__ import annotations

import shlex
import shutil

from .types import (
    MigrationStagingDeps,
    node_host,
    prepare_relay_spool_dir,
    rsync_shell_for_node,
    run_migration_rsync,
    shared_workspace_same_path,
)


def source_ckpt_presence(
    source_node: str,
    ckpt_dir: str,
    *,
    deps: MigrationStagingDeps,
) -> tuple[bool, str | None, str]:
    source_ckpt_dir = deps.remote_path_for_node(source_node, ckpt_dir)
    try:
        rc_test, _, _ = deps.run_on(
            source_node,
            f"test -d {shlex.quote(source_ckpt_dir)}",
            timeout=5,
            check=False,
        )
        return rc_test == 0, source_ckpt_dir, ""
    except Exception as exc:
        msg = (
            f"ckpt_dir {ckpt_dir} reachability check on {source_node} "
            f"failed: {str(exc)[:120]}; fail-closed (would otherwise "
            f"migrate without rsyncing the ckpt → silent step-0 restart)"
        )
        return False, None, msg


def probe_ckpt_size(
    source_node: str,
    source_ckpt_dir: str,
    ckpt_dir: str,
    *,
    deps: MigrationStagingDeps,
) -> tuple[bool, int, str]:
    size_mb = -1
    try:
        rc, out, _ = deps.run_on(
            source_node,
            f"du -sm {shlex.quote(source_ckpt_dir)} 2>/dev/null | "
            f"awk '{{print $1}}'",
            timeout=15,
            check=False,
        )
        if rc == 0 and out.strip().isdigit():
            size_mb = int(out.strip())
    except Exception:
        pass
    if size_mb < 0:
        return (
            False,
            -1,
            f"ckpt_dir {ckpt_dir} exists on {source_node} but size "
            f"probe failed; fail-closed (would otherwise migrate "
            f"without rsyncing the ckpt → silent step-0 restart)",
        )
    return True, size_mb, ""


def _verify_target_ckpt_nonempty(
    target_node: str,
    target_ckpt_dir: str,
    *,
    deps: MigrationStagingDeps,
) -> tuple[bool, str]:
    try:
        rc2, out2, _ = deps.run_on(
            target_node,
            f"ls -1 {shlex.quote(target_ckpt_dir)} 2>/dev/null | head -1",
            timeout=5,
            check=False,
        )
        if rc2 != 0 or not (out2 or "").strip():
            return (
                False,
                f"ckpt_dir {target_ckpt_dir} appears empty on {target_node} "
                f"after rsync (rc={rc2}); migration aborted",
            )
    except Exception as exc:
        return False, f"post-rsync ckpt check failed: {exc}"
    return True, ""


def stage_ckpt(
    source_node: str,
    target_node: str,
    ckpt_dir: str,
    size_mb: int,
    *,
    max_ckpt_mb: int,
    deps: MigrationStagingDeps,
) -> tuple[bool, str, bool]:
    if size_mb > max_ckpt_mb:
        return (
            False,
            f"ckpt_dir {ckpt_dir} is {size_mb}MB > max {max_ckpt_mb}MB; "
            f"migration aborted (rsync would take too long)",
            True,
        )

    ckpt_key = (source_node, target_node, ckpt_dir)
    if size_mb <= 0 or deps.staging_cache_hit(ckpt_key):
        return True, "", True

    source_ckpt_dir = deps.remote_path_for_node(source_node, ckpt_dir)
    target_ckpt_dir = deps.remote_path_for_node(target_node, ckpt_dir)

    if shared_workspace_same_path(deps, source_node, target_node, source_ckpt_dir, target_ckpt_dir):
        ok, msg = _verify_target_ckpt_nonempty(target_node, target_ckpt_dir, deps=deps)
        if not ok:
            return False, msg, True
        deps.mark_staging_success(ckpt_key)
        return True, "", True

    src_host = node_host(deps, source_node)
    tgt_host = node_host(deps, target_node)
    src_path = deps.rsync_path_for_node(source_node, source_ckpt_dir.rstrip("/") + "/")
    dst_path = deps.rsync_path_for_node(target_node, target_ckpt_dir.rstrip("/") + "/")
    try:
        deps.run_on(target_node, f"mkdir -p {shlex.quote(target_ckpt_dir)}", timeout=10, check=False)
    except Exception:
        pass

    if src_host and tgt_host:
        spool_dir = prepare_relay_spool_dir(deps, ("migration_ckpt", source_node, target_node, ckpt_dir))
        pull_args = ["rsync", "-az", "--partial"]
        src_shell = rsync_shell_for_node(deps, source_node)
        if src_shell:
            pull_args.extend(["-e", src_shell])
        pull_args.extend([src_path, spool_dir.rstrip("/") + "/"])
        ok, msg = run_migration_rsync(pull_args, kind="ckpt remote-to-local", deps=deps)
        if not ok:
            return False, msg, True

        push_args = ["rsync", "-az", "--partial"]
        tgt_shell = rsync_shell_for_node(deps, target_node)
        if tgt_shell:
            push_args.extend(["-e", tgt_shell])
        push_args.extend([spool_dir.rstrip("/") + "/", dst_path])
        ok, msg = run_migration_rsync(push_args, kind="ckpt local-to-remote", deps=deps)
        if not ok:
            return False, msg, True

        ok, msg = _verify_target_ckpt_nonempty(target_node, target_ckpt_dir, deps=deps)
        if not ok:
            return False, msg, True
        shutil.rmtree(spool_dir, ignore_errors=True)
        deps.mark_staging_success(ckpt_key)
        return True, "", True

    rsync_args = ["rsync", "-az", "--partial"]
    rsync_shell = deps.rsync_shell_for_pair(source_node, target_node)
    if rsync_shell:
        rsync_args.extend(["-e", rsync_shell])
    rsync_args.extend([src_path, dst_path])
    ok, msg = run_migration_rsync(rsync_args, kind="ckpt", deps=deps)
    if not ok:
        return False, msg, True

    ok, msg = _verify_target_ckpt_nonempty(target_node, target_ckpt_dir, deps=deps)
    if not ok:
        return False, msg, True

    deps.mark_staging_success(ckpt_key)
    return True, "", True


def stage_checkpoint_if_needed(
    task: dict,
    source_node: str,
    target_node: str,
    *,
    max_ckpt_mb: int,
    deps: MigrationStagingDeps,
) -> tuple[bool, str, bool]:
    ckpt_dir = task.get("ckpt_dir")
    if not ckpt_dir:
        return True, "", False

    src_present = False
    source_ckpt_dir = None
    if source_node:
        src_present, source_ckpt_dir, error_msg = source_ckpt_presence(
            source_node,
            ckpt_dir,
            deps=deps,
        )
        if error_msg:
            return False, error_msg, True

    if not src_present:
        return True, "", False

    ok, size_mb, msg = probe_ckpt_size(
        source_node,
        source_ckpt_dir,
        ckpt_dir,
        deps=deps,
    )
    if not ok:
        return False, msg, True
    return stage_ckpt(
        source_node,
        target_node,
        ckpt_dir,
        size_mb,
        max_ckpt_mb=max_ckpt_mb,
        deps=deps,
    )

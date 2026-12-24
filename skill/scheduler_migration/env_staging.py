"""Python environment and entry-script checks for ETA-based task migration."""

from __future__ import annotations

import posixpath
import re
import shlex

from .types import MigrationStagingDeps

_PYTHON_PATH_RE = re.compile(r"(/[\w./-]+/python\d*(?:\.\d+)?)\b")
_ENTRY_SCRIPT_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:(?:[\w./-]+/)?(?:python\d*(?:\.\d+)?|bash|sh))\s+(?:-[A-Za-z]+\s+)*(/[\w./-]+\.(?:py|sh))\b"
)


def _path_inside_dir(path: str, directory: str) -> bool:
    if not path or not directory:
        return False
    norm_p = posixpath.normpath(path)
    norm_d = posixpath.normpath(directory).rstrip("/")
    return norm_p == norm_d or norm_p.startswith(norm_d + "/")


def verify_python_env(task: dict, target_node: str, *, deps: MigrationStagingDeps) -> tuple[bool, str, bool]:
    env_spec = str(task.get("env_spec") or "").strip().lower()
    if env_spec.startswith("docker:"):
        return True, "", False

    cmd_str = task.get("cmd") or ""
    if deps.rewrite_command_paths_for_node is not None:
        cmd_str = deps.rewrite_command_paths_for_node(target_node, cmd_str)
    cmd_str = deps.apply_node_cmd_rewrites(target_node, cmd_str)

    py_paths = list(dict.fromkeys(_PYTHON_PATH_RE.findall(cmd_str)))
    checked = False
    for py_path in py_paths:
        checked = True
        try:
            rc, _, _ = deps.run_on(
                target_node,
                f"test -x {shlex.quote(py_path)}",
                timeout=5,
                check=False,
            )
            if rc != 0:
                return (
                    False,
                    f"python at {py_path} not executable on {target_node}; "
                    f"deploy the conda env first (env_spec=conda:... if available)",
                    True,
                )
        except Exception as exc:
            return False, f"env probe failed: {exc}", True

    cwd = task.get("cwd") or ""
    target_cwd = deps.remote_path_for_node(target_node, cwd) if cwd else ""
    script_paths = [
        p for p in dict.fromkeys(_ENTRY_SCRIPT_RE.findall(cmd_str))
        if not _path_inside_dir(p, target_cwd)
    ]
    for script_path in script_paths:
        checked = True
        try:
            rc, _, _ = deps.run_on(
                target_node,
                f"test -r {shlex.quote(script_path)}",
                timeout=5,
                check=False,
            )
            if rc != 0:
                return (
                    False,
                    f"entry script {script_path} missing on {target_node}; "
                    f"cannot migrate task until target node has matching paths/files",
                    True,
                )
        except Exception as exc:
            return False, f"script probe failed: {exc}", True

    return True, "", checked

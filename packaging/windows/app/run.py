"""Use one private state directory for the CLI, terminal UI, watcher, and MCP."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
os.environ.pop("SCHEDULER_PY", None)
os.environ["SCHEDULEURM_STATE_DIR"] = str(root / "state")
os.environ["SCHEDULEURM_NODES_FILE"] = str(root / "state" / "nodes.json")
for _key, _value in (
    ("SCHEDULEURM_RESULT_SYNC_MAX_ATTEMPTS", "0"),
    ("SCHEDULEURM_MIGRATION_MAX_PER_DISPATCH", "0"),
    ("SCHEDULEURM_PROBE_ALL_MAX_WORKERS", "2"),
    ("SCHEDULEURM_PROBE_ROUTE_MAX_WORKERS", "1"),
    ("SCHEDULEURM_RUNNING_PROBE_MAX_WORKERS", "2"),
    ("SCHEDULEURM_RUNNING_PROBE_TIMEOUT_S", "60"),
    ("SCHEDULEURM_LAUNCH_EXEC_MAX_WORKERS", "2"),
    ("SCHEDULEURM_LAUNCH_EXEC_MAX_PER_NODE", "1"),
    ("PYTHONUTF8", "1"),
    ("PYTHONIOENCODING", "utf-8"),
):
    os.environ.setdefault(_key, _value)

openssh = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH"
os.environ["PATH"] = str(openssh) + os.pathsep + os.environ.get("PATH", "")

from scheduleurm.cli import main, mcp_main

if sys.argv[1:] == ["--mcp"]:
    sys.argv.pop()
    mcp_main()
else:
    main()

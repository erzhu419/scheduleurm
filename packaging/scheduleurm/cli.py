"""Launch the same runtime used by the repository installation."""

from importlib.metadata import version
import os
from pathlib import Path
import runpy
import sys


def main():
    if os.name == "nt" and sys.argv[1:2] == ["codex"]:
        from .skill.scheduler_windows.codex_cli import main as codex_main
        raise SystemExit(codex_main(sys.argv[2:]))
    if sys.argv[1:] == ["--version"]:
        print(version("scheduleurm"))
        return
    runpy.run_path(str(Path(__file__).parent / "skill" / "scheduler.py"), run_name="__main__")


def mcp_main():
    runpy.run_path(
        str(Path(__file__).parent / "skill" / "integrations" / "scheduler_mcp.py"),
        run_name="__main__",
    )

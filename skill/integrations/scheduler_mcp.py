#!/usr/bin/env python3
"""MCP server wrapping ~/.claude/skills/scheduler/scheduler.py for cross-AI use.

Same scheduler — different transport. Claude Code uses the SKILL.md auto-route; this MCP
server exposes the same operations as standard MCP tools so a local stdio MCP client
(Codex, Claude Desktop, Cursor, Cline, Continue, custom agents) can drive the queue.

Tool descriptions are written so the host LLM can auto-route user intent to the right call
(e.g. "跑这个 python script" → submit_task; "GPU 还空吗" → node_status; "看看 t0007" → show_task).

Usage (one-time, per client):
    pip install -r skill/integrations/requirements.txt
    Add to client's MCP config:
      {"command": "/usr/bin/python3",
       "args": ["/ABS/HOME/.claude/skills/scheduler/integrations/scheduler_mcp.py"]}

Then restart the client. Tools auto-appear with `submit_task`, `dispatch`, etc.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    sys.exit("MCP SDK not found. Install skill/integrations/requirements.txt in your MCP Python environment.")

SCHED = os.environ.get(
    "SCHEDULER_PY",
    str(Path(__file__).resolve().parents[1] / "scheduler.py"),
)
QUEUE = Path(os.environ.get("SCHEDULEURM_STATE_DIR") or Path.home() / ".claude" / "scheduler").expanduser() / "queue.json"

mcp = FastMCP("scheduler")


def _run(args: list[str], timeout: int = 60) -> dict:
    """Invoke scheduler.py with args, return {ok, stdout, stderr, exit_code}."""
    try:
        r = subprocess.run(
            [sys.executable, SCHED, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout,
        )
        return {
            "ok": r.returncode == 0,
            "exit_code": r.returncode,
            "stdout": r.stdout,
            "stderr": r.stderr,
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": -1, "stdout": "", "stderr": "timeout"}
    except Exception as e:
        return {"ok": False, "exit_code": -1, "stdout": "", "stderr": str(e)}


@mcp.tool()
def submit_task(
    description: str,
    cmd: str,
    cwd: str,
    signature: str,
    vram_mb: Optional[int] = None,
    ram_mb: Optional[int] = None,
    cpu_cores: Optional[int] = None,
    require_node: Optional[str] = None,
    preferred_node: Optional[str] = None,
    allowed_nodes: Optional[list[str]] = None,
    ckpt_dir: Optional[str] = None,
    resume_flag: Optional[str] = None,
    result_dir: Optional[str] = None,
    local_result_dir: Optional[str] = None,
    wait_for_files: Optional[list[str]] = None,
    test_log: Optional[str] = None,
    test_peak_vram_mb: Optional[int] = None,
    test_peak_ram_mb: Optional[int] = None,
    test_cpu: Optional[int] = None,
    progress_glob: Optional[str] = None,
    progress_jsonl: Optional[str] = None,
    progress_total: Optional[int] = None,
    extra_env: Optional[dict[str, str]] = None,
    priority: str = "normal",
    allow_cpu_training: bool = False,
    cpu_training_justification: Optional[str] = None,
    allow_no_resume: bool = False,
    allow_no_ckpt: bool = False,
    allow_shared_ckpt_dir: bool = False,
    allow_remote_large_data: bool = False,
    stage_excludes: Optional[list[str]] = None,
    reroute_on_node_down: bool = False,
    node_down_requeue_s: Optional[int] = None,
    env_spec: str = "none",
    image: Optional[str] = None,
) -> dict:
    """Submit a new task to the scheduler queue.

    Use this when the user wants to launch ANY long-running computation: training, eval,
    data prep, sweep. Pick `cwd` as the absolute path on the target node where the cmd
    runs. `signature` is a stable id like "ProjectName/config-name" — same signature for
    re-runs so peak vram/ram history accumulates and auto-fills future submissions.

    Resource hints (vram_mb/ram_mb/cpu_cores): pass 0 to let the scheduler use sig history
    or DEFAULT (512MB vram, 4096MB ram, 1 cpu). Pass an explicit number when you have a
    specific reason. CPU-only tasks must use vram_mb=0.

    Node targeting & auto-migration:
      - Prefer `preferred_node` + `allowed_nodes` (e.g. `preferred_node="gpu-a"`,
        `allowed_nodes=["gpu-a", "gpu-b"]`) whenever a task can run across multiple
        nodes. When `preferred_node` is full, the scheduler spills or auto-migrates
        the task (staging cwd/ckpt/env) to an idle slot in `allowed_nodes`.
      - Use `require_node` ONLY as a hard lock when the task strictly cannot run on any
        other node (e.g. node-local dataset or output shard that must land on that host's
        disk); `require_node` intentionally disables automatic migration and spillover.

    Resume flow: pass `ckpt_dir` (absolute path on target node) + `resume_flag` (e.g.
    '--resume_from') and the scheduler will inject the latest ckpt on every relaunch.

    Dependency flow: pass `wait_for_files` for eval jobs that require a local checkpoint
    file to exist before dispatch. This is how train-before-eval is enforced without
    burning CPU on missing-model eval loops.

    Local preflight profiling: pass `test_log` if the command has already been run locally
    with tqdm/progress output. The scheduler records its runtime projection before launch
    so ETA/walltime do not start from a blind guess. Pass test_peak_* values when the local
    preflight measured RAM/VRAM/CPU peaks.

    Live outer-loop ETA (choose the lowest-friction option that tracks the TRUE outer loop):
      1. Zero-code-edit artifact counting: if the job writes one file per outer unit (e.g.
         per episode/shard/seed `DONE.json`) or appends one line per unit to a JSONL file,
         pass `progress_glob` (e.g. `"out/**/DONE.json"`) OR `progress_jsonl` (e.g.
         `"out/results.jsonl"`) together with `progress_total` (total outer units).
      2. Universal side-channel file (best for new/edited scripts, Python or Bash): the
         scheduler automatically injects `SCHEDULEURM_PROGRESS_FILE` into every task's env.
         Write a single JSON object at the end of each outer-loop iteration — no `elapsed_seconds`
         needed, immune to noisy stdout/inner tqdm/checkpoint resume:
           `Path(os.environ["SCHEDULEURM_PROGRESS_FILE"]).write_text(json.dumps({"current": i, "total": N, "unit": "episode"}))`
      3. Flushed stdout line: `SCHEDULEURM_PROGRESS {"current": i, "total": N, "unit": "step"}`
         (any counter key like `step`/`epoch`/`episode`/`iter`/`done`/`shard` + `total` works;
         do NOT rely on inner-loop tqdm bars, which reset per shard/epoch).

    Submit-time guards (refuse with explanatory error):
      - training cmd + vram_mb=0 → REFUSED unless allow_cpu_training=True AND
        cpu_training_justification (>=30 chars) is provided.
      - training cmd without ckpt_dir → REFUSED unless allow_no_ckpt=True.
      - training cmd with ckpt_dir but no `--resume*` flag in cmd nor resume_flag set →
        REFUSED unless allow_no_resume=True.
      - ckpt_dir already in use by an active task with a DIFFERENT signature →
        REFUSED unless allow_shared_ckpt_dir=True.
      - identical run identity already queued/running/launching, or a terminal retry
        record still has live/unknown launch artifacts → REFUSED unless the caller
        intentionally sets the CLI's duplicate override outside this MCP wrapper.

    Env delivery (env_spec / image):
      - 'none' (default): cmd assumes env (e.g. conda) exists on target. Use when target
        already has the right conda env at the absolute python path in cmd.
      - 'docker:IMAGE[:TAG]' (with image=IMAGE param OR baked into spec): launch wraps cmd
        in a named `docker run --rm` container with `--gpus device=N`,
        `CUDA_VISIBLE_DEVICES=0`, `--memory <ram_mb>m`, `--cpus <cpu_cores>`, and
        `-v cwd:cwd -w cwd`. First time or digest drift on a target, scheduler pushes the
        image via `docker save | ssh docker load`. Requires target docker daemon access.
      - 'conda:/abs/path/to/env': before dispatch, scheduler incrementally rsyncs the
        local conda env to remote targets at the same absolute path. The cmd should use
        that env's absolute python path.
      - 'auto': probes target docker, falls back to 'none' if unavailable. Provide `image`
        param to enable the docker fallback path.

    Returns: {ok, exit_code, stdout, stderr}. On success stdout has "submitted tXXXX".
    """
    args = [
        "submit",
        "--description", description,
        "--cmd", cmd,
        "--cwd", cwd,
        "--signature", signature,
        "--priority", priority,
    ]
    # Explicit-zero check: vram_mb=0 means "CPU-only task" (legitimate); only skip when None.
    # Was `if vram_mb:` (treating 0 as missing) → CPU-only tasks silently became default-VRAM
    # GPU tasks. Codex review caught this.
    if vram_mb is not None:    args += ["--vram", str(vram_mb)]
    if ram_mb is not None:     args += ["--ram-mb", str(ram_mb)]
    if cpu_cores is not None:  args += ["--cpu", str(cpu_cores)]
    if require_node:   args += ["--require-node", require_node]
    if preferred_node: args += ["--preferred-node", preferred_node]
    if allowed_nodes:
        for node_name in allowed_nodes:
            args += ["--allowed-node", str(node_name)]
    if ckpt_dir:       args += ["--ckpt-dir", ckpt_dir]
    if resume_flag:    args += [f"--resume-flag={resume_flag}"]
    if result_dir:     args += ["--result-dir", result_dir]
    if local_result_dir: args += ["--local-result-dir", local_result_dir]
    if wait_for_files:
        for path in wait_for_files:
            args += ["--wait-for-file", str(path)]
    if test_log:      args += ["--test-log", test_log]
    if test_peak_vram_mb is not None: args += ["--test-peak-vram-mb", str(test_peak_vram_mb)]
    if test_peak_ram_mb is not None:  args += ["--test-peak-ram-mb", str(test_peak_ram_mb)]
    if test_cpu is not None:          args += ["--test-cpu", str(test_cpu)]
    if progress_glob:                 args += ["--progress-glob", progress_glob]
    if progress_jsonl:                args += ["--progress-jsonl", progress_jsonl]
    if progress_total is not None:    args += ["--progress-total", str(progress_total)]
    if extra_env:
        args += ["--env"] + [f"{k}={v}" for k, v in extra_env.items()]
    if allow_cpu_training:
        args += ["--allow-cpu-training"]
        if cpu_training_justification:
            args += ["--cpu-training-justification", cpu_training_justification]
    if allow_no_resume:        args += ["--allow-no-resume"]
    if allow_no_ckpt:          args += ["--allow-no-ckpt"]
    if allow_shared_ckpt_dir:  args += ["--allow-shared-ckpt-dir"]
    if allow_remote_large_data: args += ["--allow-remote-large-data"]
    if stage_excludes:
        for path in stage_excludes:
            args += ["--stage-exclude", str(path)]
    if reroute_on_node_down:
        args += ["--reroute-on-node-down"]
    if node_down_requeue_s is not None:
        args += ["--node-down-requeue-s", str(node_down_requeue_s)]
    if env_spec and env_spec != "none":
        args += ["--env-spec", env_spec]
    if image:
        args += ["--image", image]
    return _run(args)


@mcp.tool()
def cpu_plan(
    items: int,
    item_multiplier: int = 1,
    nodes: Optional[str] = None,
    use_total_cores: bool = False,
) -> dict:
    """Plan a CPU-heavy batch across CPU-labor nodes without submitting it.

    `items` is the logical item count, such as checkpoint count. Use
    `item_multiplier` when each logical item expands into multiple independent work
    items. For checkpoint eval with 39 checkpoints and 10 episodes each, pass
    items=39 and item_multiplier=10; scheduler plans 390 work items.
    """
    args = [
        "cpu-plan",
        "--items", str(items),
        "--item-multiplier", str(item_multiplier),
        "--json",
    ]
    if nodes:
        args += ["--nodes", nodes]
    if use_total_cores:
        args += ["--use-total-cores"]
    return _run(args, timeout=120)


@mcp.tool()
def submit_cpu_batch(
    description: str,
    cmd_template: str,
    cwd: str,
    signature: str,
    items: int,
    item_multiplier: int = 1,
    nodes: Optional[str] = None,
    use_total_cores: bool = False,
    ram_mb: Optional[int] = None,
    priority: str = "normal",
    project: Optional[str] = None,
    extra_env: Optional[dict[str, str]] = None,
    result_dir_template: Optional[str] = None,
    local_result_dir_template: Optional[str] = None,
    wait_for_file_templates: Optional[list[str]] = None,
    allow_env_only_shard: bool = False,
    allow_cpu_training: bool = False,
    cpu_training_justification: Optional[str] = None,
    allow_no_ckpt: bool = False,
    allow_no_resume: bool = False,
    allow_shared_result_dir: bool = False,
    allow_remote_large_data: bool = False,
    allow_duplicate: bool = False,
    stage_excludes: Optional[list[str]] = None,
    node_down_requeue_s: Optional[int] = None,
    env_spec: str = "none",
    image: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """Split a CPU-heavy batch across CPU nodes and submit one shard per node.

    This wraps scheduler.py `submit-cpu-batch`. Use placeholders like {start}, {end},
    {items}, {total_items}, {logical_items}, {item_multiplier}, {workers}, {node},
    {shard_index}, and {num_shards} in templates. For ckpt eval, prefer
    item_multiplier=episodes_per_ckpt so worker count is based on ckpt*episode work
    items rather than checkpoint count alone.
    """
    args = [
        "submit-cpu-batch",
        "--description", description,
        "--cmd-template", cmd_template,
        "--cwd", cwd,
        "--signature", signature,
        "--items", str(items),
        "--item-multiplier", str(item_multiplier),
        "--priority", priority,
    ]
    if nodes:
        args += ["--nodes", nodes]
    if use_total_cores:
        args += ["--use-total-cores"]
    if ram_mb is not None:
        args += ["--ram-mb", str(ram_mb)]
    if project:
        args += ["--project", project]
    if extra_env:
        args += ["--env"] + [f"{k}={v}" for k, v in extra_env.items()]
    if result_dir_template:
        args += ["--result-dir-template", result_dir_template]
    if local_result_dir_template:
        args += ["--local-result-dir-template", local_result_dir_template]
    if wait_for_file_templates:
        for path in wait_for_file_templates:
            args += ["--wait-for-file-template", str(path)]
    if allow_env_only_shard:
        args += ["--allow-env-only-shard"]
    if allow_cpu_training:
        args += ["--allow-cpu-training"]
        if cpu_training_justification:
            args += ["--cpu-training-justification", cpu_training_justification]
    if allow_no_ckpt:
        args += ["--allow-no-ckpt"]
    if allow_no_resume:
        args += ["--allow-no-resume"]
    if allow_shared_result_dir:
        args += ["--allow-shared-result-dir"]
    if allow_remote_large_data:
        args += ["--allow-remote-large-data"]
    if allow_duplicate:
        args += ["--allow-duplicate"]
    if stage_excludes:
        for path in stage_excludes:
            args += ["--stage-exclude", str(path)]
    if node_down_requeue_s is not None:
        args += ["--node-down-requeue-s", str(node_down_requeue_s)]
    if env_spec and env_spec != "none":
        args += ["--env-spec", env_spec]
    if image:
        args += ["--image", image]
    if dry_run:
        args += ["--dry-run", "--json"]
    return _run(args, timeout=180)


@mcp.tool()
def dispatch() -> dict:
    """Trigger one dispatch cycle: probe nodes, evict at thresholds, launch what fits.

    Use after `submit_task` to wake the scheduler immediately (otherwise the watcher polls
    every 60s). Also useful when user says "rebalance" or "派活" — replays placement.
    """
    return _run(["dispatch"], timeout=120)


@mcp.tool()
def status() -> dict:
    """Get scheduler status: per-node resources (CPU/RAM/GPU mem+util) + per-task state.

    Use when user asks "GPU/CPU/RAM 还空吗", "现在跑啥呢", "节点状态", "任务到哪了".
    Returns text-formatted overview; parse stdout for structured info.
    """
    return _run(["status"])


@mcp.tool()
def doctor(fix: bool = False, project: Optional[str] = None) -> dict:
    """Audit active queue invariants and optionally apply safe queued-task repairs.

    Use before or after scheduler writes when user asks why tasks launched out of order,
    eval ran before train, SimpleSAC data was sent remote, or completed results seem
    invisible. With fix=False this is read-only. With fix=True it only edits queued
    records: add wait_for_files to evals, force known large SimpleSAC data local,
    promote producer trains to high priority when queued evals depend on their
    ckpt, and clear stale live ETA/progress inherited by queued retries.
    Running tasks are never modified; they are reported for manual decision.
    """
    args = ["doctor", "--json"]
    if fix:
        args.append("--fix")
    if project:
        args += ["--project", project]
    return _run(args)


@mcp.tool()
def show_task(task_id: str) -> dict:
    """Show full details of a single task (cmd, signature, state, peak vram/ram, log path).

    Use when user asks "看看 tXXXX" or wants to debug a specific task.
    """
    return _run(["show", task_id])


@mcp.tool()
def cancel_task(task_id: str, force: bool = False) -> dict:
    """Cancel a queued task or kill a running task.

    For a queued task: instant cancel, no force needed.
    For a running task: pass force=True to send SIGKILL. **Confirm with user first** —
    SIGKILL discards in-memory progress; only ckpt-saved state survives.

    Resumable-task safety rule: never force-kill a task with usable ckpt without explicit
    user approval. The user has memorialized this as a hard constraint.
    """
    args = ["cancel", task_id]
    if force: args.append("--force")
    return _run(args)


@mcp.tool()
def cancel_tasks(
    task_ids: Optional[list[str]] = None,
    project: Optional[str] = None,
    signature: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict:
    """Cancel many scheduler tasks in one batch transaction.

    `task_ids` accepts explicit IDs and range tokens such as `t21001-t21080`.
    `project` and `signature` are glob selectors. Selector-only calls are previewed when
    dry_run=True; mutating selector calls receive the required confirmation flag.
    If any selected task is running, force=True is required and must be explicitly
    approved by the user first.
    """
    args = ["cancel-batch", *(task_ids or [])]
    if project:
        args += ["--project", project]
    if signature:
        args += ["--signature", signature]
    if force:
        args.append("--force")
    if dry_run:
        args.append("--dry-run")
    elif (project or signature) and not task_ids:
        args.append("--confirm")
    return _run(args, timeout=300)


@mcp.tool()
def history(signature: Optional[str] = None) -> dict:
    """Get resource peak history per signature (peak_vram_mb, peak_ram_mb, n_runs).

    Pass `signature` to filter to one. Useful before submitting a new task with a known
    signature: peek history to size vram/ram correctly without manual estimation.
    """
    args = ["history"]
    if signature: args += ["--signature", signature]
    return _run(args)


@mcp.tool()
def queue_dump(filter_status: Optional[str] = None) -> dict:
    """Dump the raw queue.json. Optional filter_status: 'queued','running','done','failed','cancelled'.

    Returns parsed JSON of matching task records. Use for programmatic analysis when the
    `status` formatted output isn't enough (e.g. "list all failed offline-sumo tasks in
    last hour", "find tasks with >50h lifetime").
    """
    try:
        data = json.loads(QUEUE.read_text())
    except Exception as e:
        return {"ok": False, "stderr": f"could not read queue.json: {e}", "tasks": []}
    tasks = data.get("tasks", [])
    if filter_status:
        tasks = [t for t in tasks if t.get("status") == filter_status]
    return {"ok": True, "tasks": tasks, "count": len(tasks)}


@mcp.tool()
def task_log(task_id: str, tail_lines: int = 50) -> dict:
    """Read the last N lines of a task's stdout/stderr log.

    Uses scheduler.py's own task-log command so MCP sees the same hot-queue/archive
    lookup and node routing as the CLI.
    """
    lines = max(1, int(tail_lines))
    result = _run(["task-log", task_id, "-n", str(lines), "--json"], timeout=45)
    if not result.get("stdout"):
        return result
    try:
        payload = json.loads(result["stdout"])
    except Exception as e:
        result["ok"] = False
        result["stderr"] = f"task-log returned non-json output: {e}; stderr={result.get('stderr', '')}"
        return result
    if result.get("stderr") and not payload.get("stderr"):
        payload["stderr"] = result["stderr"]
    return payload


if __name__ == "__main__":
    mcp.run()

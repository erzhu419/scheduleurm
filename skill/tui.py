"""Interactive TUI for `scheduler status` — sortable table, filter, auto-refresh.
Run via `python ~/.claude/skills/scheduler/scheduler.py tui`.

Node telemetry is read from the watcher's atomic probe cache first.  If that
cache is unavailable, at most one live probe runs in the background; slow SSH
timeouts never blank or block the UI.  Sort/filter operate on the cached
snapshot — instant response.

Keys:
  r / q / a    → filter to running / queued / all active
  f            → focus filter input (substring match against id/project/location/owner/sig/desc)
  1..9         → sort by column (id / status / node / project / owner / runtime / vram / ram / eta)
  R            → reverse sort direction
  p / P        → bump task priority up / down (only for queued tasks)
  l            → show current row's task-log tail
  n / b        → full node details / toggle the Codex sidebar
  c            → copy current row's task id to clipboard (paste e.g. into `cancel`/`show`)
  ctrl+r       → force refresh now
  ctrl+c       → quit
You can also CLICK a column header to sort by it (click again = reverse).
Drag a column header to reorder columns; drag the visible │ separator to resize it.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock

try:
    from textual import work
    from rich.cells import cell_len, set_cell_size
    from rich.text import Text
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Container, Horizontal, Vertical
    from textual.reactive import reactive
    from textual.screen import ModalScreen
    from textual.widgets import DataTable, Footer, Header, Input, Static
    from textual.widgets import TextArea
    from textual.worker import Worker, WorkerState
except ImportError:
    sys.exit("textual not installed. Run: pip install --user textual")

sys.path.insert(0, str(Path(__file__).parent))
import scheduler as sch  # noqa: E402
try:
    import tui_codex_panel as codex_panel  # noqa: E402
except Exception:
    codex_panel = None
from scheduler_probe.processes import DEFAULT_PROBE_UNKNOWN_WARN_S, external_display_tasks  # noqa: E402
from scheduler_node.reporting import display_gpus, gpu_monitor_label, gpu_util_text  # noqa: E402
from scheduler_watch.watcher_state import pid_cmdline_is_watcher  # noqa: E402

_SCHED_SOURCE = Path(getattr(sch, "__file__", Path(__file__).with_name("scheduler.py"))).resolve()
_TUI_SOURCE = Path(__file__).resolve()
_OWNER_SOURCE = Path(sch._format_task_owner.__code__.co_filename).resolve()
_PROCESS_SOURCE = Path(external_display_tasks.__code__.co_filename).resolve()
_DISPLAY_READER_SOURCE = _TUI_SOURCE.with_name("scheduler_tui_snapshot.py")
_CODEX_PANEL_SOURCE = _TUI_SOURCE.with_name("tui_codex_panel.py")
_NODE_INVENTORY_MODULE = sys.modules.get("scheduler_node.inventory")
_NODE_INVENTORY_SOURCE = Path(
    getattr(_NODE_INVENTORY_MODULE, "__file__", _SCHED_SOURCE)
).resolve()
_SOURCE_MTIMES = {}
_DISPLAY_FILE_CACHE = {}
_DISPLAY_CACHE_LOCK = Lock()
PROBE_UNKNOWN_WARN_S = max(0, int(os.environ.get(
    "SCHEDULEURM_TUI_PROBE_UNKNOWN_WARN_S", str(DEFAULT_PROBE_UNKNOWN_WARN_S),
)))
TERMINAL_TASK_STATUSES = frozenset({"done", "failed", "cancelled"})
for _src in (_SCHED_SOURCE, _TUI_SOURCE, _NODE_INVENTORY_SOURCE, _OWNER_SOURCE,
             _PROCESS_SOURCE, _DISPLAY_READER_SOURCE, _CODEX_PANEL_SOURCE):
    try:
        _SOURCE_MTIMES[_src] = _src.stat().st_mtime_ns
    except OSError:
        _SOURCE_MTIMES[_src] = 0


def _scheduler_source_changed() -> bool:
    for src, old_mtime in _SOURCE_MTIMES.items():
        try:
            if src.stat().st_mtime_ns != old_mtime:
                return True
        except OSError:
            return True
    return False


def _fmt_min(secs):
    if secs is None or secs < 0: return "-"
    if secs < 60: return f"{int(secs)}s"
    if secs < 3600: return f"{secs/60:.1f}m"
    return f"{secs/3600:.1f}h"


def _task_ram_mb(task):
    if task.get("status") == "running":
        return int(task.get("current_ram_mb") or 0)
    if task.get("status") in TERMINAL_TASK_STATUSES:
        return int(task.get("peak_ram_mb") or 0)
    return int(task.get("ram_mb") or 0)


def _format_task_ram(task):
    value = _task_ram_mb(task)
    if task.get("status") == "running":
        measured = task.get("current_ram_measurement")
        if not value and not measured:
            return "?"
        return sch._format_mem_gb(value, approx=measured == "rss")
    return sch._format_mem_gb(value, approx=task.get("status") not in TERMINAL_TASK_STATUSES) if value else "-"


def _probe_unknown_age(task, now=None):
    if not task or not task.get("probe_unknown_since"):
        return None
    now = now or time.time()
    try:
        return max(0, now - float(task.get("probe_unknown_since") or 0))
    except Exception:
        return None


def _display_status(task, now=None):
    status = task.get("status") or "-"
    age = _probe_unknown_age(task, now)
    if status == "running" and age is not None and age >= PROBE_UNKNOWN_WARN_S:
        return "running?"
    return status


def _display_node(task, now=None):
    node = sch._format_task_location(task)
    if len(task.get("gpu_indices") or []) > 1:
        node = f"{task['node']}:GPU" + ",".join(str(idx) for idx in task["gpu_indices"])
    age = _probe_unknown_age(task, now)
    if age is not None and age >= PROBE_UNKNOWN_WARN_S:
        return f"{node} probe?{_fmt_min(age)}"
    return node


def _int_or_default(value, default=-1):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _fmt_eta(t, hist):
    if t.get("status") in TERMINAL_TASK_STATUSES:
        return "-"
    if t.get("observed_only"):
        eta = _int_or_default(t.get("eta_seconds"), 0)
        current = _int_or_default(t.get("runtime_current_unit"), 0)
        total = _int_or_default(t.get("runtime_total_units"), 0)
        progress = f" {current}/{total}" if current > 0 and total >= current else ""
        if eta > 0:
            tag = sch._eta_source_tag(t.get("eta_source")) if hasattr(sch, "_eta_source_tag") else "live"
            return f"~{_fmt_min(eta)} {tag}{progress}"
        if t.get("status") == "running" and total > 0 and current >= total:
            return "finishing live"
        if progress and "(sampling rate)" in str(t.get("last_progress_line") or ""):
            return f"? live{progress}"
        return "-"
    eta = _int_or_default(t.get("eta_seconds"), 0)
    source = sch._eta_source_base(t.get("eta_source"))
    tag = sch._eta_source_tag(t.get("eta_source")) if hasattr(sch, "_eta_source_tag") else "est"
    current = _int_or_default(t.get("runtime_current_unit"), 0)
    total = _int_or_default(t.get("runtime_total_units"), 0)
    progress = f" {current}/{total}" if current > 0 and total >= current else ""
    if eta > 0:
        if source in ("runtime_history_overrun", "duration_ewma_overrun"):
            if progress and "(sampling rate)" in str(t.get("last_progress_line") or ""):
                return f"? live{progress}"
            return "? hist"
        return f"~{_fmt_min(eta)} {tag}{progress}"
    if t.get("status") == "running" and total > 0 and current >= total:
        return "finishing live"
    sig = t.get("signature") or ""
    h = hist.get(sig, {})
    if isinstance(h, int): h = {"vram_mb": h}
    expected = h.get("dur_s_ewma", 0)
    if t.get("status") == "running":
        if not t.get("started_at"): return "-"
        elapsed = time.time() - t["started_at"]
        # Auto-adopted: started_at = adopt time (not real launch), and historical EWMA was
        # itself measured across adopt cycles — both numbers are structurally lower than
        # truth. Pretending to predict ETA here would be misleading; just show elapsed-since-adopt
        # with a ? marker so the user knows total duration is unknown.
        if t.get("auto_adopted"):
            return f"{_fmt_min(elapsed)}+ ?"
        if not expected:
            return f"{_fmt_min(elapsed)}+{progress}"
        if elapsed >= expected:
            # Ran past the EWMA prediction. Showing "~0s (100%)" was misleading — the run is
            # not 100% done, the prediction was wrong. Surface the overrun instead so user can
            # tell at a glance "this is way past what history said".
            over = elapsed - expected
            return f"+{_fmt_min(over)} over"
        remaining = expected - elapsed
        pct = int(elapsed / expected * 100)
        return f"~{_fmt_min(remaining)} ({pct}%)"
    if t.get("status") == "queued":
        return f"~{_fmt_min(expected)}" if expected else "?"
    if t.get("started_at") and t.get("finished_at"):
        return _fmt_min(t["finished_at"] - t["started_at"])
    return "-"


_NODE_SUMMARY_HIDDEN_NAMES = {"login_hpc"}


def _node_display_name(n):
    name = str(n.get("name") or "")
    return "node007" if name == "node007-direct" else name


def _node_summary_visible(n):
    return str(n.get("name") or "") not in _NODE_SUMMARY_HIDDEN_NAMES


def _node_sort_key(n):
    name = str(n.get("name") or "")
    gpu_order = {
        "local": 0,
        "gpu_a": 1,
        "gpu_b": 2,
        "cpu_a": 3,
        "node007": 4,
    }
    cpu_order = {
        "windows_a": 0,
        "windows_b": 1,
        "node001": 10,
        "node002": 11,
        "node003": 12,
        "node004": 13,
        "node005": 14,
        "node006": 15,
    }
    if name in gpu_order:
        return (0, gpu_order[name], _node_display_name(n))
    if name in cpu_order:
        return (1, cpu_order[name], _node_display_name(n))
    if n.get("gpus"):
        return (0, 50, _node_display_name(n))
    if name.startswith("node"):
        return (1, 50, _node_display_name(n))
    return (8, 0, _node_display_name(n))


def _node_tail_summary(n):
    reservation_s = ""
    if n.get("measurement_reservation_active"):
        reservation = n.get("measurement_reservation") or {}
        purpose = str(reservation.get("purpose") or "calibration")
        reservation_s = f"MEASUREMENT-RESERVED({purpose})"
    load = n.get("observed_loadavg", n.get("loadavg"))
    load_s = f"load={load:.1f}" if isinstance(load, (int, float)) else ""
    host_cpu = n.get("host_cpu_load_pct")
    if host_cpu is not None:
        wsl_load = n.get("wsl_loadavg")
        if isinstance(wsl_load, (int, float)):
            load_s = f"wsl_load={wsl_load:.1f},host_cpu={int(host_cpu)}%"
        else:
            load_s = f"host_cpu={int(host_cpu)}%"
    if n.get("probe_fallback"):
        load_s = (load_s + "," if load_s else "") + str(n.get("probe_fallback"))
    ram_s = sch._format_node_ram_summary(n)
    total_cpu = n.get("total_cpu", "?")
    observed_free = n.get("observed_free_cpu")
    slot_free = n.get("cpu_slot_free", n.get("free_cpu"))
    guard_free = n.get("cpu_hard_free")
    startup_reserved = n.get("cpu_hard_reserved")
    lease_s = ""
    if n.get("os") == "windows" and "windows_host_cpu_pct" in n:
        pct = n.get("windows_host_cpu_pct")
        load_s = f"host_cpu={pct}%" if pct is not None else "host_cpu=?"
        cpu_s = f"queue_free={n.get('free_cpu','?')}/{total_cpu}"
    elif n.get("slurm_lease_active"):
        # free_cpu counts lease slots subject to a shared QoS limit. Slurm's
        # idle count is instead the unallocated logical CPUs on this host.
        idle = _int_or_default(n.get("slurm_idle_cpus"))
        total = _int_or_default(n.get("slurm_total_cpus"))
        cpu_s = f"Slurm idle={idle}/{total} logical CPUs" if 0 <= idle <= total and total > 0 else "Slurm idle=?"
        gpu_tot = _int_or_default(n.get("slurm_total_gpus"), 0)
        if gpu_tot > 0:
            gpu_idle = _int_or_default(n.get("slurm_idle_gpus"), 0)
            cpu_s += f"  gpu={gpu_idle}/{gpu_tot}"
        l_cnt = int(n.get("slurm_lease_count") or 0)
        lease_s = f"lease={l_cnt}"
        if l_cnt > 0:
            l_used = int(n.get("slurm_lease_slots_used") or 0)
            l_tot = int(n.get("slurm_lease_slots_total") or 0)
            lease_s += f"({l_used}/{l_tot})"
        qos = str(n.get("slurm_qos") or "")
        q_max = int(n.get("slurm_qos_max_total_cpus") or 0)
        if qos or q_max > 0:
            lease_s += f"  qos={qos or '?'}"
            if q_max > 0:
                q_used = int(n.get("slurm_qos_cpus_used") or 0)
                lease_s += f":{q_used}/{q_max}"
    elif observed_free is not None:
        controls = []
        if slot_free is not None and slot_free != observed_free:
            controls.append(f"slot={slot_free}")
        if guard_free is not None and guard_free != observed_free:
            controls.append(f"guard={guard_free}")
        if startup_reserved:
            controls.append(f"startup={startup_reserved}")
        control_s = f"({','.join(controls)})" if controls else ""
        cpu_s = f"cpu={observed_free}/{total_cpu} live{control_s}"
    else:
        cpu_s = f"cpu={n.get('free_cpu','?')}/{total_cpu}"
    claim_s = sch._format_node_claim_summary(n)
    claim_s = claim_s.strip() if claim_s else ""
    return "  ".join(
        s for s in (reservation_s, cpu_s, lease_s, load_s, ram_s, claim_s) if s
    )


def _display_gpus_for_node(n):
    """Return (gpus, any_monitor_only, schedulable_indices) for display rows.

    Preserves full physical GPU telemetry (e.g. all 4 cards on a Slurm GPU node)
    even when Slurm only exposes a subset of cards as dispatchable in ``gpus``.
    """
    sched_idxs = {_int_or_default(g.get("idx"), -1) for g in n.get("gpus") or []}
    cards = display_gpus(n)
    any_monitor = any(_int_or_default(g.get("idx"), -1) not in sched_idxs for g in cards)
    return cards, any_monitor, sched_idxs


def _node_summary_line(nodes):
    if not nodes:
        return "(no nodes configured)" if not _configured_probe_names() else "(probe pending...)"
    ordered = sorted((n for n in nodes if _node_summary_visible(n)), key=_node_sort_key)
    if not ordered:
        return "(no visible nodes)"
    name_w = max(11, *(len(_node_display_name(n)) for n in ordered))
    has_avg = any((n.get("process_snapshot") or {}).get("gpu_util_10s") for n in ordered)
    avg_label = "  10s avg" if has_avg else ""
    lines = [
        f"{'node':<{name_w}} {'gpu':<5} {'used/total':>13} {'free':>9} {'mem':>5} {'util':>9}{avg_label}  resources"
    ]
    for n in ordered:
        name = _node_display_name(n) or "?"
        if not n.get("alive"):
            # Defense in depth: error strings often contain ssh argv like ['ssh', '-o', ...]
            # which Rich parses as markup tags. Strip brackets even though markup is disabled.
            err = (n.get("error", "?") or "?")[:72].replace("[", "(").replace("]", ")")
            state = "WAIT" if n.get("probe_pending") else "DOWN"
            lines.append(
                f"{name:<{name_w}} {state:<5} {'-':>13} {'-':>9} {'-':>5} {'-':>9}  {err}"
            )
            continue
        tail = _node_tail_summary(n)
        gpus, monitor_only, _sched_idxs = _display_gpus_for_node(n)
        if monitor_only:
            tail = f"GPU {gpu_monitor_label(n)}  {tail}"
        if not gpus:
            if n.get("gpu_probe_error"):
                lines.append(f"{name:<{name_w}} {'GPU!':<5} {'GPU probe failed':<39}  {tail}".rstrip())
            elif n.get("slurm_lease_active"):
                # Use the empty GPU columns for Slurm details beside the quota panel.
                lines.append(f"{name:<{name_w}} {'cpu':<5} {tail}")
            else:
                lines.append(
                    f"{name:<{name_w}} {'cpu':<5} {'-':>13} {'-':>9} {'-':>5} {'-':>9}  {tail}".rstrip()
                )
            continue

        for i, g in enumerate(gpus):
            used_mb = _int_or_default(g.get("used_mb"), 0)
            total_mb = _int_or_default(g.get("total_mb"), 0)
            free_mb = _int_or_default(g.get("free_mb"), 0)
            mem_pct = int(round(used_mb * 100 / max(total_mb, 1)))
            util = gpu_util_text(g, recent=False, compute=True)
            avg = ""
            if has_avg:
                avg = f"{gpu_util_text(g):>9}" if g.get("util_10s") is not None else f"{'--':>9}"
            line_name = name if i == 0 else ""
            line_tail = tail if i == 0 else ""
            if monitor_only and n.get("os") == "windows":
                model = str(g.get("name") or "").strip().removeprefix("NVIDIA ")
                if model:
                    line_tail = f"{model} {line_tail.replace('  ', ' ')}".rstrip()
            gpu_label = f"GPU{g.get('idx', '?')}"
            used_total = f"{sch._format_mem_gb(used_mb)}/{sch._format_mem_gb(total_mb)}"
            lines.append(
                f"{line_name:<{name_w}} {gpu_label:<5} "
                f"{used_total:>13} {sch._format_mem_gb(free_mb):>9} "
                f"{str(mem_pct) + '%':>5} {util:>9}{avg}  {line_tail}".rstrip()
            )
    return "\n".join(lines)


def _slurm_summary(node, *, idle_only=False):
    idle = _int_or_default(node.get("slurm_idle_cpus"))
    total = _int_or_default(node.get("slurm_total_cpus"))
    cpus = f"{idle}/{total}T" if 0 <= idle <= total and total else "?"
    parts = [f"Slurm idle {cpus}"]
    if node.get("slurm_total_gpus"):
        parts.append(f"GPU {node.get('slurm_idle_gpus', '?')}/{node['slurm_total_gpus']}")
    if idle_only:
        return "  ".join(parts)
    count = int(node.get("slurm_lease_count") or 0)
    lease = f"lease {count}"
    if count:
        lease += f"({node.get('slurm_lease_slots_used', 0)}/{node.get('slurm_lease_slots_total', 0)})"
    parts.append(lease)
    qos = node.get("slurm_qos") or ""
    if node.get("slurm_qos_max_total_cpus"):
        qos += f" {node.get('slurm_qos_cpus_used', 0)}/{node['slurm_qos_max_total_cpus']}"
    if qos:
        parts.append(qos)
    return "  ".join(parts)


def _gpu_slot(gpu=None, *, monitor=False, detailed=False, narrow=False):
    """Fixed-width GPU blocks. Put units on the header, once per column."""
    if gpu is None:
        if narrow:
            return "GPU freeGB util"
        return "GPU free/total GB util" if not detailed else "GPU     used  free/total   mem     util"
    index = str(gpu.get("idx", "?")) + ("*" if monitor else "")
    used = _int_or_default(gpu.get("used_mb"), 0)
    total = _int_or_default(gpu.get("total_mb"), 0)
    free = sch._format_mem_gb(gpu.get("free_mb")).removesuffix("GB")
    util = gpu_util_text(gpu, compute=detailed)
    if narrow:
        return f"{index:>3} {free:>6} {util:>4}"
    pair = f"{free}/{sch._format_mem_gb(total).removesuffix('GB')}"
    if detailed:
        mem = round(100 * used / max(1, total))
        return f"{index:>3}  {sch._format_mem_gb(used):>7} {pair:>11} {mem:>4}% {util:>8}"
    return f"{index:>3}  {pair:>11} {util:>5}"


def _node_overview(nodes, width, *, watcher="", stale=""):
    """Use the actual left pane width, including changes after a sidebar toggle."""
    ordered = sorted((n for n in nodes if _node_summary_visible(n)), key=_node_sort_key)
    rows = []

    def add(line, style=""):
        row = Text(line.replace("\n", " ").replace("\r", " "), style=style)
        row.truncate(max(1, width), overflow="ellipsis")
        rows.append(row)

    if watcher:
        add(watcher, "bold yellow")
    if not ordered:
        add(_node_summary_line(nodes))
        return Text("\n").join(rows)

    name_w = max(11, *(cell_len(_node_display_name(n)) for n in ordered))
    # Keep the age in the name column so crossing the stale threshold doesn't
    # shift the table down and back up on each cache refresh.
    title = f"node {stale}" if stale else "node"
    header = f"{set_cell_size(title, name_w)} {'CPU free':>8} {'load':>5} {'RAM free':>8}"
    room = width - len(header) - 3
    detailed = room >= 2 * len(_gpu_slot(detailed=True)) + 2
    narrow = room < 2 * len(_gpu_slot()) + 2
    fmt = dict(detailed=detailed, narrow=narrow)
    label = _gpu_slot(**fmt)
    per_line = max(1, min(4, (room + 2) // (len(label) + 2)))
    max_gpus = max(len(_display_gpus_for_node(n)[0]) for n in ordered)
    if max_gpus == 4 and per_line == 3:
        per_line = 2  # Balance a four-card host as 2 + 2, including the header.
    labels = "  ".join([label] * min(max_gpus, per_line))
    add(header + " │ " + (labels or "resources"), "bold cyan")
    if stale:
        rows[-1].stylize("bold yellow", 0, name_w)
    for n in ordered:
        name = set_cell_size(_node_display_name(n) or "?", name_w)
        if not n.get("alive"):
            status = "WAIT" if n.get("probe_pending") else "DOWN"
            add(f"{name} {status:>8}  {n.get('error') or '?'}", "yellow" if status == "WAIT" else "bold red")
            continue
        cpu = n.get("observed_free_cpu")
        if cpu is None or n.get("slurm_lease_active") or n.get("os") == "windows":
            cpu = n.get("free_cpu", "?")
        cpu_pair = f"{cpu}/{n.get('total_cpu', '?')}"
        load = n.get("observed_loadavg", n.get("loadavg"))
        load_s = f"{load:.1f}" if isinstance(load, (float, int)) else "-"
        if n.get("os") == "windows":
            pct = n.get("windows_host_cpu_pct")
            load_s = f"{pct}%" if pct is not None else "?"
        ram = sch._format_mem_gb(n["free_ram_mb"]) if n.get("free_ram_mb") is not None else "-"
        prefix = f"{name} {cpu_pair:>8} {load_s:>5} {ram:>8}"
        if n.get("measurement_reservation_active"):
            add(f"{name} RESERVED  {_node_tail_summary(n)}", "bold yellow")
            continue
        gpus, monitor, sched_idxs = _display_gpus_for_node(n)
        if not gpus and n.get("gpu_probe_error"):
            add(prefix + " │ GPU probe failed", "bold yellow")
            continue
        slurm = _slurm_summary(n, idle_only=bool(gpus)) if n.get("slurm_lease_active") else ""
        notes = []
        if n.get("host_cpu_load_pct") is not None:
            notes.append(f"host {int(n['host_cpu_load_pct'])}%")
        if monitor and n.get("os") == "windows":
            notes.append(str(gpus[0].get("name") or "").removeprefix("NVIDIA "))
        if monitor and len(gpus) <= per_line:
            notes.append(f"* {gpu_monitor_label(n)}")
        if n.get("active_claims"):
            notes.append(f"claims {len(n['active_claims'])}")
        # Keep Slurm's allocation counts out of continuation rows. The full
        # logical CPU/GPU breakdown is always available in the 'n' view.
        if slurm and len(gpus) <= per_line:
            notes.insert(0, slurm)
        slots = [
            _gpu_slot(
                g,
                monitor=(monitor and _int_or_default(g.get("idx"), -1) not in sched_idxs),
                **fmt,
            )
            for g in gpus
        ]
        if not slots:
            info = slurm or "  ".join(notes)
            add(prefix + (" │ " + info if info else ""))
            continue
        for offset in range(0, len(slots), per_line):
            left = prefix
            if offset:
                branch = "└─" if offset + per_line >= len(slots) else "├─"
                indices = ", ".join(str(g.get("idx", "?")) for g in gpus[offset:offset + per_line])
                label = f"  {branch} GPU {indices}"
                if offset == per_line and monitor:
                    label += f"   * {gpu_monitor_label(n)}"
                left = set_cell_size(label, len(header))
            line = left + " │ " + "  ".join(slots[offset:offset + per_line])
            if not offset:
                for note in notes:
                    if note and cell_len(line) + 2 + cell_len(note) <= width:
                        line += "  " + note
            add(line)
            if offset:
                rows[-1].stylize("dim cyan", 0, len(header))
    return Text("\n").join(rows)


class NodeSummary(Static):
    """Reflow just the host rows on resize, leaving the task cursor alone."""
    _snapshot = None

    def show_nodes(self, nodes, watcher, stale):
        self._snapshot = nodes, watcher, stale
        self._reflow()

    def on_resize(self):
        self._reflow()

    def _reflow(self):
        if self._snapshot and self.content_size.width:
            nodes, watcher, stale = self._snapshot
            text = _node_overview(nodes, self.content_size.width, watcher=watcher, stale=stale)
            if text != self.content:
                self.update(text)


def _watcher_status_line():
    watcher_state = Path(getattr(sch, "WATCHER_STATE", sch.STATE_DIR / ".watcher_state.json"))
    try:
        raw = json.loads(watcher_state.read_text())
    except FileNotFoundError:
        return "WATCHER DOWN: no watcher state; queue statuses may be stale"
    except Exception as e:
        return f"WATCHER UNKNOWN: cannot read watcher state ({str(e)[:80]})"
    if not isinstance(raw, dict):
        return "WATCHER UNKNOWN: invalid watcher state"
    pid = raw.get("pid")
    try:
        alive = sch._pid_alive_local(pid)
    except (TypeError, ValueError):
        alive = False
    if alive and pid_cmdline_is_watcher(pid) is False:
        alive = False
    if not alive:
        return f"WATCHER DOWN: pid={pid or '?'} is not alive; queue statuses may be stale"
    now = time.time()
    progress_ts = float(raw.get("last_progress_ts") or 0)
    last_update = max(
        progress_ts,
        float(raw.get("last_resource_log_ts") or 0),
        float(raw.get("last_heartbeat_ts") or 0),
        float(raw.get("started_at") or 0),
    )
    resource_interval = int(raw.get("resource_log_interval") or 0)
    stale_after = max(600, 2 * resource_interval + 120) if resource_interval else 900
    if last_update and now - last_update > stale_after:
        phase = str(raw.get("phase") or "unknown")
        return (
            f"WATCHER STALE: pid={pid}, phase={phase}, "
            f"last progress {_fmt_min(now - last_update)} ago"
        )
    return ""


COLUMNS = [
    ("id", "id", 6),
    ("status", "status", 9),
    ("node", "location", 24),
    ("project", "project", 12),
    ("owner", "owner", 14),
    ("priority", "prio", 6),
    ("runtime", "runtime", 9),
    ("vram", "vram", 10),
    ("ram", "ram", 10),
    ("eta", "eta", 14),
    ("desc", "description", 36),
]
COLUMN_BY_KEY = {key: (label, width) for key, label, width in COLUMNS}
DEFAULT_COLUMN_ORDER = [key for key, _, _ in COLUMNS]
DEFAULT_COLUMN_WIDTHS = {key: width for key, _, width in COLUMNS}
COLUMN_MIN_WIDTHS = {
    "id": 4,
    "status": 7,
    "node": 10,
    "project": 6,
    "owner": 8,
    "priority": 4,
    "runtime": 6,
    "vram": 6,
    "ram": 6,
    "eta": 7,
    "desc": 10,
}
COLUMN_MAX_WIDTHS = {
    "id": 14,
    "status": 14,
    "node": 60,
    "project": 60,
    "owner": 40,
    "priority": 10,
    "runtime": 14,
    "vram": 16,
    "ram": 16,
    "eta": 24,
    "desc": 100,
}
SORT_KEYS = ["id", "status", "node", "project", "owner", "priority", "runtime", "vram", "ram", "eta"]
TUI_LAYOUT_FILE = sch.STATE_DIR / "tui_layout.json"
HEADER_SEPARATOR = "│"
HEADER_RESIZE_GRAB_CELLS = 2
NODE_CACHE_FRESH_S = max(1, int(os.environ.get("SCHEDULEURM_TUI_NODE_CACHE_FRESH_S", "300")))
NODE_CACHE_FALLBACK_S = max(
    NODE_CACHE_FRESH_S,
    int(os.environ.get("SCHEDULEURM_TUI_NODE_CACHE_FALLBACK_S", "86400")),
)
TASK_LOG_TAIL_LINES = max(1, int(os.environ.get("SCHEDULEURM_TUI_TASK_LOG_LINES", "120")))


class TaskLogScreen(ModalScreen):
    CSS = """
    TaskLogScreen {
        align: center middle;
    }
    #task_log_dialog {
        width: 92%;
        height: 82%;
        border: solid $accent;
        background: $surface;
        padding: 1;
    }
    #task_log_title {
        height: 1;
        color: $accent;
        margin-bottom: 1;
    }
    #task_log_body {
        height: 1fr;
    }
    """
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("q", "close", "Close"),
    ]

    def __init__(self, title: str, body: str, *, soft_wrap: bool = False):
        super().__init__()
        self._title = title
        self._body = body
        self._soft_wrap = soft_wrap

    def compose(self) -> ComposeResult:
        yield Container(
            Static(self._title, id="task_log_title", markup=False),
            TextArea(
                self._body,
                read_only=True,
                show_line_numbers=False,
                soft_wrap=self._soft_wrap,
                id="task_log_body",
            ),
            id="task_log_dialog",
        )

    def action_close(self):
        self.dismiss()


def _read_task_log_payload(
    task_id: str,
    lines: int = TASK_LOG_TAIL_LINES,
    *,
    fallback_task: dict | None = None,
) -> dict:
    with sch.state_lock(shared=True, purpose="tui-task-log:snapshot"):
        task, source = sch._find_task_record(task_id, include_archive=True)
    if not task and isinstance(fallback_task, dict) and fallback_task.get("log_path") and fallback_task.get("node"):
        task = fallback_task
        source = "observed"
    if not task:
        return {
            "ok": False,
            "id": task_id,
            "status": "",
            "node": "",
            "log_path": "",
            "source": "",
            "text": f"task {task_id} not found in queue or archive",
        }
    ok, log_path, text = sch._tail_task_log(task, lines=lines)
    return {
        "ok": bool(ok),
        "id": task.get("id") or task_id,
        "status": task.get("status") or "",
        "node": task.get("node") or "",
        "log_path": log_path or task.get("log_path") or "",
        "source": source,
        "text": text if text else "(empty log)",
    }


def _clamp_column_width(key: str, width) -> int:
    try:
        value = int(width)
    except (TypeError, ValueError):
        value = DEFAULT_COLUMN_WIDTHS.get(key, 10)
    return max(COLUMN_MIN_WIDTHS.get(key, 4), min(COLUMN_MAX_WIDTHS.get(key, 80), value))


def _sanitize_column_order(order) -> list[str]:
    clean = []
    for key in order or []:
        key = str(key)
        if key in COLUMN_BY_KEY and key not in clean:
            clean.append(key)
    for key in DEFAULT_COLUMN_ORDER:
        if key not in clean:
            clean.append(key)
    return clean


def _load_tui_layout() -> tuple[list[str], dict[str, int]]:
    order = list(DEFAULT_COLUMN_ORDER)
    widths = dict(DEFAULT_COLUMN_WIDTHS)
    try:
        raw = json.loads(TUI_LAYOUT_FILE.read_text())
    except Exception:
        return order, widths
    if isinstance(raw, dict):
        order = _sanitize_column_order(raw.get("column_order"))
        raw_widths = raw.get("column_widths") or {}
        if isinstance(raw_widths, dict):
            for key in DEFAULT_COLUMN_ORDER:
                if key in raw_widths:
                    widths[key] = _clamp_column_width(key, raw_widths[key])
    return order, widths


def _save_tui_layout(order: list[str], widths: dict[str, int]) -> None:
    try:
        TUI_LAYOUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "column_order": _sanitize_column_order(order),
            "column_widths": {key: _clamp_column_width(key, widths.get(key)) for key in DEFAULT_COLUMN_ORDER},
        }
        tmp = TUI_LAYOUT_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
        os.replace(tmp, TUI_LAYOUT_FILE)
    except Exception:
        pass


def _header_label(label: str, width: int) -> Text:
    """Render a visible resize handle at each header's right edge."""
    content_width = max(1, int(width))
    if content_width == 1:
        return Text(HEADER_SEPARATOR, style="bright_black")
    visible = str(label)[:content_width - 1].ljust(content_width - 1)
    text = Text(visible)
    text.append(HEADER_SEPARATOR, style="bright_black")
    return text


class SchedulerDataTable(DataTable):
    def on_mouse_down(self, event) -> None:
        handler = getattr(self.app, "_handle_table_mouse_down", None)
        if handler and handler(self, event):
            event.prevent_default()
            event.stop()

    def on_mouse_move(self, event) -> None:
        handler = getattr(self.app, "_handle_table_mouse_move", None)
        if handler and handler(self, event):
            event.prevent_default()
            event.stop()

    def on_mouse_up(self, event) -> None:
        handler = getattr(self.app, "_handle_table_mouse_up", None)
        if handler and handler(self, event):
            event.prevent_default()
            event.stop()


def _configured_probe_names():
    return [
        str(name)
        for name, info in getattr(sch, "NODES", {}).items()
        if not (info or {}).get("monitor_only")
        and not (info or {}).get("retired")
    ]


def _node_probe_cache_snapshot(max_age_s: int):
    """Return a nonblocking, display-ready watcher telemetry snapshot."""
    expected = _configured_probe_names()
    try:
        cached = sch._load_node_probe_cache(max_age_s=max_age_s)
    except Exception:
        cached = {}

    nodes = []
    complete = True
    for name in expected:
        rec = cached.get(name) if isinstance(cached, dict) else None
        if isinstance(rec, dict):
            rec = dict(rec)
            # The watcher cache is the TUI's normal telemetry source, not an
            # exceptional fallback.  Snapshot age is rendered separately.
            rec.pop("probe_fallback", None)
            rec.pop("probe_cache_age_s", None)
            nodes.append(rec)
        else:
            complete = False
            nodes.append({
                "name": name,
                "alive": False,
                "probe_pending": True,
                "error": "waiting for first node probe",
            })

    ts = 0.0
    if cached:
        try:
            ts = Path(sch.NODE_PROBE_CACHE_FILE).stat().st_mtime
        except Exception:
            ages = [
                int(rec.get("probe_cache_age_s") or 0)
                for rec in cached.values()
                if isinstance(rec, dict)
            ]
            ts = time.time() - max(ages, default=0)
    return {
        "nodes": nodes,
        "ts": ts,
        "complete": complete,
        "source": "watcher-cache" if cached else "pending",
    }


def _read_active_display_state():
    result = subprocess.run(
        [sys.executable, str(_DISPLAY_READER_SOURCE), str(sch.QUEUE_FILE)],
        capture_output=True, text=True, check=True, timeout=60, cwd=Path.home(),
    )
    return json.loads(result.stdout)


def _load_display_state():
    """Read atomically-written display state without taking the scheduler lock."""
    def cached_load(path, loader, default):
        path = Path(path)
        previous = _DISPLAY_FILE_CACHE.get(path)
        try:
            st = path.stat()
            version = (st.st_mtime_ns, st.st_size)
            if previous and previous[0] == version:
                return previous[1]
            value = loader()
            _DISPLAY_FILE_CACHE[path] = (version, value)
            return value
        except Exception:
            return previous[1] if previous else default

    with _DISPLAY_CACHE_LOCK:
        return (
            cached_load(sch.QUEUE_FILE, _read_active_display_state, {"tasks": []}),
            cached_load(sch.VRAM_FILE, sch.load_history, {}),
        )


def _prepare_display_snapshot(snap):
    """Prepare process classification and search text once in the refresh worker."""
    active = [task for task in snap["state"].get("tasks", [])
              if task.get("status") in ("running", "launching", "queued")]
    tasks = active + external_display_tasks(
        {"tasks": active}, snap.get("nodes", []),
        is_control_process=sch._is_scheduler_control_process,
        probe_unknown_warn_s=PROBE_UNKNOWN_WARN_S,
    )
    search = {}
    for task in tasks:
        fields = [sch._format_task_location(task), _display_status(task), sch._format_task_owner(task)]
        fields.extend(str(task.get(key) or "") for key in (
            "id", "project", "node", "signature", "description", "origin", "submitted_by",
            "process_owner", "node_probe_state", "last_probe_unknown_reason", "last_status_sync_reason",
        ))
        search[task["id"]] = "\n".join(fields).lower()
    return {**snap, "display_tasks": tasks, "display_search": search}


def _safe_codex_snapshot():
    if codex_panel is None:
        return {"available": False, "accounts": []}
    try:
        return codex_panel.read_codex_panel_snapshot()
    except Exception as exc:
        return {"available": False, "reason": str(exc), "accounts": []}


class CodexOptionRow(Static):
    """Clickable single-line Codex gear selector row (AUTO or specific account)."""

    def __init__(self, option_alias, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.option_alias = option_alias

    def on_click(self, event) -> None:
        handler = getattr(self.app, "_on_codex_option_clicked", None)
        if handler:
            handler(self.option_alias)
            event.stop()


class CodexRefreshBadge(Static):
    """Clickable badge to trigger a non-blocking background Codex quota probe."""

    def on_click(self, event) -> None:
        handler = getattr(self.app, "action_refresh_codex_quotas", None)
        if handler:
            handler(silent=False)
            event.stop()


def _probe_snapshot():
    """Gather one node snapshot without ever making the TUI wait on a state lock.

    A healthy watcher already probes and persists every node, so consuming its
    cache avoids duplicate SSH storms.  A live probe is only a recovery path
    for a missing or old cache.  State/history are read after that potentially
    slow operation so its result cannot roll task rows back in time.
    """
    node_snap = _node_probe_cache_snapshot(NODE_CACHE_FRESH_S)
    if not node_snap["complete"]:
        try:
            live_nodes = sch.probe_all()
        except Exception:
            live_nodes = []
        if live_nodes:
            node_snap = {
                "nodes": live_nodes,
                "ts": time.time(),
                "complete": True,
                "source": "live-probe",
            }
        else:
            node_snap = _node_probe_cache_snapshot(NODE_CACHE_FALLBACK_S)

    state, hist = _load_display_state()
    try:
        sch._apply_cpu_slot_accounting_to_nodes(state, node_snap["nodes"])
    except Exception:
        pass
    return _prepare_display_snapshot({
        "state": state,
        "hist": hist,
        "nodes": node_snap["nodes"],
        "ts": node_snap["ts"],
        "node_source": node_snap["source"],
        "codex": _safe_codex_snapshot(),
    })


def _fast_snapshot():
    """Cheap first paint: tasks plus cached/placeholder nodes, with no SSH."""
    state, hist = _load_display_state()
    node_snap = _node_probe_cache_snapshot(NODE_CACHE_FALLBACK_S)
    try:
        sch._apply_cpu_slot_accounting_to_nodes(state, node_snap["nodes"])
    except Exception:
        pass
    return _prepare_display_snapshot({
        "state": state,
        "hist": hist,
        "nodes": node_snap["nodes"],
        "ts": node_snap["ts"],
        "node_source": node_snap["source"],
        "codex": _safe_codex_snapshot(),
    })


def _merge_fast_snapshot(previous: dict, fast: dict) -> dict:
    """Keep newer live telemetry when the watcher cache has not caught up yet."""
    previous = previous or {}
    previous_nodes = previous.get("nodes") or []
    fast_nodes = fast.get("nodes") or []
    previous_ts = float(previous.get("ts") or 0)
    fast_ts = float(fast.get("ts") or 0)
    if previous_nodes and (not fast_nodes or fast_ts < previous_ts):
        fast["nodes"] = previous_nodes
        fast["ts"] = previous_ts
        fast["node_source"] = previous.get("node_source", "live-probe")
        fast = _prepare_display_snapshot(fast)
    if "codex" not in fast and "codex" in previous:
        fast["codex"] = previous["codex"]
    return fast


class SchedulerTUI(App):
    CSS = """
    Screen { layout: vertical; }
    #top_bar { height: auto; max-height: 56vh; width: 100%; overflow: hidden auto; }
    #node_summary {
        width: 1fr; height: auto; min-height: 3; padding: 0 1;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    #codex_panel {
        width: 44;
        height: auto;
        padding: 0 1;
        border-left: solid $panel-lighten-1;
    }
    #codex_panel.hidden { display: none; }
    #codex_header_row { height: 1; width: 100%; }
    #codex_header { width: 1fr; height: 1; }
    #codex_refresh_btn { width: auto; height: 1; color: $text-muted; }
    #codex_refresh_btn:hover { color: $accent; background: $boost; }
    #codex_options { height: auto; width: 100%; }
    .codex_row { height: 1; width: 100%; }
    .codex_row:hover { background: $boost; }
    .codex_row.selected { background: $primary-darken-2; }
    #codex_footer { height: 2; width: 100%; color: $text-muted; }
    #filter_input { display: none; height: 3; }
    #filter_input.visible { display: block; }
    DataTable { height: 1fr; }
    """
    BINDINGS = [
        Binding("r", "set_filter('running')", "Running"),
        Binding("q", "set_filter('queued')", "Queued"),
        Binding("a", "set_filter('all')", "All"),
        Binding("f", "toggle_filter", "Filter"),
        Binding("n", "node_details", "Nodes"),
        Binding("b", "toggle_sidebar", "Sidebar"),
        Binding("1", "sort_by('id')", ""),
        Binding("2", "sort_by('status')", ""),
        Binding("3", "sort_by('node')", ""),
        Binding("4", "sort_by('project')", ""),
        Binding("5", "sort_by('owner')", ""),
        Binding("6", "sort_by('runtime')", ""),
        Binding("7", "sort_by('vram')", ""),
        Binding("8", "sort_by('ram')", ""),
        Binding("9", "sort_by('eta')", ""),
        Binding("R", "reverse_sort", "Reverse"),
        Binding("p", "bump_priority(1)", "↑prio"),
        Binding("P", "bump_priority(-1)", "↓prio"),
        Binding("l", "view_log", "Log"),
        Binding("c", "copy_id", "Copy ID"),
        Binding("g", "cycle_codex_gear", "Codex档"),
        Binding("G", "codex_auto", "自动档"),
        Binding("ctrl+r", "refresh_now", "Refresh"),
        Binding("escape", "close_filter", "", show=False),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    state_filter = reactive("all")
    sort_key = reactive("id")
    sort_reverse = reactive(False)
    text_filter = reactive("")

    def __init__(self):
        super().__init__()
        self._snap = {"state": {"tasks": []}, "hist": {}, "nodes": [], "ts": 0}
        self._probing = False
        self._fast_refreshing = False
        self._rendered_rows = {}
        self._sidebar_override = None
        self._codex_option_keys = []
        self._codex_row_widgets = {}
        self._codex_last_known = {}
        self._codex_selection_revision = 0
        self._codex_switching = False
        self._codex_target = None
        self._codex_refreshing = False
        self._codex_last_auto_probe_at = 0.0
        self.column_order, self.column_widths = _load_tui_layout()
        self._table_layout_sig = None
        self._column_drag = None
        self._suppress_header_sort_until = 0.0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        # markup=False: node_summary contains literal text only (no [bold] etc) and probe error
        # strings can include `[` `]` (e.g. ssh argv `['ssh', '-o', 'BatchMode=yes']`) which Rich
        # would otherwise parse as malformed markup and raise "Expected markup value".
        with Horizontal(id="top_bar"):
            summary = NodeSummary("(loading...)", id="node_summary", markup=False)
            summary.tooltip = "n  Node details   ·   * Monitor only   ·   T  Logical CPUs"
            yield summary
            with Vertical(id="codex_panel", classes="hidden"):
                with Horizontal(id="codex_header_row"):
                    yield Static("Codex 路由", id="codex_header")
                    yield CodexRefreshBadge("[↻]", id="codex_refresh_btn")
                yield Vertical(id="codex_options")
                yield Static("", id="codex_footer")
        yield Input(
            placeholder="filter (id/project/location/owner/sig/desc) — Enter to apply, Esc to close",
            id="filter_input",
            disabled=True,
        )
        yield SchedulerDataTable(id="task_table", zebra_stripes=True, cursor_type="row")
        yield Footer()

    def on_mount(self):
        table = self.query_one(DataTable)
        table.show_row_labels = False
        self._apply_table_columns(table)
        table.focus()
        # Initial probe + render. Subsequent probes via interval timer.
        # We render only on probe-complete or user action — periodic rendering caused
        # cursor/scroll to snap back to top mid-scroll. Runtime/eta numbers therefore
        # update only every 5s, but the table stays scroll-able.
        self._refresh_fast_state(start_probe=True)
        self.set_interval(5.0, self._kick_probe)

    def _layout_signature(self):
        return (
            tuple(self.column_order),
            tuple((key, self.column_widths.get(key)) for key in DEFAULT_COLUMN_ORDER),
        )

    def _apply_table_columns(self, table: DataTable):
        table.clear(columns=True)
        table.show_row_labels = False
        for key in self.column_order:
            label, default_width = COLUMN_BY_KEY[key]
            width = _clamp_column_width(key, self.column_widths.get(key, default_width))
            self.column_widths[key] = width
            table.add_column(_header_label(label, width), key=key, width=width)
        self._table_layout_sig = self._layout_signature()

    def _table_header_virtual_x(self, table: DataTable, event, *, require_header: bool = True):
        if require_header and int(event.y) >= int(getattr(table, "header_height", 1) or 1):
            return None
        scroll_x = int(getattr(table, "scroll_x", 0) or 0)
        row_label_width = int(getattr(table, "_row_label_column_width", 0) or 0)
        virtual_x = int(event.x) + scroll_x - row_label_width
        if virtual_x < 0:
            return None
        return virtual_x

    def _table_header_boundary_hit(self, table: DataTable, event):
        virtual_x = self._table_header_virtual_x(table, event)
        if virtual_x is None:
            return None
        left = 0
        prev = None
        for column in table.ordered_columns:
            key = str(column.key.value)
            width = int(column.get_render_width(table))
            right = left + width
            if prev and abs(virtual_x - left) <= HEADER_RESIZE_GRAB_CELLS:
                return {
                    "key": prev["key"], "left": prev["left"], "right": prev["right"],
                    "width": prev["width"], "virtual_x": virtual_x,
                }
            if abs(virtual_x - right) <= HEADER_RESIZE_GRAB_CELLS:
                return {"key": key, "left": left, "right": right, "width": width, "virtual_x": virtual_x}
            prev = {"key": key, "left": left, "right": right, "width": width}
            left = right
        return None

    def _table_header_hit(self, table: DataTable, event, *, require_header: bool = True):
        virtual_x = self._table_header_virtual_x(table, event, require_header=require_header)
        if virtual_x is None:
            return None
        left = 0
        last = None
        for column in table.ordered_columns:
            key = str(column.key.value)
            width = int(column.get_render_width(table))
            right = left + width
            if left <= virtual_x < right:
                return {"key": key, "left": left, "right": right, "width": width, "virtual_x": virtual_x}
            last = {"key": key, "left": left, "right": right, "width": width, "virtual_x": virtual_x}
            left = right
        if last and virtual_x >= last["right"]:
            last = dict(last)
            last["after_last"] = True
            return last
        return None

    def _event_screen_x(self, event) -> int:
        sx = getattr(event, "screen_x", None)
        return int(sx if sx is not None else event.x)

    def _handle_table_mouse_down(self, table: DataTable, event) -> bool:
        boundary = self._table_header_boundary_hit(table, event)
        hit = boundary or self._table_header_hit(table, event)
        if not hit or hit.get("key") not in COLUMN_BY_KEY:
            self._column_drag = None
            return False
        key = hit["key"]
        screen_x = self._event_screen_x(event)
        if boundary:
            self._column_drag = {
                "mode": "resize",
                "key": key,
                "start_x": screen_x,
                "start_width": int(self.column_widths.get(key, DEFAULT_COLUMN_WIDTHS.get(key, 10))),
                "changed": False,
            }
            try:
                table.capture_mouse()
            except Exception:
                pass
            self._suppress_header_sort_until = time.time() + 0.5
            return True
        self._column_drag = {
            "mode": "reorder",
            "key": key,
            "start_x": screen_x,
            "changed": False,
        }
        try:
            table.capture_mouse()
        except Exception:
            pass
        return False

    def _handle_table_mouse_move(self, table: DataTable, event) -> bool:
        drag = self._column_drag
        if not drag:
            return False
        dx = self._event_screen_x(event) - int(drag.get("start_x") or 0)
        if drag.get("mode") == "resize":
            key = drag["key"]
            new_width = _clamp_column_width(key, int(drag.get("start_width") or 0) + dx)
            if new_width != self.column_widths.get(key):
                self.column_widths[key] = new_width
                drag["changed"] = True
                self._render_from_cache(force_rebuild=True)
                self.title = f"scheduler resize {key}={new_width}"
            return True
        if abs(dx) >= 3:
            drag["changed"] = True
            self._suppress_header_sort_until = time.time() + 0.5
            hit = self._table_header_hit(table, event, require_header=False)
            if hit and hit.get("key"):
                self.title = f"scheduler move {drag['key']} -> {hit['key']}"
            return True
        return False

    def _handle_table_mouse_up(self, table: DataTable, event) -> bool:
        drag = self._column_drag
        if not drag:
            return False
        self._column_drag = None
        try:
            table.release_mouse()
        except Exception:
            pass
        if drag.get("mode") == "resize":
            if drag.get("changed"):
                _save_tui_layout(self.column_order, self.column_widths)
                self.notify(f"{drag['key']} width={self.column_widths.get(drag['key'])}", timeout=2)
            self._suppress_header_sort_until = time.time() + 0.5
            return True
        if not drag.get("changed"):
            return False
        hit = self._table_header_hit(table, event, require_header=False)
        source = drag.get("key")
        target = hit.get("key") if hit else None
        if source == target:
            self._suppress_header_sort_until = time.time() + 0.5
            return True
        if source in self.column_order and target in self.column_order:
            order = [key for key in self.column_order if key != source]
            idx = order.index(target)
            if hit.get("after_last") or hit.get("virtual_x", 0) >= (hit.get("left", 0) + hit.get("right", 0)) / 2:
                idx += 1
            order.insert(idx, source)
            if order != self.column_order:
                self.column_order = order
                _save_tui_layout(self.column_order, self.column_widths)
                self._render_from_cache(force_rebuild=True)
                self.notify(f"moved {source}", timeout=2)
        self._suppress_header_sort_until = time.time() + 0.5
        return True

    # Background probe ---------------------------------------------------
    def _refresh_fast_state(self, *, start_probe=False):
        """Refresh tasks and watcher telemetry while a live probe is in flight."""
        if self._fast_refreshing:
            return
        self._fast_refreshing = True
        self.run_worker(
            self._do_fast_refresh(start_probe=start_probe),
            exclusive=False, thread=True, name="fast-refresh",
        )

    async def _do_fast_refresh(self, *, start_probe=False):
        revision = self._codex_selection_revision
        snap = _fast_snapshot()
        self.call_from_thread(self._finish_snapshot, snap, revision, fast=True)
        if start_probe:
            self.call_from_thread(self._kick_probe)

    def _kick_probe(self):
        if _scheduler_source_changed():
            try:
                self.query_one("#node_summary", Static).update("scheduler.py changed; restarting TUI...")
            except Exception:
                pass
            os.execv(sys.executable, [sys.executable, *sys.argv])
        if self._probing:
            self._refresh_fast_state()
            # Python cannot safely cancel a probe thread.  Starting a new
            # generation here used to discard every result when several down
            # nodes made a probe slower than the stale threshold.
            return
        self._probing = True
        self.run_worker(self._do_probe(), exclusive=False, thread=True, name="probe")

    async def _do_probe(self):
        revision = self._codex_selection_revision
        snap = _probe_snapshot()
        self.call_from_thread(self._finish_snapshot, snap, revision, fast=False)

    def _finish_snapshot(self, snap, revision, *, fast):
        # Serialize publication with clicks on the UI thread. A late probe
        # must not roll back the highlighted account or the next 'g' target.
        if revision != self._codex_selection_revision:
            snap["codex"] = self._snap.get("codex")
        if fast:
            self._snap = _merge_fast_snapshot(self._snap, snap)
            self._fast_refreshing = False
        else:
            self._snap = snap
            self._probing = False
        self._render_from_cache()

    def on_worker_state_changed(self, event):
        if event.worker.name == "probe" and event.state == WorkerState.ERROR:
            self._probing = False
        elif event.worker.name == "fast-refresh" and event.state == WorkerState.ERROR:
            self._fast_refreshing = False

    # Actions ------------------------------------------------------------
    def action_set_filter(self, status: str):
        self.state_filter = status
        self._render_from_cache()

    def action_sort_by(self, key: str):
        if self.sort_key == key:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_key = key; self.sort_reverse = False
        self._render_from_cache()

    def action_reverse_sort(self):
        self.sort_reverse = not self.sort_reverse
        self._render_from_cache()

    def action_toggle_filter(self):
        inp = self.query_one("#filter_input", Input)
        if inp.has_class("visible"):
            self.action_close_filter()
        else:
            inp.disabled = False
            inp.add_class("visible")
            inp.focus()

    def action_close_filter(self):
        inp = self.query_one("#filter_input", Input)
        inp.remove_class("visible")
        inp.value = ""; self.text_filter = ""
        inp.disabled = True
        self.query_one(DataTable).focus()
        self._render_from_cache()

    def on_input_changed(self, event):
        if event.input.id == "filter_input":
            self.text_filter = event.value
            self._render_from_cache()

    def on_input_submitted(self, event):
        if event.input.id == "filter_input":
            self.query_one(DataTable).focus()

    def action_refresh_now(self):
        self._kick_probe()
        self.action_refresh_codex_quotas(silent=True)

    def action_node_details(self):
        body = _node_summary_line(self._snap.get("nodes", []))
        if "10s avg" in body:
            body += "\n\nOverview util uses the 10s average when available, otherwise the short sample. -- = unavailable."
        self.push_screen(TaskLogScreen("Node details   ·   Esc to close", body, soft_wrap=True))

    def _size_sidebar(self, width=None):
        panel = self.query_one("#codex_panel", Vertical)
        visible = (self.size.width if width is None else width) >= 118
        if self._sidebar_override is not None:
            visible = self._sidebar_override
        panel.set_class(not visible or not (self._snap.get("codex") or {}).get("available"), "hidden")

    def on_resize(self, event):
        if self.is_mounted:
            self._size_sidebar(event.size.width)

    def action_toggle_sidebar(self):
        self._sidebar_override = self.query_one("#codex_panel", Vertical).has_class("hidden")
        self._size_sidebar()

    def action_codex_auto(self):
        self._on_codex_option_clicked(None)

    def action_cycle_codex_gear(self):
        csnap = self._snap.get("codex")
        if not csnap or not csnap.get("available"):
            self.notify("Codex 账号路由器未启用", severity="warning", timeout=2)
            return
        aliases = [a["alias"] for a in (csnap.get("accounts") or [])]
        if not aliases:
            return
        order = [None, *aliases]
        cur = csnap.get("manual_alias") if csnap.get("mode") == "manual" else None
        if self._codex_switching:
            cur = self._codex_target
        try:
            next_target = order[(order.index(cur) + 1) % len(order)]
        except ValueError:
            next_target = None
        self._on_codex_option_clicked(next_target)

    def _on_codex_option_clicked(self, option_alias):
        if codex_panel is None:
            self.notify("Codex 路由器模块不可用", severity="warning", timeout=2)
            return
        self._codex_target = option_alias
        if not self._codex_switching:
            self._codex_switching = True
            self._render_codex_panel()
            self._switch_codex_account()

    @work(group="codex-selection")
    async def _switch_codex_account(self):
        # Serialize writes even if WSL is starting up. A newer click supersedes
        # pending selections without cancelling an in-progress router operation.
        try:
            while True:
                option_alias = self._codex_target
                try:
                    res = await asyncio.to_thread(
                        codex_panel.apply_codex_gear_selection, option_alias,
                        mode="priority", transition="next-gap",
                    )
                    if not res.get("ok"):
                        raise RuntimeError(res.get("error", "unknown"))
                    snap = res.get("snapshot") or await asyncio.to_thread(_safe_codex_snapshot)
                    if not snap.get("available") or snap.get("manual_alias") != option_alias:
                        raise RuntimeError("未能确认账号选择，请刷新后检查")
                    self._codex_selection_revision += 1
                    self._snap["codex"] = snap
                except Exception as exc:
                    if self._codex_target == option_alias:
                        self.notify(f"切档失败: {exc}", severity="error", timeout=4)
                        return
                if self._codex_target == option_alias:
                    break
        finally:
            self._codex_switching = False
            self._render_codex_panel()
        if option_alias is None:
            self.notify("Codex 已恢复自动选号，运行中的任务继续", timeout=3)
        else:
            self.notify(f"新调用优先使用 {option_alias}，在跑任务、续跑和独立池保持原账号", timeout=3)

    def action_refresh_codex_quotas(self, *, silent: bool = False):
        if codex_panel is None or self._codex_refreshing:
            return
        csnap = self._snap.get("codex")
        if not csnap or not csnap.get("available"):
            return
        self._codex_refreshing = True
        self._codex_last_auto_probe_at = time.time()
        try:
            self.query_one("#codex_refresh_btn", Static).update("[…]")
        except Exception:
            pass
        if not silent:
            self.notify("正在后台刷新 Codex 额度...", timeout=2)
        self._refresh_codex_quotas_worker()

    @work(thread=True, exclusive=False, group="codex-quota")
    def _refresh_codex_quotas_worker(self):
        ok = False
        try:
            if codex_panel is not None:
                ok = bool(codex_panel.refresh_codex_quotas())
        except Exception:
            ok = False
        revision = self._codex_selection_revision
        new_snap = _safe_codex_snapshot()
        self.call_from_thread(self._finish_codex_quota_refresh, new_snap, ok, revision)

    def _finish_codex_quota_refresh(self, new_snap: dict, ok: bool, revision: int):
        self._codex_refreshing = False
        if revision == self._codex_selection_revision and isinstance(new_snap, dict):
            self._snap["codex"] = new_snap
        self._render_codex_panel()
        try:
            self.query_one("#codex_refresh_btn", Static).update("[↻]")
        except Exception:
            pass

    def _format_codex_auto_row(self, csnap: dict) -> Text:
        is_auto = csnap.get("mode") == "auto"
        auto_alias = csnap.get("auto_alias") or ""
        t = Text(no_wrap=True, overflow="ellipsis")
        if is_auto:
            t.append("● ", style="bold cyan")
            t.append("AUTO ", style="bold cyan")
            t.append("按规则", style="cyan")
            if auto_alias:
                t.append(f" →{auto_alias[:14]}", style="bold white")
        else:
            t.append("○ ", style="dim")
            t.append("AUTO ", style="bold")
            t.append("按规则自动 (点此切回)", style="dim")
        return t

    def _format_codex_account_row(self, csnap: dict, acct: dict) -> Text:
        alias = str(acct.get("alias") or "")
        is_auto_mode = csnap.get("mode") == "auto"
        is_manual_sel = bool(acct.get("is_manual_selected"))
        is_auto_rec = bool(is_auto_mode and acct.get("is_auto_recommended"))

        rem = acct.get("remaining_pct")
        if rem is None and acct.get("used_pct") is not None:
            rem = max(0.0, min(100.0, 100.0 - float(acct["used_pct"])))
        vch = acct.get("vouchers")
        v_exp = acct.get("next_voucher_str") or "-"
        stale_quota = False
        if rem is not None:
            self._codex_last_known[alias] = {
                "remaining_pct": rem,
                "vouchers": vch,
                "next_voucher_str": v_exp,
            }
        elif alias in self._codex_last_known:
            prev = self._codex_last_known[alias]
            rem = prev.get("remaining_pct")
            vch = prev.get("vouchers")
            v_exp = prev.get("next_voucher_str") or "-"
            stale_quota = True

        run_cnt = int(acct.get("running") or 0)
        t = Text(no_wrap=True, overflow="ellipsis")
        if is_manual_sel:
            t.append("● ", style="bold green")
            t.append(f"{alias[:14]:<14} ", style="bold green")
        elif is_auto_rec:
            t.append("→ ", style="bold cyan")
            t.append(f"{alias[:14]:<14} ", style="bold cyan")
        else:
            t.append("○ ", style="dim")
            t.append(f"{alias[:14]:<14} ", style="")

        if rem is None:
            t.append("余 --% ", style="dim")
        else:
            rem_val = float(rem)
            rem_style = (
                "bold red" if rem_val <= 5.0 else ("yellow" if rem_val <= 30.0 else "green")
            )
            if stale_quota:
                rem_style = "dim " + rem_style
            t.append(f"余{int(round(rem_val)):>3}% ", style=rem_style)

        if vch:
            t.append(f"{int(vch)}v {str(v_exp):<5} ", style="dim")
        else:
            t.append("   -     ", style="dim")

        run_style = "bold yellow" if run_cnt > 0 else "dim"
        t.append(f"run:{run_cnt}", style=run_style)
        return t

    @staticmethod
    def _codex_running_summary(data: dict) -> str:
        total = int(data.get("total_running", data.get("running")) or 0)
        kinds = data.get("running_by_kind") or {}
        turns = kinds.get("desktop_turn", 0)
        children = kinds.get("desktop_child", 0)
        cli = kinds.get("cli", 0)
        standalone = kinds.get("standalone", 0)
        other = kinds.get("other", total - turns - children - cli - standalone)
        if cli or standalone:
            extra = f" 其他{other}" if other else ""
            return f"对话{turns} 子代理{children} CLI{cli} 独立{standalone}{extra} 共{total}"
        return f"对话 {turns}  子代理 {children}  其他 {other}  合计 {total}"

    def _render_codex_panel(self):
        try:
            panel = self.query_one("#codex_panel", Vertical)
        except Exception:
            return
        csnap = self._snap.get("codex")
        if not isinstance(csnap, dict) or not csnap.get("available"):
            panel.add_class("hidden")
            return
        self._size_sidebar()

        is_manual = csnap.get("mode") == "manual"
        header = Text(no_wrap=True, overflow="ellipsis")
        header.append("Codex Windows " if csnap.get("native_windows") else "Codex 路由 ", style="bold")
        if self._codex_switching:
            header.append("[切换中]", style="bold yellow")
        elif is_manual:
            header.append("[手动档]", style="bold green")
        else:
            header.append("[自动档]", style="bold cyan")
        self.query_one("#codex_header", Static).update(header)
        self.query_one("#codex_refresh_btn", Static).update("[…]" if self._codex_refreshing else "[↻]")

        accounts = list(csnap.get("accounts") or [])
        desired_keys = [None, *[str(a.get("alias") or "") for a in accounts]]
        opts_box = self.query_one("#codex_options", Vertical)
        if desired_keys != self._codex_option_keys:
            opts_box.remove_children()
            self._codex_row_widgets = {}
            for key in desired_keys:
                row_widget = CodexOptionRow(key, "", classes="codex_row")
                opts_box.mount(row_widget)
                self._codex_row_widgets[key] = row_widget
            self._codex_option_keys = desired_keys

        # Update AUTO row
        auto_row = self._codex_row_widgets.get(None)
        if auto_row is not None:
            auto_row.update(self._format_codex_auto_row(csnap))
            auto_row.set_class(not is_manual, "selected")

        # Update per-account rows
        for acct in accounts:
            alias = str(acct.get("alias") or "")
            row = self._codex_row_widgets.get(alias)
            if row is not None:
                row.update(self._format_codex_account_row(csnap, acct))
                row.tooltip = self._codex_running_summary(acct)
                row.set_class(bool(acct.get("is_manual_selected")), "selected")

        # Update footer summary
        total_run = int(csnap.get("total_running") or 0)
        override = csnap.get("manual_override") or {}
        footer = Text(no_wrap=True, overflow="ellipsis")
        footer.append(self._codex_running_summary(csnap), style="bold yellow" if total_run else "dim")
        footer.append("\n")
        if is_manual:
            trans = str(override.get("transition") or "next-gap")
            trans_lbl = "新调用优先" if trans == "next-gap" else "空闲后切换"
            if override.get("mode") == "strict":
                trans_lbl = "新调用锁定"
            footer.append(trans_lbl, style="green")
            if override.get("until_redeem"):
                footer.append("·领券回自动", style="cyan")
        else:
            footer.append("自动规则", style="cyan")
        footer.append(" · 续跑和独立池不切 · g切档", style="dim")
        footer_widget = self.query_one("#codex_footer", Static)
        footer_widget.update(footer)
        footer_widget.tooltip = (
            "CLI 为经路由的命令行任务，独立为自行分配账号的 CLI，其他包括旧版路由和未知任务。\n"
            "点击账号或按 g 切换，G 恢复自动。手动优先时，额度不足可使用其他可用账号。"
        )

        # Auto-refresh missing or stale (>3m) quota cache in background (rate-limited >=30s)
        if (
            csnap.get("needs_refresh")
            and not self._codex_refreshing
            and (time.time() - self._codex_last_auto_probe_at) >= 30.0
        ):
            self.action_refresh_codex_quotas(silent=True)

    def _selected_task_id(self):
        table = self.query_one(DataTable)
        try:
            row_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key
            return row_key.value if row_key else None
        except Exception:
            return None

    def on_data_table_header_selected(self, event):
        """Click a column header → sort by it."""
        if time.time() < self._suppress_header_sort_until:
            return
        self._suppress_header_sort_until = 0.0
        key = str(event.column_key.value) if event.column_key else None
        if key in SORT_KEYS:
            self.action_sort_by(key)

    def action_bump_priority(self, direction: int):
        tid = self._selected_task_id()
        if not tid: return
        from scheduler_file_lock import LOCK_EX, LOCK_UN, flock
        lp = sch.LOCK_FILE
        with open(lp, "r+") as lf:
            flock(lf, LOCK_EX)
            state = sch.load_state()
            target = next((t for t in state["tasks"] if t["id"] == tid), None)
            if not target or target.get("status") != "queued":
                flock(lf, LOCK_UN); return
            same_prio = [t for t in state["tasks"]
                         if t.get("status") == "queued" and t.get("priority") == target.get("priority")]
            same_prio.sort(key=lambda t: t.get("submitted_at") or 0)
            try: idx = same_prio.index(target)
            except ValueError:
                flock(lf, LOCK_UN); return
            new_idx = idx - direction
            if 0 <= new_idx < len(same_prio) and new_idx != idx:
                neighbor = same_prio[new_idx]
                target["submitted_at"], neighbor["submitted_at"] = neighbor["submitted_at"], target["submitted_at"]
            sch.save_state(state)
            flock(lf, LOCK_UN)
        # Update cache immediately so render reflects new order.
        self._snap["state"] = state
        self._snap.pop("display_tasks", None)
        self._snap.pop("display_search", None)
        self._render_from_cache()

    def action_view_log(self):
        tid = self._selected_task_id()
        if not tid:
            self.notify("no row selected", severity="warning", timeout=2)
            return
        fallback_task = next(
            (t for t in (self._snap.get("display_tasks") or []) if t.get("id") == tid),
            None,
        )
        self.notify(f"loading task-log {tid}...", timeout=2)
        self._load_task_log_worker(str(tid), fallback_task=fallback_task)

    @work(thread=True, exclusive=False, group="task-log")
    def _load_task_log_worker(self, tid: str, fallback_task: dict | None = None):
        try:
            payload = _read_task_log_payload(tid, lines=TASK_LOG_TAIL_LINES, fallback_task=fallback_task)
        except Exception as e:
            payload = {
                "ok": False,
                "id": tid,
                "status": "",
                "node": "",
                "log_path": "",
                "source": "",
                "text": f"task-log failed: {e}",
            }
        self.call_from_thread(self._show_task_log_payload, payload)

    def _show_task_log_payload(self, payload: dict):
        tid = payload.get("id") or "?"
        status = payload.get("status") or "?"
        node = payload.get("node") or "?"
        log_path = payload.get("log_path") or "?"
        source = payload.get("source") or "?"
        title = f"{tid} {status} {node}:{log_path} [{source}]"
        if not payload.get("ok"):
            self.notify(f"task-log {tid} failed", severity="error", timeout=4)
        self.push_screen(TaskLogScreen(title, payload.get("text") or "(empty log)"))

    def action_copy_id(self):
        """Copy the cursor row's task id to the system clipboard. Tries multiple backends in
        order so it works on WSL2 (clip.exe), X11 (xclip), Wayland (wl-copy), macOS (pbcopy),
        and falls back to Textual's OSC 52 path if available. Notifies via toast either way —
        on failure shows the id so user can mouse-select it from the toast as a last resort."""
        tid = self._selected_task_id()
        if not tid:
            self.notify("no row selected", severity="warning", timeout=2)
            return
        import subprocess
        backends = (
            ["clip.exe"],                            # WSL → Windows clipboard
            ["xclip", "-selection", "clipboard"],    # Linux X11
            ["wl-copy"],                             # Linux Wayland
            ["pbcopy"],                              # macOS
        )
        copied_via = None
        for cmd in backends:
            try:
                subprocess.run(cmd, input=tid.encode(), timeout=2, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                copied_via = cmd[0]; break
            except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                continue
        # Last resort: Textual's OSC 52 path (works in modern terminals like Windows Terminal)
        if not copied_via and hasattr(self, "copy_to_clipboard"):
            try:
                self.copy_to_clipboard(tid); copied_via = "OSC 52"
            except Exception:
                pass
        if copied_via:
            self.notify(f"copied {tid}  (via {copied_via})", timeout=2)
        else:
            self.notify(f"clipboard unavailable — id: {tid}", severity="warning", timeout=4)

    # Render from cache --------------------------------------------------
    def _cell_renderable(self, key: str, value, status: str):
        text = "" if value is None else str(value)
        style = ""
        if status == "running?":
            if key == "status":
                style = "bold yellow"
            elif key == "node":
                style = "yellow"
            else:
                style = "green"
        elif status == "running":
            style = "bold green" if key == "status" else "green"
        return Text(text, style=style, overflow="fold", no_wrap=False)

    def _render_from_cache(self, *, force_rebuild: bool = False):
        try:
            snap = self._snap
            state = snap.get("state", {"tasks": []})
            hist = snap.get("hist", {})
            nodes = snap.get("nodes", [])
            stale = time.time() - snap.get("ts", 0) if snap.get("ts") else None
            stale_tag = "" if stale is None or stale < 7 else _fmt_min(stale)
            self.query_one(NodeSummary).show_nodes(nodes, _watcher_status_line(), stale_tag)
            self._render_codex_panel()
            if "display_tasks" not in snap:
                snap = _prepare_display_snapshot(snap)
            tasks = list(snap["display_tasks"])
            if self.state_filter == "running":
                tasks = [t for t in tasks if t.get("status") == "running"]
            elif self.state_filter == "queued":
                tasks = [t for t in tasks if t.get("status") == "queued"]
            else:
                tasks = [t for t in tasks if t.get("status") in ("running", "launching", "queued")]
            tf = (self.text_filter or "").lower().strip()
            if tf:
                tasks = [t for t in tasks if tf in snap["display_search"][t["id"]]]

            now = time.time()
            prio_rank = {"high": 0, "normal": 1, "low": 2}
            def runtime_of(t):
                if t.get("status") == "running" and t.get("started_at"):
                    return now - t["started_at"]
                return 0.0
            def eta_secs(t):
                if t.get("status") in TERMINAL_TASK_STATUSES:
                    return 1e12
                # Sort key for the eta column. Prefer scheduleurm's live
                # eta_seconds, which comes from tqdm/progress log parsing.
                direct = _int_or_default(t.get("eta_seconds"), 0)
                if direct > 0:
                    return direct
                # Fallback to old history EWMA only when the watcher has no ETA.
                # Tasks with no prediction sort to the bottom via 1e12.
                h = hist.get(t.get("signature") or "", {})
                if isinstance(h, int): h = {}
                e = h.get("dur_s_ewma", 0)
                if t.get("status") == "running" and t.get("started_at"):
                    if t.get("auto_adopted") or not e:
                        return 1e12
                    elapsed = now - t["started_at"]
                    if elapsed >= e:
                        return 1e12  # overrun — unknown when it'll finish
                    return e - elapsed
                if t.get("status") == "queued":
                    return e if e else 1e12
                return 1e12
            sortmap = {
                "id": lambda t: t.get("id", ""),
                "status": lambda t: _display_status(t, now),
                "node": lambda t: (
                    t.get("node") or "~",
                    t.get("gpu_idx") if t.get("gpu_idx") is not None else -1,
                ),
                "project": lambda t: t.get("project", ""),
                "owner": lambda t: sch._format_task_owner(t),
                "priority": lambda t: (prio_rank.get(t.get("priority", "normal"), 1), t.get("submitted_at", 0)),
                "runtime": lambda t: -runtime_of(t),
                "vram": lambda t: -int((t.get("current_vram_mb") if t.get("status") == "running" else 0)
                                       or t.get("peak_vram_mb") or t.get("est_vram_mb") or 0),
                "ram": lambda t: -_task_ram_mb(t),
                "eta": lambda t: eta_secs(t),
            }
            keyfn = sortmap.get(self.sort_key, sortmap["id"])
            tasks.sort(key=keyfn, reverse=self.sort_reverse)

            table = self.query_one(DataTable)
            layout_changed = force_rebuild or self._table_layout_sig != self._layout_signature()

            new_id_order = [t["id"] for t in tasks]
            if layout_changed:
                current_id_order = []
            else:
                try:
                    current_id_order = [row.key.value for row in table.ordered_rows]
                except Exception:
                    current_id_order = []

            def _row_for(t):
                node_str = _display_node(t, now)
                rt = _fmt_min(runtime_of(t)) if t.get("status") == "running" else "-"
                if t.get("status") == "running" and t.get("current_vram_mb"):
                    vram = sch._format_mem_gb(t.get("current_vram_mb", 0))
                else:
                    vram = sch._format_mem_gb(t.get("peak_vram_mb", 0)) if t.get("peak_vram_mb") else (
                        sch._format_mem_gb(t.get("est_vram_mb", 0), approx=True) if t.get("est_vram_mb") else "-")
                ram = _format_task_ram(t)
                desc = str(t.get("description") or "")
                other_tid = str(t.get("other_scheduler_task_id") or "").strip()
                if other_tid and f"other-sched {other_tid}" not in desc:
                    desc = f"{desc} [other-sched {other_tid}]".strip()
                return {
                    "id": f"p{t['process_group']}" if t.get("observed_only") else t.get("id", "?"),
                    "status": _display_status(t, now),
                    "node": node_str,
                    "project": t.get("project") or "-",
                    "owner": sch._format_task_owner(t),
                    "priority": t.get("priority") or "-",
                    "runtime": rt,
                    "vram": vram,
                    "ram": ram,
                    "eta": _fmt_eta(t, hist),
                    "desc": desc[:60],
                }

            structure_changed = layout_changed or current_id_order != new_id_order
            saved_task_id = self._selected_task_id() if structure_changed else None
            saved_scroll = table.scroll_offset
            current_ids, new_ids = set(current_id_order), set(new_id_order)
            if layout_changed:
                self._apply_table_columns(table)
                current_ids = set()
                self._rendered_rows = {}
            elif len(current_ids - new_ids) > len(new_ids):
                # A narrow/disjoint filter is cheaper to rebuild than to remove most rows.
                table.clear()
                current_ids = set()
                self._rendered_rows = {}
            for task_id in current_ids - new_ids:
                table.remove_row(task_id)
                self._rendered_rows.pop(task_id, None)
            for t in tasks:
                cells = _row_for(t)
                previous = self._rendered_rows.get(t["id"], {})
                if cells == previous:
                    continue
                status = cells.get("status", "-")
                if t["id"] not in current_ids:
                    table.add_row(
                        *[
                            self._cell_renderable(col_key, cells.get(col_key, ""), status)
                            for col_key in self.column_order
                        ],
                        key=t["id"],
                        height=None,
                    )
                else:
                    for col_key in self.column_order:
                        if (cells.get(col_key) != previous.get(col_key)
                                or status != previous.get("status")):
                            table.update_cell(
                                t["id"], col_key,
                                self._cell_renderable(col_key, cells.get(col_key, ""), status),
                                update_width=False,
                            )
                self._rendered_rows[t["id"]] = cells
            if structure_changed:
                if [row.key.value for row in table.ordered_rows] != new_id_order:
                    ranks = {
                        tuple(self._rendered_rows[task_id][key] for key in ("id", "node", "owner")): index
                        for index, task_id in enumerate(new_id_order)
                    }
                    table.sort("id", "node", "owner", key=lambda cells: ranks[tuple(str(cell) for cell in cells)])
                if saved_task_id and saved_task_id in new_id_order:
                    try:
                        table.move_cursor(row=new_id_order.index(saved_task_id), animate=False)
                    except Exception:
                        pass
                try:
                    table.scroll_to(x=saved_scroll.x, y=saved_scroll.y, animate=False, force=True)
                except Exception:
                    pass
            arrow = "↓" if self.sort_reverse else "↑"
            self.title = (f"scheduler [{self.state_filter}]"
                          + (f" filter={self.text_filter!r}" if self.text_filter else "")
                          + f" sort={self.sort_key}{arrow} | {len(tasks)} tasks"
                          + (" probing..." if self._probing else ""))
        except Exception as e:
            self.query_one("#node_summary", Static).update(f"render error: {e}")


def main():
    SchedulerTUI().run()


if __name__ == "__main__":
    main()

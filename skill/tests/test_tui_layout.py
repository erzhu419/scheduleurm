"""Exercise the actual Textual layout, not just the length of summary strings."""
import asyncio
import time

from rich.cells import cell_len
from textual.widgets import DataTable, TextArea

from skill import tui


def _nodes():
    nodes = []
    for name, count in [
        ("local", 1), ("gpu_a", 2), ("gpu_b", 2), ("cpu_a", 2),
        ("node007", 4), ("windows_a", 1), ("windows_b", 1),
    ]:
        cards = [dict(idx=i, name="NVIDIA T1000", used_mb=1024, total_mb=12288,
                      free_mb=11264, util_pct=100, util_pct_compute=100) for i in range(count)]
        node = dict(name=name, alive=True, free_cpu=10, total_cpu=16,
                    free_ram_mb=102400, loadavg=1.5)
        monitor = name in ("cpu_a", "node007") or name.startswith("windows_")
        node["monitor_gpus" if monitor else "gpus"] = cards
        if name.startswith("windows_"):
            node.update(os="windows", windows_host_cpu_pct=47, free_cpu=128, total_cpu=128)
        if name == "node007":
            node.update(slurm_lease_active=True, slurm_idle_cpus=64, slurm_total_cpus=64,
                        slurm_idle_gpus=4, slurm_total_gpus=4)
        nodes.append(node)
    nodes.extend(
        dict(name=f"node00{i}", alive=True, free_cpu=47, total_cpu=96, free_ram_mb=120832,
             slurm_lease_active=True, slurm_idle_cpus=144, slurm_total_cpus=192,
             slurm_qos="normal", slurm_lease_count=1, slurm_lease_slots_used=10,
             slurm_lease_slots_total=16, loadavg=48.2)
        for i in range(1, 7)
    )
    return nodes


def test_overview_preserves_distinct_cpu_counts_and_gpu_indices():
    nodes = _nodes()
    overview = tui._node_overview(nodes, 87, stale="17s").plain
    assert len(overview.splitlines()) == 15
    assert max(map(cell_len, overview.splitlines())) <= 87
    assert "17s" in overview.splitlines()[0]
    assert "47/96" in overview and "Slurm idle 144/192T" in overview
    assert "lease 1(10/16)" in overview and "normal" in overview
    assert "3*" in overview and "GPU 4/4" not in overview
    assert "128/128" in overview and "47%" in overview and "T1000" in overview
    assert "100/100%" in tui._node_overview(nodes, 140).plain


def test_four_gpu_host_keeps_continuations_separate_from_slurm():
    node = next(n for n in _nodes() if n["name"] == "node007")
    for width in (78, 87, 110, 140):
        header, first, second = tui._node_overview([node], width).plain.splitlines()
        assert header.count("GPU") == 2
        assert "node007" in first and "0*" in first and "1*" in first
        assert "└─ GPU 2, 3" in second and "* monitor only" in second
        assert "2*" in second and "3*" in second and "Slurm" not in second
        assert first.index("│") == second.index("│")
        assert cell_len(second) <= width
    assert "Slurm idle=64/64 logical CPUs  gpu=4/4" in tui._node_summary_line([node])
    narrow = tui._node_overview([node], 62).plain
    assert "├─ GPU 1" in narrow and "└─ GPU 3" in narrow
    assert narrow.count("* monitor only") == 1


def test_overview_limits_long_errors_and_keeps_warnings_visible():
    nodes = [
        dict(name="测试主机", alive=False, error="long [error]\n" + "错误" * 90),
        dict(name="node002", alive=False, probe_pending=True),
        dict(name="node003", alive=True, measurement_reservation_active=True),
        dict(name="node004", alive=True, gpu_probe_error="no data"),
    ]
    summary = tui._node_overview(nodes, 74, watcher="WATCHER DOWN").plain
    assert len(summary.splitlines()) == 6
    assert max(map(cell_len, summary.splitlines())) <= 74
    assert all(s in summary for s in ["WATCHER DOWN", "DOWN", "[error]", "WAIT", "RESERVED", "GPU probe failed"])


def test_resizing_and_node_details_preserve_task_space_and_selection(monkeypatch):
    monkeypatch.setattr(tui.SchedulerTUI, "on_mount", lambda app: app._apply_table_columns(app.query_one(DataTable)))
    monkeypatch.setattr(tui, "_watcher_status_line", lambda: "")

    async def run():
        app = tui.SchedulerTUI()
        async with app.run_test(size=(133, 37)) as pilot:
            table = app.query_one(DataTable)
            app._snap = {
                "state": {"tasks": [dict(id=f"t{i:02d}", status="queued", project="demo") for i in range(30)]},
                "nodes": _nodes(), "ts": time.time(),
                "codex": {"available": True, "accounts": [{"alias": f"acc{i}"} for i in range(9)]},
            }
            app.action_set_filter("queued")
            table.focus()
            table.move_cursor(row=5, animate=False)
            await pilot.pause()
            top = app.query_one("#top_bar")
            sidebar = app.query_one("#codex_panel")
            assert top.region.height == 15
            assert sidebar.region.width == 44
            assert table.region.height == 20
            assert app._selected_task_id() == "t05"
            await pilot.press("n")
            assert "Slurm idle=144/192 logical CPUs" in app.screen.query_one(TextArea).text
            await pilot.press("escape")
            await pilot.resize_terminal(80, 24)
            await pilot.pause()
            assert sidebar.has_class("hidden")
            assert table.region.height >= 9 and top.max_scroll_y > 0
            await pilot.resize_terminal(133, 37)
            await pilot.pause()
            assert sidebar.region.width == 44 and table.region.height == 20
            await pilot.press("b")
            await pilot.pause()
            assert app.query_one(tui.NodeSummary).content_size.width == 131
            assert "100/100%" in app.query_one(tui.NodeSummary).content.plain
            await pilot.press("b")
            assert app.state_filter == "queued" and app._selected_task_id() == "t05"

    asyncio.run(run())

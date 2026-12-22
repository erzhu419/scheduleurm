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


def test_display_uses_recent_physical_telemetry_with_short_fallback_and_unknown_capacity():
    cards = [dict(idx=i, used_mb=0, free_mb=100, total_mb=100, util_pct=0) for i in range(4)]
    cards[0]["slurm_lease_expandable"] = True
    cards[2]["gpu_telemetry_unavailable"] = True
    cards[3]["util_short_pct"] = 1 / 3
    node = dict(name="node007", alive=True, gpus=cards, slurm_lease_active=True,
                monitor_gpus=[dict(idx=0, used_mb=50, free_mb=50, total_mb=100, util_pct=0)],
                process_snapshot={"gpu_util_10s": {"0": 9.91, "1": 0.0}})
    for width in (78, 87, 140):
        header, first, second = tui._node_overview([node], width).plain.splitlines()
        assert "10%" in first and " 0%" in first
        assert "--" in second and "<1%" in second
        assert all(cell_len(row) <= width for row in (header, first, second))
    details = tui._node_summary_line([node]).splitlines()
    assert "10s avg" in details[0] and " 0%" in details[1] and "10%" in details[1]
    assert "--" in details[3] and "<1%" in details[4]
    assert cards[0]["util_pct"] == 0 and "util_10s" not in cards[0]
    assert tui._gpu_slot(cards[0]).endswith("--")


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


def test_node007_shows_all_four_live_gpus_while_windows_cpu_nodes_omit_gpus():
    all4 = [
        dict(idx=i, used_mb=1024 * (i + 1), total_mb=11264, free_mb=11264 - 1024 * (i + 1), util_pct=20 * i)
        for i in range(4)
    ]
    node007 = dict(
        name="node007", alive=True, free_cpu=16, total_cpu=32, free_ram_mb=87367,
        loadavg=12.3, slurm_lease_active=True, slurm_idle_cpus=32, slurm_total_cpus=64,
        slurm_idle_gpus=2, slurm_total_gpus=4,
        gpus=[dict(idx=2, used_mb=0, total_mb=11264, free_mb=11264, util_pct=0),
              dict(idx=3, used_mb=0, total_mb=11264, free_mb=11264, util_pct=0)],
        monitor_gpus=all4,
    )
    cpu1 = dict(name="windows_a", alive=True, os="windows", free_cpu=128, total_cpu=128,
                windows_host_cpu_pct=15, free_ram_mb=486400, gpus=[])
    cpu2 = dict(name="windows_b", alive=True, os="windows", free_cpu=128, total_cpu=128,
                windows_host_cpu_pct=0, free_ram_mb=486400, gpus=[])

    overview = tui._node_overview([node007, cpu1, cpu2], 100).plain
    lines = overview.splitlines()
    assert "0*" in lines[1] and "1*" in lines[1]
    assert "20%" in lines[1]
    assert "└─ GPU 2, 3" in lines[2] and " 2 " in lines[2] and " 3 " in lines[2]
    assert "2*" not in lines[2] and "3*" not in lines[2]
    assert "40%" in lines[2] and "60%" in lines[2]
    assert "T1000" not in overview and "│" not in lines[3] and "│" not in lines[4]


def test_slurm_array_occupancy_is_distinct_from_disabled_dispatch():
    node = next(n for n in _nodes() if n["name"] == "node007")
    node.update(slurm_idle_gpus=0, slurm_alloc_gpus=4, slurm_gpu_lease_count=0)
    rows = tui._node_overview([node], 87).plain.splitlines()
    assert len(rows) == 3 and "* 4/4 outside lease" in rows[2]
    assert "4/4 outside lease" in tui._node_summary_line([node])
    assert "monitor only" not in tui._node_summary_line([node])

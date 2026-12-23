from pathlib import Path

from skill import scheduler_control_process as control


REPO = Path("/home/researcher/mine_code/scheduleurm")
SCHEDULER_FILE = REPO / "skill" / "scheduler.py"
SUBCOMMANDS = {"watch", "status", "task-log"}
MARKERS = ("/.claude/skills/scheduler/", "/scheduleurm/skill/")


def test_is_repo_path_accepts_root_and_children_only():
    assert control.is_repo_path(str(REPO), repo_root=REPO)
    assert control.is_repo_path(str(REPO / "skill" / "scheduler.py"), repo_root=REPO)
    assert not control.is_repo_path("/home/researcher/mine_code/scheduleurm2", repo_root=REPO)
    assert not control.is_repo_path("/home/researcher/mine_code/TransitDuet", repo_root=REPO)


def test_is_scheduler_control_cmdline_matches_known_scheduler_invocations():
    assert control.is_scheduler_control_cmdline(
        f"python3 {SCHEDULER_FILE} watch --interval 60",
        scheduler_file=SCHEDULER_FILE,
        control_subcommands=SUBCOMMANDS,
        path_markers=MARKERS,
    )
    assert control.is_scheduler_control_cmdline(
        "python3 /home/researcher/.claude/skills/scheduler/scheduler.py status",
        scheduler_file=SCHEDULER_FILE,
        control_subcommands=SUBCOMMANDS,
        path_markers=MARKERS,
    )
    assert not control.is_scheduler_control_cmdline(
        f"python3 {SCHEDULER_FILE} unknown-subcommand",
        scheduler_file=SCHEDULER_FILE,
        control_subcommands=SUBCOMMANDS,
        path_markers=MARKERS,
    )
    assert not control.is_scheduler_control_cmdline(
        "python3 /tmp/not-scheduler.py watch",
        scheduler_file=SCHEDULER_FILE,
        control_subcommands=SUBCOMMANDS,
        path_markers=MARKERS,
    )


def test_is_scheduler_control_process_filters_repo_tests_and_helpers_only():
    common = {
        "repo_root": REPO,
        "scheduler_file": SCHEDULER_FILE,
        "control_subcommands": SUBCOMMANDS,
        "path_markers": MARKERS,
    }
    assert control.is_scheduler_control_process(str(REPO), "python3 -m pytest -q", **common)
    assert control.is_scheduler_control_process(str(REPO), "python3 -", **common)
    assert control.is_scheduler_control_process(str(REPO), "python3 -u -", **common)
    assert control.is_scheduler_control_process(str(REPO), "coverage run -m pytest", **common)
    assert control.is_scheduler_control_process(
        "/home/hpcuser/scheduleurm_work/TransitDuet",
        f"python3 {SCHEDULER_FILE} task-log t1",
        **common,
    )
    assert not control.is_scheduler_control_process(
        "/home/hpcuser/scheduleurm_work/TransitDuet",
        "python3 train_transit.py --seed 1",
        **common,
    )
    assert not control.is_scheduler_control_process(
        "/home/hpcuser/scheduleurm_work/TransitDuet",
        "python3 -m pytest -q",
        **common,
    )


def test_display_reader_is_a_control_process_not_an_external_workload():
    common = dict(scheduler_file=SCHEDULER_FILE, control_subcommands=SUBCOMMANDS, path_markers=MARKERS)
    assert control.is_scheduler_control_cmdline(
        f"python3 {SCHEDULER_FILE.with_name('scheduler_tui_snapshot.py')} /state/queue.json", **common,
    )
    assert not control.is_scheduler_control_cmdline(
        "python3 /other/project/scheduler_tui_snapshot.py data.json", **common,
    )


def test_lease_agents_are_control_processes_but_their_workloads_are_not():
    common = dict(scheduler_file=SCHEDULER_FILE, control_subcommands=SUBCOMMANDS, path_markers=MARKERS)
    for command in ("python3 /work/.slurm_leases/lease_agent.py --lease-dir /work/leases/1",
                    "/env/bin/python -B -u /user/scripts/scheduleurm-step/step_agent.py 2 client hash"):
        assert control.is_scheduler_control_cmdline(command, **common)
    assert not control.is_scheduler_control_cmdline("python3 /other/step_agent.py 1", **common)
    assert not control.is_scheduler_control_cmdline(
        "python3 -m worker --path /work/.slurm_leases/lease_agent.py --lease-dir x", **common)


def test_queue_shadow_daemon_is_filtered_as_control_process():
    common = dict(scheduler_file=SCHEDULER_FILE, control_subcommands=SUBCOMMANDS, path_markers=MARKERS)
    assert control.is_scheduler_control_cmdline(
        "/usr/bin/python3 /home/user/.local/lib/scheduleurm/queue_shadow.py serve", **common,
    )
    assert not control.is_scheduler_control_cmdline(
        "python3 /home/user/other_project/queue_shadow.py serve", **common,
    )

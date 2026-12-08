"""Top-level watcher tick orchestration."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

try:
    from scheduler_resource.cpu_shadow import publish_cpu_shadow
except ModuleNotFoundError:
    from ..scheduler_resource.cpu_shadow import publish_cpu_shadow


@dataclass(frozen=True)
class WatchIterationDeps:
    watch_respects_dispatch_intent: bool
    defer_launch_outside_lock: bool
    archive_age_days: float
    resource_log_interval_s: float
    state_lock: Callable[..., Any]
    load_state: Callable[[], dict]
    save_state: Callable[[dict], Any]
    notify: Callable[..., Any]
    read_dispatch_intent: Callable[[], dict | None]
    dispatch_intent_message: Callable[[dict], str]
    recover_stale_launching_tasks_outside_lock: Callable[..., int]
    preload_docker_images_outside_lock: Callable[[], Any]
    stage_migration_candidates_outside_lock: Callable[..., Any]
    stage_launch_candidates_outside_lock: Callable[[], Any]
    start_watch_capacity_probes: Callable[[], bool]
    watch_capacity_samples: Callable[..., list]
    request_watch_staging: Callable[..., bool]
    poll_watch_auto_adopt: Callable[[list], dict | None]
    start_watch_running_probes: Callable[[], bool]
    take_watch_running_probes: Callable[[dict], tuple]
    start_watch_artifact_probes: Callable[[], Any]
    watch_artifact_probe_snapshot: Callable[[], Any]
    eta_refresh_due: Callable[[dict], bool]
    start_eta_refresh_background: Callable[[], bool]
    watch_phase_recorder_factory: Callable[[float], Any]
    watch_phase_warn_s: float
    run_watch_state_phase: Callable[..., Any]
    watch_state_phase_deps: Callable[[], Any]
    execute_deferred_launches: Callable[..., list]
    load_state_shared_snapshot: Callable[[str], dict]
    notify_terminal_transitions: Callable[..., Any]
    notify_dispatch_events: Callable[..., Any]
    compact_task_event_payload: Callable[[dict], dict]
    dispatch_cycle_log_payload: Callable[[dict, list, list, int], dict]
    sync_completed_results_outside_lock: Callable[[], Any]
    tend_claims_for_watch: Callable[[], Any]
    watcher_state_exists: Callable[[], bool]
    read_watcher_state_text: Callable[[], str]
    write_watcher_state_text: Callable[[str], Any]
    plan_watcher_tick: Callable[..., Any]
    resource_accounting_payload: Callable[[dict, list], dict]
    build_heartbeat_payload: Callable[[dict, list], dict]
    now: Callable[[], float]
    getpid: Callable[[], int]
    prefetch_resume_scans_outside_lock: Callable[..., Any] | None = None
    begin_history_batch: Callable[[], Any] = lambda: None
    end_history_batch: Callable[[], Any] = lambda: None
    flush_pending_history_updates: Callable[[], dict] = lambda: {}
    refresh_escalations_outside_lock: Callable[[], Any] = lambda: None
    stage_launch_candidates_background: Callable[[], Any] | None = None
    record_eta_analysis_tasks: Callable[..., Any] = lambda *_args, **_kwargs: {}


def _notify_outer_error(deps: WatchIterationDeps, event_type: str, exc: Exception) -> None:
    deps.notify(event_type, {"error": str(exc)[:200]}, feishu_enabled=False)


def _touch_watcher_progress(deps: WatchIterationDeps, phase: str) -> None:
    """Publish liveness without changing heartbeat notification cadence."""
    try:
        raw = json.loads(deps.read_watcher_state_text()) if deps.watcher_state_exists() else {}
        state = raw if isinstance(raw, dict) else {}
        now = deps.now()
        if state.get("phase") != phase:
            state["phase_started_at"] = now
        state.update(
            {
                "pid": deps.getpid(),
                "last_progress_ts": now,
                "phase": phase,
            }
        )
        state.setdefault("started_at", now)
        deps.write_watcher_state_text(json.dumps(state))
    except Exception:
        # Progress telemetry must never stop scheduling.
        pass


def _skip_for_dispatch_intent(args, deps: WatchIterationDeps, *, phase: str) -> bool:
    if not deps.watch_respects_dispatch_intent or getattr(args, "ignore_dispatch_intent", False):
        return False
    intent = deps.read_dispatch_intent()
    if not intent:
        return False
    deps.notify(
        "watch_skipped_for_dispatch_intent",
        {
            "reason": deps.dispatch_intent_message(intent),
            "phase": phase,
        },
        feishu_enabled=False,
    )
    return True


def _recover_launching_before_watch(deps: WatchIterationDeps) -> int:
    try:
        return deps.recover_stale_launching_tasks_outside_lock(
            purpose="watch:recover-launching"
        )
    except Exception as exc:
        _notify_outer_error(deps, "launching_recovery_error", exc)
        return 0


def _run_outside_lock_preflight(
    deps: WatchIterationDeps,
    *,
    record_phase: Callable[..., Any] = lambda *_args, **_kwargs: None,
) -> int:
    phase_t0 = deps.now()
    recovered_launching_count = _recover_launching_before_watch(deps)
    record_phase("recover_launching_outer", phase_t0, recovered=recovered_launching_count)
    for fn, event_type in (
        (deps.preload_docker_images_outside_lock, "preload_error"),
        (deps.refresh_escalations_outside_lock, "escalation_refresh_error_outer"),
    ):
        phase_t0 = deps.now()
        try:
            fn()
        except Exception as exc:
            _notify_outer_error(deps, event_type, exc)
        record_phase(event_type.removesuffix("_error_outer"), phase_t0)
    return recovered_launching_count


def _run_outside_lock_staging(
    nodes: list,
    deps: WatchIterationDeps,
    *,
    record_phase: Callable[..., Any] = lambda *_args, **_kwargs: None,
) -> None:
    """Stage future launches only after live task state has been persisted."""
    if deps.prefetch_resume_scans_outside_lock is not None:
        phase_t0 = deps.now()
        try:
            deps.prefetch_resume_scans_outside_lock(nodes)
        except Exception as exc:
            _notify_outer_error(deps, "resume_scan_prefetch_error_outer", exc)
        record_phase("resume_scan_prefetch", phase_t0)
    phase_t0 = deps.now()
    try:
        stage_launch = (
            deps.stage_launch_candidates_background
            or deps.stage_launch_candidates_outside_lock
        )
        stage_launch()
    except Exception as exc:
        _notify_outer_error(deps, "launch_staging_error_outer", exc)
    record_phase("launch_staging", phase_t0)
    phase_t0 = deps.now()
    try:
        deps.stage_migration_candidates_outside_lock(nodes=nodes)
    except Exception as exc:
        _notify_outer_error(deps, "migration_staging_error_outer", exc)
    record_phase("migration_staging", phase_t0)


def _run_state_phase(
    args,
    nodes: list,
    recovered_launching_count: int,
    should_auto_adopt: bool,
    auto_adopt_probe_data: dict | None,
    watch_phase_recorder,
    deps: WatchIterationDeps,
) -> tuple[Any, dict]:
    record_phase = watch_phase_recorder.record

    def record_state_phase(name, *args, **kwargs):
        result = record_phase(name, *args, **kwargs)
        _touch_watcher_progress(deps, f"state:{name}")
        return result

    _touch_watcher_progress(deps, "state_update_and_dispatch_plan")
    main_t0 = deps.now()
    deps.begin_history_batch()
    try:
        with deps.state_lock(purpose="watch:main"):
            phase_t0 = deps.now()
            state = deps.load_state()
            record_state_phase("load_state", phase_t0)
            nodes[:] = deps.watch_capacity_samples(consume=True)
            running_probe_results, running_probe_ids, terminal_diagnostics = (
                deps.take_watch_running_probes(state)
            )
            artifact_probes = deps.watch_artifact_probe_snapshot()
            watch_state = deps.run_watch_state_phase(
                state,
                nodes,
                recovered_launching_count=recovered_launching_count,
                running_probe_results=running_probe_results,
                running_probe_ids=running_probe_ids,
                eta_tail_outputs=None,
                eta_tail_ids=None,
                terminal_diagnostics=terminal_diagnostics,
                should_auto_adopt=should_auto_adopt,
                auto_adopt_probe_data=auto_adopt_probe_data,
                defer_launches=deps.defer_launch_outside_lock,
                record_phase=record_state_phase,
                deps=deps.watch_state_phase_deps(),
                defer_eta_refresh=True,
                artifact_probes=artifact_probes,
            )
    finally:
        deps.end_history_batch()
    record_phase("watch_main_total", main_t0)
    return watch_state, state


def _notify_watch_outputs(
    watch_state,
    state: dict,
    nodes: list,
    events: list,
    qcount: int,
    watch_phase_recorder,
    deps: WatchIterationDeps,
) -> None:
    if watch_phase_recorder:
        deps.notify("watch_phase_slow", watch_phase_recorder.payload(), feishu_enabled=False)
    if watch_state.recovered_launching_count:
        deps.notify(
            "launching_state_recovered",
            {"reverted_count": watch_state.recovered_launching_count},
            feishu_enabled=False,
        )
    if watch_state.recovered_queued_live_count:
        deps.notify(
            "queued_live_state_recovered",
            {"recovered_count": watch_state.recovered_queued_live_count},
            feishu_enabled=False,
        )
    deps.notify_terminal_transitions(
        watch_state.newly_done,
        watch_state.newly_crashed,
        notify_fn=deps.notify,
        compact_task_payload_fn=deps.compact_task_event_payload,
    )
    for payload in watch_state.crash_forensics:
        deps.notify("crash_forensics", payload, feishu_enabled=False)
    for payload in watch_state.oom_forensics:
        deps.notify("oom_forensics", payload, feishu_enabled=False)
    for payload in watch_state.resource_evictions:
        deps.notify("resource_pressure_evicted", payload, feishu_enabled=False)
    deps.notify_dispatch_events(
        events,
        notify_fn=deps.notify,
        compact_task_payload_fn=deps.compact_task_event_payload,
    )
    deps.notify(
        "dispatch_cycle",
        deps.dispatch_cycle_log_payload(state, nodes, events, qcount),
        feishu_enabled=False,
    )
    try:
        deps.sync_completed_results_outside_lock()
    except Exception as exc:
        _notify_outer_error(deps, "result_sync_error_outer", exc)
    for task in watch_state.auto_adopted:
        deps.notify("task_auto_adopted", deps.compact_task_event_payload(task))
    for batch in watch_state.batch_completions:
        deps.notify("batch_complete", batch)
    if watch_state.archived_count:
        deps.notify(
            "archived_terminal_tasks",
            {"count": watch_state.archived_count, "age_days": deps.archive_age_days},
            feishu_enabled=False,
        )


def _emit_watcher_tick(args, nodes: list, deps: WatchIterationDeps) -> None:
    me = json.loads(deps.read_watcher_state_text()) if deps.watcher_state_exists() else {}
    tick = deps.plan_watcher_tick(
        me,
        now=deps.now(),
        pid=deps.getpid(),
        interval=getattr(args, "interval", 60),
        heartbeat=getattr(args, "heartbeat", 3600),
        resource_log_interval=getattr(args, "resource_log_interval", deps.resource_log_interval_s),
    )
    me = tick.state
    if tick.emit_resource_log:
        with deps.state_lock(shared=True, purpose="watch:resource-accounting-snapshot"):
            state = deps.load_state()
        deps.notify(
            "node_cpu_accounting",
            deps.resource_accounting_payload(state, nodes),
            feishu_enabled=False,
        )
    if tick.emit_heartbeat:
        with deps.state_lock(shared=True, purpose="watch:heartbeat-snapshot"):
            state = deps.load_state()
        deps.notify("heartbeat", deps.build_heartbeat_payload(state, nodes))
    if tick.dirty:
        try:
            deps.write_watcher_state_text(json.dumps(me))
        except Exception:
            pass


def _record_eta_lifecycle(watch_state, state: dict, deps: WatchIterationDeps) -> None:
    """Capture launch/terminal ETA records without holding scheduler state_lock."""
    targets = [
        task for task in state.get("tasks", [])
        if task.get("status") == "running"
    ]
    targets.extend(watch_state.newly_done)
    targets.extend(watch_state.newly_crashed)
    try:
        result = deps.record_eta_analysis_tasks(
            targets,
            include_periodic=False,
        ) or {}
    except Exception as exc:
        _notify_outer_error(deps, "eta_analysis_log_error", exc)
        return
    errors = result.get("errors") or []
    if errors:
        deps.notify(
            "eta_analysis_log_error",
            {"count": len(errors), "errors": errors[:5]},
            feishu_enabled=False,
        )


def run_watch_iteration(args, *, deps: WatchIterationDeps) -> None:
    """Run one watcher probe/update/notify heartbeat cycle."""
    if _skip_for_dispatch_intent(args, deps, phase="start"):
        _touch_watcher_progress(deps, "dispatch_intent_wait")
        return

    _touch_watcher_progress(deps, "preflight")
    deps.start_watch_capacity_probes()
    deps.start_watch_running_probes()
    deps.start_watch_artifact_probes()
    watch_phase_recorder = deps.watch_phase_recorder_factory(deps.watch_phase_warn_s)
    recovered_launching_count = _run_outside_lock_preflight(
        deps,
        record_phase=watch_phase_recorder.record,
    )
    if _skip_for_dispatch_intent(args, deps, phase="before_state_lock"):
        _touch_watcher_progress(deps, "dispatch_intent_wait")
        return
    nodes = deps.watch_capacity_samples()
    auto_adopt_probe_data = deps.poll_watch_auto_adopt(nodes)
    watch_state, state = _run_state_phase(
        args,
        nodes,
        recovered_launching_count,
        auto_adopt_probe_data is not None,
        auto_adopt_probe_data,
        watch_phase_recorder,
        deps,
    )
    shadow_dir = getattr(args, "cpu_shadow_dir", None)
    if shadow_dir:
        try:
            publish_cpu_shadow(shadow_dir, state, nodes, now=deps.now())
        except OSError as exc:
            _notify_outer_error(deps, "cpu_shadow_publish_error", exc)
    try:
        deps.flush_pending_history_updates()
    except Exception as exc:
        _notify_outer_error(deps, "history_batch_flush_error_outer", exc)

    _touch_watcher_progress(deps, "launching")
    events = watch_state.events
    qcount = watch_state.qcount
    had_deferred_launches = any(event.get("type") == "launch_intent" for event in events)
    events = deps.execute_deferred_launches(
        events,
        mark_notified_launch=True,
        progress_fn=lambda _progress: _touch_watcher_progress(deps, "launching"),
    )
    if had_deferred_launches:
        state = deps.load_state_shared_snapshot("watch:post-launch-snapshot")

    _record_eta_lifecycle(watch_state, state, deps)

    _touch_watcher_progress(deps, "eta_refresh_background")
    phase_t0 = deps.now()
    try:
        eta_started = bool(
            any(task.get("status") == "running" for task in state.get("tasks", []))
            and deps.eta_refresh_due(state)
            and deps.start_eta_refresh_background()
        )
    except Exception as exc:
        eta_started = False
        _notify_outer_error(deps, "eta_refresh_background_start_error", exc)
    watch_phase_recorder.record(
        "eta_refresh_background_start",
        phase_t0,
        started=eta_started,
    )

    _touch_watcher_progress(deps, "staging")
    staging_nodes = deepcopy(nodes)
    deps.request_watch_staging(lambda: _run_outside_lock_staging(staging_nodes, deps))

    _touch_watcher_progress(deps, "notifications_and_sync")
    _notify_watch_outputs(
        watch_state,
        state,
        nodes,
        events,
        qcount,
        watch_phase_recorder,
        deps,
    )
    _touch_watcher_progress(deps, "claim_maintenance")
    deps.tend_claims_for_watch()
    _emit_watcher_tick(args, nodes, deps)
    _touch_watcher_progress(deps, "sleeping")

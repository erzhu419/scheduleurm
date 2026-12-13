from __future__ import annotations

import sys
from threading import Lock, Thread
from time import monotonic
from typing import Any, Mapping


def _ns(namespace: Mapping[str, Any], name: str) -> Any:
    return namespace[name]


def build_watch_loop_runtime_exports(namespace: dict[str, Any]) -> dict[str, Any]:
    adopt_lock = Lock()
    adopt_worker = None
    adopt_result = None
    adopt_started_at = float("-inf")
    staging_lock = Lock()
    staging_worker = None
    claim_lock = Lock()
    claim_worker = None
    exports: dict[str, Any] = {
        "WATCHER_STATE": _ns(namespace, "STATE_DIR") / ".watcher_state.json",
    }

    def _env_smoke_deps():
        return _ns(namespace, "_build_env_smoke_deps")(namespace)

    def _smoke_test_envs():
        return _ns(namespace, "_smoke_test_envs_impl")(
            deps=_ns(namespace, "_env_smoke_deps")(),
        )

    def _smoke_test_envs_enabled() -> bool:
        return _ns(namespace, "_smoke_test_envs_enabled_impl")(_ns(namespace, "os").environ)

    def _post_reboot_triage_announce():
        try:
            with open("/proc/uptime") as handle:
                uptime_s = float(handle.read().split()[0])
        except Exception:
            return
        if uptime_s > _ns(namespace, "REBOOT_DETECT_WINDOW_S"):
            return
        try:
            with _ns(namespace, "state_lock")():
                state = _ns(namespace, "load_state")()
            affected = [
                t for t in state["tasks"]
                if t.get("status") == "running"
                and (t.get("node") or t.get("assigned_node")) == "local"
            ]
        except Exception:
            affected = []
        _ns(namespace, "notify")(
            "post_reboot_triage",
            {
                "uptime_s": int(uptime_s),
                "local_running_pre_reboot": len(affected),
                "affected_ids": [t["id"] for t in affected[:20]],
                "note": (
                    "local box rebooted; all listed tasks have stale PIDs and will be flagged "
                    "as crashed in the first dispatch cycle, then auto-requeued. Tasks with "
                    "--resume-flag set resume from latest ckpt; --allow-no-resume tasks restart "
                    "from step 0. Remote-node tasks are unaffected (setsid kept them alive)."
                ),
            },
            feishu_enabled=False,
        )

    def _claim_tending_deps():
        return _ns(namespace, "_build_claim_tending_deps")(namespace)

    def _renew_claims() -> None:
        try:
            with _ns(namespace, "state_lock")(shared=True, purpose="watch:claim-renew-snapshot"):
                cur_state = _ns(namespace, "load_state")()
            deps = _ns(namespace, "_claim_tending_deps")()
            stale_ids = deps.stale_claim_task_ids

            def still_stale(claims, **kwargs):
                ids = stale_ids(claims, **kwargs)
                if not ids:
                    return []
                # Enumeration can overlap the next dispatch. Never release a
                # claim that has become active since the worker's snapshot.
                with _ns(namespace, "state_lock")(shared=True, purpose="watch:claim-recheck"):
                    active = {t["id"] for t in _ns(namespace, "load_state")().get("tasks", [])
                              if t.get("status") in ("launching", "running")}
                return [tid for tid in ids if tid not in active]

            deps.stale_claim_task_ids = still_stale
            _ns(namespace, "_tend_scheduler_claims")(
                cur_state.get("tasks", []),
                _ns(namespace, "NODES"),
                deps=deps,
            )
        except Exception as exc:
            _ns(namespace, "notify")(
                "claims_tend_outer_error",
                {"error": str(exc)[:200]},
                feishu_enabled=False,
            )

    def _tend_claims_for_watch() -> None:
        nonlocal claim_worker
        with claim_lock:
            if claim_worker is not None and claim_worker.is_alive():
                return
            claim_worker = Thread(target=_renew_claims, name="scheduleurm-claim-maintenance", daemon=True)
            claim_worker.start()

    def cmd_watch(args):
        try:
            with _ns(namespace, "watcher_lifetime_lock")(timeout_s=0, purpose="watch:lifetime"):
                return _ns(namespace, "_cmd_watch_locked")(args)
        except _ns(namespace, "SchedulerLockTimeout") as exc:
            sys.exit(str(exc))

    def _watch_command_deps():
        return _ns(namespace, "_build_watch_command_deps")(namespace)

    def _cmd_watch_locked(args):
        return _ns(namespace, "_cmd_watch_locked_impl")(
            args,
            deps=_ns(namespace, "_watch_command_deps")(),
        )

    def _watch_iteration(args):
        return _ns(namespace, "_run_watch_iteration")(
            args,
            deps=_ns(namespace, "_watch_iteration_deps")(),
        )

    def _poll_watch_auto_adopt(nodes):
        nonlocal adopt_worker, adopt_result, adopt_started_at
        names = {n["name"] for n in nodes if n.get("alive") and n.get("name")}

        def collect(started):
            nonlocal adopt_result
            try:
                data = _ns(namespace, "_collect_external_task_probe_data")(eligible_node_names=names)
                with adopt_lock:
                    adopt_result = (started, data)
            except Exception as exc:
                _ns(namespace, "notify")(
                    "auto_adopt_probe_error_outer", {"error": str(exc)[:200]}, feishu_enabled=False,
                )

        with adopt_lock:
            now = monotonic()
            ready, adopt_result = adopt_result, None
            if (names and now - adopt_started_at >= _ns(namespace, "AUTO_ADOPT_INTERVAL_S")
                    and (adopt_worker is None or not adopt_worker.is_alive())):
                adopt_started_at = now
                adopt_worker = Thread(target=collect, args=(now,), name="scheduleurm-auto-adopt", daemon=True)
                adopt_worker.start()
        return ready[1] if ready and now - ready[0] <= 120 else None

    def _request_watch_staging(work):
        nonlocal staging_worker
        with staging_lock:
            if staging_worker is not None and staging_worker.is_alive():
                return False
            staging_worker = Thread(target=work, name="scheduleurm-watch-staging", daemon=True)
            staging_worker.start()
            return True

    def _watch_iteration_deps():
        return _ns(namespace, "_build_watch_iteration_deps")(namespace)

    exports.update({
        "_env_smoke_deps": _env_smoke_deps,
        "_smoke_test_envs": _smoke_test_envs,
        "_smoke_test_envs_enabled": _smoke_test_envs_enabled,
        "_post_reboot_triage_announce": _post_reboot_triage_announce,
        "_claim_tending_deps": _claim_tending_deps,
        "_tend_claims_for_watch": _tend_claims_for_watch,
        "cmd_watch": cmd_watch,
        "_watch_command_deps": _watch_command_deps,
        "_cmd_watch_locked": _cmd_watch_locked,
        "_watch_iteration": _watch_iteration,
        "_poll_watch_auto_adopt": _poll_watch_auto_adopt,
        "_request_watch_staging": _request_watch_staging,
        "_watch_iteration_deps": _watch_iteration_deps,
    })
    return exports

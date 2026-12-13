"""Per-node liveness observations produced independently of watcher dispatch."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, Thread
from time import monotonic

from .snapshots import pending_terminal_retries


def _launch_attempt(task):
    ticks = task.get("remote_pid_start_ticks") or {}
    return (
        task.get("node"), task.get("started_at"), task.get("launch_token"),
        tuple(task.get("remote_pids") or ()), task.get("remote_pid"),
        dict(ticks) if isinstance(ticks, dict) else ticks,
        task.get("exit_status_token"), task.get("slurm_job_id"),
    )


class WatchRunningProbes:
    def __init__(self):
        self._lock = Lock()
        self._worker = None
        self._ready = {}

    def start(self, *, snapshot, due, probe, diagnose, notify, max_workers):
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return False
            self._worker = Thread(
                target=self._collect,
                args=(snapshot, due, probe, diagnose, notify, max_workers),
                name="scheduleurm-running-probes",
                daemon=True,
            )
            self._worker.start()
            return True

    def _collect(self, snapshot, due, probe, diagnose, notify, max_workers):
        try:
            state = snapshot("watch:running-probe:snapshot")
            should_probe = due(state)
            pending = {} if should_probe else pending_terminal_retries(state)
            by_node = {}
            for task in state.get("tasks", []):
                if task.get("status") == "running" and task.get("id") and (
                    should_probe or task["id"] in pending
                ):
                    # The lease backend already groups by login host and
                    # root. Keep the batch intact for one task-probe RPC.
                    key = "slurm_lease" if task.get("lease_id") else task.get("node")
                    by_node.setdefault(key, []).append(task)
            if not by_node:
                return

            def collect_node(tasks):
                started = monotonic()
                ids = {t["id"] for t in tasks}
                subset = {"tasks": tasks}
                results = probe(subset) if should_probe else {tid: pending[tid] for tid in ids}
                probe_s = monotonic() - started
                diagnostics = diagnose(results, ids, snapshot=subset)
                return {
                    t["id"]: (_launch_attempt(t), started, results[t["id"]], diagnostics.get(t["id"]))
                    for t in tasks if t["id"] in results
                }, probe_s, monotonic() - started

            with ThreadPoolExecutor(max_workers=min(max_workers, len(by_node))) as executor:
                futures = {executor.submit(collect_node, tasks): node for node, tasks in by_node.items()}
                for future in as_completed(futures):
                    node = futures[future]
                    try:
                        observations, probe_s, elapsed_s = future.result()
                    except Exception as exc:
                        notify("watch_running_probe_error", {"node": node, "error": str(exc)[:200]},
                               feishu_enabled=False)
                        continue
                    with self._lock:
                        self._ready.update(observations)
                    per_node = {}
                    for record in observations.values():
                        per_node.setdefault(record[0][0], []).append(record)
                    for name, records in per_node.items():
                        notify("watch_running_probe_node", {
                            "node": name, "tasks": len(records),
                            "probe_s": round(probe_s, 3), "elapsed_s": round(elapsed_s, 3),
                            "unknown": sum(record[2].get("state") == "unknown" for record in records),
                        }, feishu_enabled=False)
        except Exception as exc:
            notify("watch_running_probe_error", {"error": str(exc)[:200]}, feishu_enabled=False)

    def take(self, state):
        with self._lock:
            ready, self._ready = self._ready, {}
        results, diagnostics = {}, {}
        if ready:
            now = monotonic()
            for task in state.get("tasks", []):
                tid = task.get("id")
                if task.get("status") != "running" or tid not in ready:
                    continue
                attempt, started, result, diagnostic = ready[tid]
                if now - started > 180 or attempt != _launch_attempt(task):
                    continue
                results[tid] = result
                if diagnostic is not None:
                    diagnostics[tid] = diagnostic
        return results, set(results), diagnostics

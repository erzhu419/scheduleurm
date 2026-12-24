"""Load-balance migration policy helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


def compute_node_load_seconds(state: dict, *, node_configs: dict) -> dict:
    """Sum ETA seconds for active or pinned future work per known node."""
    loads: dict = {name: 0 for name in node_configs}
    for task in state.get("tasks", []):
        if task.get("auto_adopted"):
            continue
        eta = int(task.get("eta_seconds") or 0)
        if eta <= 0:
            continue
        status = task.get("status")
        if status in ("running", "launching"):
            node = task.get("node")
            if node in loads:
                loads[node] += eta
        elif status == "queued":
            pin = task.get("require_node") or task.get("preferred_node")
            if pin and pin in loads:
                loads[pin] += eta
    return loads


@dataclass(frozen=True)
class MigrationPolicyDeps:
    compute_node_load_seconds: Callable[[dict], dict]
    blocked_nodes_for_task: Callable[[dict], set]
    launch_failed_nodes_for_task: Callable[[dict], set]
    staging_recently_failed: Callable[[str, str], bool]
    can_migrate_to: Callable[[dict, str], bool]
    migration_free_threshold_s: int
    migration_load_ratio: float
    migration_min_source_load_s: int
    migration_min_task_eta_s: int
    migration_cooldown_s: int
    migration_max_per_dispatch: int
    now: Callable[[], float]
    node_configs: Optional[dict] = None
    pick_placement: Optional[Callable[..., tuple | None]] = None
    estimate_node_fit_wait_seconds: Optional[Callable[[dict, dict, dict], int | None]] = None


def _node_config(name: str, deps: MigrationPolicyDeps) -> dict:
    return (deps.node_configs or {}).get(name, {}) or {}


def _node_is_migratable_endpoint(node: dict, deps: MigrationPolicyDeps) -> bool:
    name = node.get("name")
    if not name:
        return False
    cfg = _node_config(name, deps)
    if not node.get("alive"):
        return False
    if node.get("measurement_reservation_active"):
        return False
    if str(node.get("os") or cfg.get("os") or "").lower() == "windows":
        return False
    if node.get("retired") or cfg.get("retired"):
        return False
    if node.get("monitor_only") or cfg.get("monitor_only"):
        return False
    return True


def _node_is_gpu_server(node: dict, cfg: dict) -> bool:
    if cfg.get("max_vram_per_task") == 0:
        return False
    if node.get("gpus"):
        return True
    if cfg.get("slurm_lease_gpus_enabled"):
        return True
    caps = {str(c).lower() for c in (cfg.get("capabilities") or ())}
    return bool(caps & {"cuda", "torch_cuda", "jax_cuda"})


def _target_compatible_with_task(task: dict, target_node: dict, deps: MigrationPolicyDeps) -> bool:
    target_name = target_node["name"]
    cfg = _node_config(target_name, deps)
    allowed_nodes = task.get("allowed_nodes") or []
    if cfg.get("only_when_targeted") and target_name not in allowed_nodes:
        return False
    is_gpu_task = int(task.get("est_vram_mb") or 0) > 0
    if is_gpu_task:
        if cfg.get("max_vram_per_task") == 0:
            return False
        if "gpus" in target_node and not target_node.get("gpus"):
            return False
        project = str(task.get("project") or "")
        blocked_projects = cfg.get("blocked_gpu_projects") or ()
        if project and project in blocked_projects:
            return False
    return True


def _has_live_capacity_telemetry(node: dict, is_gpu_task: bool) -> bool:
    if is_gpu_task:
        return bool(node.get("gpus"))
    return "free_cpu" in node and "free_ram_mb" in node


def _node_fits_task_now(task: dict, node: dict, deps: MigrationPolicyDeps) -> Optional[bool]:
    if deps.pick_placement is None:
        return None
    is_gpu_task = int(task.get("est_vram_mb") or 0) > 0
    if not _has_live_capacity_telemetry(node, is_gpu_task):
        return None
    probe_task = dict(task)
    probe_task.pop("preferred_node", None)
    probe_task.pop("staged_node", None)
    probe_task.pop("require_node", None)
    try:
        return deps.pick_placement(probe_task, [node]) is not None
    except Exception:
        return None


def _migration_candidate_eta(task: dict, deps: MigrationPolicyDeps) -> int | None:
    eta = int(task.get("eta_seconds") or 0)
    if eta < deps.migration_min_task_eta_s:
        return None
    return eta


def _migration_cooldown_active(task: dict, deps: MigrationPolicyDeps) -> bool:
    last_mig_at = float(task.get("migrated_at") or 0)
    return bool(last_mig_at and (deps.now() - last_mig_at) < deps.migration_cooldown_s)


def _base_candidate_allowed(task: dict, source_name: str, target_name: str, deps: MigrationPolicyDeps) -> bool:
    if task.get("status") != "queued":
        return False
    if task.get("require_node"):
        return False
    if task.get("auto_adopted"):
        return False
    if task.get("preferred_node") != source_name:
        return False
    allowed_nodes = task.get("allowed_nodes") or []
    if allowed_nodes and target_name not in allowed_nodes:
        return False
    if target_name in deps.blocked_nodes_for_task(task):
        return False
    if target_name in deps.launch_failed_nodes_for_task(task):
        return False
    if _migration_cooldown_active(task, deps):
        return False
    return True


def _ranked_targets_for_task(
    task: dict,
    state: dict,
    nodes: list,
    loads: dict,
    deps: MigrationPolicyDeps,
) -> list[tuple[str, int, int, bool]]:
    """Return qualifying (target_name, source_load_s, target_load_s, immediate_slot) ranked best-first."""
    source_name = task.get("preferred_node")
    if not source_name or task.get("status") != "queued" or task.get("require_node") or task.get("auto_adopted"):
        return []
    node_by_name = {node.get("name"): node for node in nodes if node.get("name")}
    source_node = node_by_name.get(source_name)
    if source_node is None or not _node_is_migratable_endpoint(source_node, deps):
        return []

    source_load = int(loads.get(source_name, 0) or 0)
    source_fits_now = _node_fits_task_now(task, source_node, deps)
    source_wait_s = 0
    if source_fits_now is False and deps.estimate_node_fit_wait_seconds is not None:
        probe_task = dict(task)
        probe_task.pop("preferred_node", None)
        probe_task.pop("staged_node", None)
        probe_task.pop("require_node", None)
        try:
            wait = deps.estimate_node_fit_wait_seconds(probe_task, source_node, state)
            if wait is not None:
                source_wait_s = max(0, int(wait))
        except Exception:
            source_wait_s = 0

    is_gpu_task = int(task.get("est_vram_mb") or 0) > 0
    ranked = []
    for target_node in nodes:
        target_name = target_node.get("name")
        if not target_name or target_name == source_name:
            continue
        if not _node_is_migratable_endpoint(target_node, deps):
            continue
        if not _base_candidate_allowed(task, source_name, target_name, deps):
            continue
        if not _target_compatible_with_task(task, target_node, deps):
            continue

        target_load = int(loads.get(target_name, 0) or 0)
        target_fits_now = _node_fits_task_now(task, target_node, deps)
        # Multi-GPU / multi-slot awareness: when source cannot currently fit this
        # task but target has an open slot that fits it right now (e.g. GPU1 is
        # idle on a 2-GPU host while GPU0 runs a long job), the effective wait on
        # target is 0s rather than the unrelated card's ETA sum.
        immediate_slot = bool(source_fits_now is False and target_fits_now is True)
        effective_target_load = 0 if immediate_slot else target_load
        effective_source_load = max(source_load, source_wait_s) if immediate_slot else source_load

        if effective_target_load >= deps.migration_free_threshold_s:
            continue
        if effective_source_load < deps.migration_load_ratio * max(effective_target_load, 1):
            continue
        if effective_source_load < deps.migration_min_source_load_s:
            continue

        target_cfg = _node_config(target_name, deps)
        cpu_on_gpu_penalty = 1 if (not is_gpu_task and _node_is_gpu_server(target_node, target_cfg)) else 0
        sort_key = (
            0 if immediate_slot else 1,
            cpu_on_gpu_penalty,
            effective_target_load,
            target_load,
            target_name,
        )
        ranked.append((sort_key, target_name, effective_source_load, effective_target_load, immediate_slot))

    ranked.sort(key=lambda item: item[0])
    return [(t_name, s_load, t_load, imm) for _k, t_name, s_load, t_load, imm in ranked]


def _task_migration_snapshot(task: dict, eta: int) -> dict:
    snapshot = {
        "id": task.get("id"),
        "cwd": task.get("cwd"),
        "ckpt_dir": task.get("ckpt_dir"),
        "cmd": task.get("cmd"),
        "preferred_node": task.get("preferred_node"),
        "signature": task.get("signature"),
        "eta_seconds": eta,
    }
    for key in (
        "est_vram_mb",
        "ram_mb",
        "cpu_cores",
        "project",
        "allowed_nodes",
        "env_spec",
        "stage_excludes",
        "skip_launch_staging",
        "started_at",
    ):
        val = task.get(key)
        if val is not None:
            snapshot[key] = val
    return snapshot


def identify_migration_candidates(
    state: dict,
    nodes: list,
    max_candidates: int = 2,
    *,
    deps: MigrationPolicyDeps,
) -> list:
    """Return up to max_candidates (task_snapshot, target_node) pairs without I/O."""
    if not nodes or len(nodes) < 2:
        return []
    loads = deps.compute_node_load_seconds(state)
    if not loads or len(loads) < 2:
        return []

    eligible = []
    for task in state.get("tasks", []):
        eta = _migration_candidate_eta(task, deps)
        if eta is None:
            continue
        ranked_targets = _ranked_targets_for_task(task, state, nodes, loads, deps)
        if not ranked_targets:
            continue
        task_id = task.get("id")
        chosen_target = None
        for target_name, _s_load, _t_load, _imm in ranked_targets:
            if not deps.staging_recently_failed(task_id, target_name):
                chosen_target = target_name
                break
        if chosen_target is None:
            continue
        eligible.append((eta, _task_migration_snapshot(task, eta), chosen_target))

    eligible.sort(key=lambda item: item[0])
    return [(snapshot, target_name) for _eta, snapshot, target_name in eligible[:max_candidates]]


def consider_migration(
    state: dict,
    nodes: list,
    loads: Optional[dict] = None,
    *,
    deps: MigrationPolicyDeps,
) -> list:
    """Commit migration policy decisions by mutating eligible queued tasks in state."""
    if not nodes or len(nodes) < 2:
        return []
    if loads is None:
        loads = deps.compute_node_load_seconds(state)
    if not loads or len(loads) < 2:
        return []

    candidates = []
    for task in state.get("tasks", []):
        eta = _migration_candidate_eta(task, deps)
        if eta is None:
            continue
        ranked_targets = _ranked_targets_for_task(task, state, nodes, loads, deps)
        if not ranked_targets:
            continue
        candidates.append((eta, task, ranked_targets))
    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0])
    migrated = []
    for _eta, candidate, ranked_targets in candidates:
        if len(migrated) >= deps.migration_max_per_dispatch:
            break
        selected = None
        for entry in ranked_targets:
            target_name = entry[0]
            if deps.can_migrate_to(candidate, target_name):
                selected = entry
                break
        if selected is None:
            continue
        target_name, source_load, target_load, immediate_slot = selected
        old_pref = candidate.get("preferred_node")
        candidate["preferred_node"] = target_name
        candidate["staged_node"] = target_name
        candidate["migrated_from"] = old_pref
        candidate["migrated_at"] = deps.now()
        slot_note = ", immediate-slot" if immediate_slot else ""
        candidate["last_block_reason"] = (
            f"migrated: preferred {old_pref}(load={int(source_load)}s) \u2192 "
            f"{target_name}(load={int(target_load)}s{slot_note}) for load balance"
        )
        migrated.append(candidate["id"])
    return migrated

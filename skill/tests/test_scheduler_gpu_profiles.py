"""Generic user-configured GPU phase-sharing profiles."""
from __future__ import annotations

import json

from skill.scheduler_slurm_lease import backend
from skill.scheduler_slurm_lease.profiles import apply_gpu_profile, retry_gpu_profile


def test_apply_gpu_profile_noop_when_config_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHEDULEURM_GPU_PROFILES_FILE", str(tmp_path / "missing.json"))
    task = {"cmd": "python train.py", "est_vram_mb": 4000}
    apply_gpu_profile(task)
    assert task == {"cmd": "python train.py", "est_vram_mb": 4000}
    assert retry_gpu_profile(task) is task


def test_apply_gpu_profile_matches_user_json_and_exports_threads_env(tmp_path, monkeypatch):
    cfg_path = tmp_path / "gpu_profiles.json"
    cfg_path.write_text(
        json.dumps({
            "profiles": [
                {
                    "cmd_contains": "run_pipeline.py",
                    "gpu_phase_group": "vision-pair",
                    "gpu_phase_peer_mb": 600,
                    "est_vram_mb": 10200,
                    "gpu_step_cpu_cores": 2,
                    "gpu_phase_threads_env": "PIPELINE_THREADS",
                }
            ]
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("SCHEDULEURM_GPU_PROFILES_FILE", str(cfg_path))
    task = {"id": "t1", "cmd": "python run_pipeline.py --shard 1", "cwd": "/work", "est_vram_mb": 2000, "cpu_cores": 6}
    apply_gpu_profile(task)
    assert task["gpu_phase_group"] == "vision-pair"
    assert task["gpu_phase_peer_mb"] == 600
    assert task["est_vram_mb"] == 10200
    assert task["est_vram_mb_explicit"] is True
    assert task["gpu_step_cpu_cores"] == 2
    assert task["gpu_phase_threads_env"] == "PIPELINE_THREADS"

    seen_payload = {}

    def fake_invoke(node, root, bin_dir, args, *, payload, **kwargs):
        seen_payload.update(payload)
        return True, {"ok": True, "pid": 123, "lease_id": "l1", "slurm_job_id": "900", "gpu_idx": 0}, ""

    monkeypatch.setattr(backend, "_invoke_broker", fake_invoke)
    nodes = {
        "node007": {
            "host": "hpc-login",
            "slurm_lease": True,
            "slurm_lease_root": "/remote/.slurm_leases",
            "slurm_lease_gpus_enabled": True,
        }
    }
    deps = backend.SlurmLeaseBackendDeps(
        node_configs=nodes,
        remote_path_for_node=lambda n, p: p,
        apply_node_cmd_rewrites=lambda n, c: c,
        rewrite_command_paths_for_node=lambda n, c: c,
        inject_python_u=lambda c: c,
        maybe_wrap_docker=lambda t, c, cwd: (c, None),
        run_on=lambda *a, **k: (0, "", ""),
        node_launch_extra_env=lambda t: {},
        safe_extra_env_items=lambda env: list(env.items()),
        remember_last_placement=lambda t: None,
        set_current_usage=lambda *a: None,
        task_pids=lambda t: [],
        task_process_groups=lambda t: [],
    )
    task.update(node="node007", gpu_idx=0)
    ok, _msg = backend.SlurmLeaseBackend(deps).launch(task)
    assert ok is True
    assert seen_payload["env"]["PIPELINE_THREADS"] == "2"
    assert seen_payload["env"]["OMP_NUM_THREADS"] == "2"

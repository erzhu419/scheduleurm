from __future__ import annotations

from skill.scheduler_eta.refresh import EtaRefreshDeps, refresh_eta_from_logs


class _EtaTracker:
    @staticmethod
    def compute_eta_seconds(text, *, elapsed_s, fallback_ewma_s, cmd=None):
        if "INLINE" in text:
            return 111
        if "PROGRESS" in text:
            return 200
        if fallback_ewma_s:
            return max(0, int(fallback_ewma_s - elapsed_s))
        return 0

    @staticmethod
    def runtime_projection(text, *, elapsed_s, cmd=None):
        if "INLINE" in text:
            return {
                "source": "inline_eta",
                "eta_s": 111,
                "total_s": int(elapsed_s + 111),
                "current": 4,
                "total_units": 10,
            }
        if "PROGRESS" in text:
            return {
                "source": "progress_rate",
                "eta_s": 200,
                "total_s": int(elapsed_s + 200),
                "current": 8,
                "total_units": 10,
            }
        return None


class _KgEtaTracker(_EtaTracker):
    @staticmethod
    def compute_eta_seconds(text, *, elapsed_s, fallback_ewma_s, cmd=None):
        return 300 if "KG_INNER" in text else _EtaTracker.compute_eta_seconds(
            text, elapsed_s=elapsed_s, fallback_ewma_s=fallback_ewma_s, cmd=cmd)

    @staticmethod
    def runtime_projection(text, *, elapsed_s, cmd=None):
        if "KG_INNER" in text:
            return {
                "source": "kg_inner_progress",
                "eta_s": 300,
                "total_s": int(elapsed_s + 300),
                "current": 1400,
                "total_units": 2000,
                "stage": 13,
                "total_stages": 20,
                "base_step_s": 69.0,
                "future_eval_count": 2,
            }
        return _EtaTracker.runtime_projection(text, elapsed_s=elapsed_s, cmd=cmd)


def _task(task_id, **overrides):
    task = {
        "id": task_id,
        "status": "running",
        "node": "n1",
        "signature": f"sig/{task_id}",
        "started_at": 100.0,
        "cmd": "python train.py",
    }
    task.update(overrides)
    return task


def _deps(
    *,
    by_node=None,
    pure_ewma=None,
    history=None,
    runtime_total_by_id=None,
    tail_outputs=None,
    bapr_projection=None,
    now=1000.0,
    calls=None,
    eta_tracker=None,
):
    by_node = by_node or {}
    pure_ewma = pure_ewma or []
    history = history or {}
    runtime_total_by_id = runtime_total_by_id or {}
    calls = calls if calls is not None else []
    eta_tracker = eta_tracker if eta_tracker is not None else _EtaTracker()

    def apply_projection(task, projection):
        calls.append(("apply_projection", task["id"], projection))
        if not projection:
            return
        task["runtime_total_s_est"] = projection.get("total_s")
        task["runtime_eta_s_est"] = projection.get("eta_s")
        task["runtime_current_unit"] = projection.get("current")
        task["runtime_total_units"] = projection.get("total_units")
        task["runtime_est_source"] = projection.get("source")

    return EtaRefreshDeps(
        load_eta_tracker_module=lambda: eta_tracker,
        load_runtime_history=lambda: {"loaded": True},
        runtime_history_closest_index=lambda history_obj: {"index": True},
        eta_tail_targets=lambda state: (by_node, pure_ewma),
        history_get=lambda sig: history.get(sig),
        runtime_total_history_s=lambda task, **kwargs: runtime_total_by_id.get(task["id"], 0),
        effective_elapsed_s=lambda task: float(task.get("elapsed", 0)),
        history_fallback_eta_seconds=lambda ewma, elapsed: (
            (1800, True) if ewma and elapsed > ewma else (max(0, int(ewma - elapsed)), False)
        ),
        eta_tail_outputs_by_node=lambda targets: tail_outputs if tail_outputs is not None else {},
        last_progress_line=lambda text: next(
            (line for line in reversed(text.splitlines()) if "PROGRESS" in line or "INLINE" in line),
            None,
        ),
        bapr_batch_projection=lambda task, text, elapsed: bapr_projection.get(task["id"]) if bapr_projection else None,
        apply_runtime_projection=apply_projection,
        eta_confidence_for_source=lambda source: "high" if source == "inline_eta" else "medium",
        now=lambda: now,
    )


def test_no_log_task_uses_runtime_history_fallback_and_clears_probe_error():
    task = _task("nolog", log_path=None, elapsed=100, eta_probe_error="old")
    state = {"tasks": [task]}

    refresh_eta_from_logs(
        state,
        deps=_deps(
            pure_ewma=[task],
            runtime_total_by_id={"nolog": 1000},
            now=1234.0,
        ),
    )

    assert task["eta_seconds"] == 900
    assert task["eta_source"] == "runtime_history_fallback"
    assert task["eta_confidence"] == "low"
    assert task["eta_updated_at"] == 1234
    assert task["eta_log_bytes"] == 0
    assert "eta_probe_error" not in task


def test_no_history_fallback_clears_stale_source_and_says_history_is_missing():
    task = _task(
        "nohistory",
        log_path=None,
        elapsed=100,
        eta_source="duration_ewma_fallback",
        eta_confidence="low",
    )

    refresh_eta_from_logs(
        {"tasks": [task]},
        deps=_deps(pure_ewma=[task]),
    )

    assert task["eta_seconds"] == 0
    assert "eta_source" not in task
    assert "eta_confidence" not in task
    assert task["eta_detail"] == (
        "no scheduler log_path and no runtime history fallback"
    )


def test_marker_tail_updates_eta_projection_progress_line_and_detail():
    task = _task("t-prog", log_path="/tmp/t.log", elapsed=800)
    state = {"tasks": [task]}
    output = "===ETA_LOG_t-prog===\nnoise\nPROGRESS 8/10\n"
    calls = []

    refresh_eta_from_logs(
        state,
        tail_outputs={"n1": output},
        deps=_deps(by_node={"n1": [(task, "/tmp/t.log")]}, calls=calls),
    )

    assert task["eta_seconds"] == 200
    assert task["eta_source"] == "progress_rate"
    assert task["eta_confidence"] == "medium"
    assert task["last_progress_line"] == "PROGRESS 8/10"
    assert task["runtime_total_s_est"] == 1000
    assert task["runtime_est_source"] == "progress_rate"
    assert task["eta_detail"] == "parsed progress_rate from scheduler log tail"
    assert calls[0][0] == "apply_projection"


def test_inline_projection_source_gets_high_confidence():
    task = _task("t-inline", log_path="/tmp/t.log", elapsed=50)
    output = "===ETA_LOG_t-inline===\nINLINE eta line\n"

    refresh_eta_from_logs(
        {"tasks": [task]},
        tail_outputs={"n1": output},
        deps=_deps(by_node={"n1": [(task, "/tmp/t.log")]}),
    )

    assert task["eta_seconds"] == 111
    assert task["eta_source"] == "inline_eta"
    assert task["eta_confidence"] == "high"
    assert task["eta_detail"] == "parsed inline_eta from scheduler log tail"


def test_real_json_projection_replaces_hist_and_records_auditable_progress():
    import json
    from skill import eta_tracker

    task = _task("json-train", log_path="/tmp/t.log", elapsed=700)
    tail = "SCHEDULEURM_ETA_TOTAL_UNITS=20000\n" + "\n".join(
        json.dumps({"continuation_updates": current, "elapsed_seconds": stamp})
        for current, stamp in ((1000, 391), (2000, 491), (3000, 591)))
    output = "===ETA_LOG_json-train===\n" + tail
    refresh_eta_from_logs(
        {"tasks": [task]}, tail_outputs={"n1": output},
        deps=_deps(by_node={"n1": [(task, "/tmp/t.log")]},
                   runtime_total_by_id={"json-train": 4000}, eta_tracker=eta_tracker))

    assert task["eta_seconds"] == 1700
    assert task["eta_source"] == "progress_window"
    assert task["runtime_total_units"] == 20000
    assert task["runtime_current_unit"] == 3000
    assert "continuation_updates=3000/20000" in task["last_progress_line"]
    assert "0.100s/update" in task["eta_detail"]


def test_bapr_projection_overrides_tracker_projection_and_detail():
    task = _task("bapr", log_path="/tmp/b.log", elapsed=100)
    projection = {
        "source": "bapr_seed_batch",
        "eta_s": 321,
        "total_s": 421,
        "completed_seeds": 3,
        "seed_count": 8,
    }

    refresh_eta_from_logs(
        {"tasks": [task]},
        tail_outputs={"n1": "===ETA_LOG_bapr===\nPROGRESS but BAPR wins\n"},
        deps=_deps(
            by_node={"n1": [(task, "/tmp/b.log")]},
            bapr_projection={"bapr": projection},
        ),
    )

    assert task["eta_seconds"] == 321
    assert task["eta_source"] == "bapr_seed_batch"
    assert task["eta_detail"].endswith("completed_seeds=3/8")


def test_kg_projection_prefers_mature_live_model_over_stale_history():
    task = _task("kg", log_path="/tmp/kg.log", elapsed=800)

    refresh_eta_from_logs(
        {"tasks": [task]},
        tail_outputs={"n1": "===ETA_LOG_kg===\nKG_INNER\n"},
        deps=_deps(
            by_node={"n1": [(task, "/tmp/kg.log")]},
            runtime_total_by_id={"kg": 1500},
            eta_tracker=_KgEtaTracker(),
        ),
    )

    assert task["eta_seconds"] == 300
    assert task["eta_source"] == "kg_inner_progress"
    assert task["runtime_eta_s_est"] == 300
    assert task["runtime_total_s_est"] == 1100
    assert "history_floor" not in task["eta_detail"]


def test_probe_failure_sets_error_and_uses_fallback_only_when_eta_missing():
    missing = _task("missing", log_path="/tmp/m.log", elapsed=100)
    existing = _task("existing", log_path="/tmp/e.log", elapsed=100, eta_seconds=77)

    refresh_eta_from_logs(
        {"tasks": [missing, existing]},
        tail_outputs={"n1": None},
        deps=_deps(
            by_node={"n1": [(missing, "/tmp/m.log"), (existing, "/tmp/e.log")]},
            history={"sig/missing": {"dur_s_ewma": 600}, "sig/existing": {"dur_s_ewma": 600}},
        ),
    )

    assert missing["eta_seconds"] == 500
    assert missing["eta_source"] == "duration_ewma_fallback"
    assert missing["eta_probe_error"].startswith("log tail probe failed")
    assert existing["eta_seconds"] == 77
    assert existing["eta_probe_error"].startswith("log tail probe failed")


def test_partial_batch_failure_preserves_failed_tasks_eta_without_discarding_success():
    success = _task('success', log_path='/tmp/s.log', elapsed=100)
    failed = _task('failed', log_path='/tmp/f.log', elapsed=100, eta_seconds=321, eta_source='progress_window')
    refresh_eta_from_logs({'tasks': [success, failed]}, tail_outputs={'n1': '===ETA_LOG_success===\nPROGRESS\n'},
                          deps=_deps(by_node={'n1': [(success, '/tmp/s.log'), (failed, '/tmp/f.log')]}))
    assert success['eta_seconds'] == 200
    assert 'eta_probe_error' not in success
    assert failed['eta_seconds'] == 321
    assert failed['eta_source'] == 'progress_window'
    assert failed['eta_probe_error'].startswith('log tail probe failed')


def test_unknown_contract_phase_clears_old_completed_progress_without_finishing_job():
    from skill import eta_tracker
    task = _task('phase', log_path='/tmp/p.log', elapsed=300, eta_source='progress_window',
                 eta_confidence='medium', runtime_est_source='progress_window',
                 runtime_current_unit=100, runtime_total_units=100, runtime_total_s_est=300,
                 runtime_eta_s_est=0, runtime_unit_s_est=3, last_progress_line='epoch=100/100')
    tail = ('===ETA_LOG_phase===\nSCHEDULEURM_PROGRESS {"current":0,"total":3,'
            '"phase":"evaluation","phase_index":2,"phase_count":3,"elapsed_seconds":0}\n'
            '1/1 [00:10<00:00, 1.00it/s]\n')
    refresh_eta_from_logs({'tasks': [task]}, tail_outputs={'n1': tail},
                          deps=_deps(by_node={'n1': [(task, '/tmp/p.log')]}, eta_tracker=eta_tracker))
    assert task['status'] == 'running'
    assert task['eta_seconds'] == 0
    assert 'eta_source' not in task
    assert 'runtime_current_unit' not in task
    assert 'runtime_total_units' not in task
    assert 'last_progress_line' not in task


def test_probed_task_ids_filter_skips_unprobed_tasks():
    probed = _task("probed", log_path="/tmp/p.log", elapsed=10)
    skipped = _task("skipped", log_path="/tmp/s.log", elapsed=10)

    refresh_eta_from_logs(
        {"tasks": [probed, skipped]},
        tail_outputs={
            "n1": (
                "===ETA_LOG_probed===\nPROGRESS yes\n"
                "===ETA_LOG_skipped===\nPROGRESS no\n"
            )
        },
        probed_task_ids={"probed"},
        deps=_deps(by_node={"n1": [(probed, "/tmp/p.log"), (skipped, "/tmp/s.log")]}),
    )

    assert probed["eta_seconds"] == 200
    assert "eta_seconds" not in skipped


def test_progress_series_tracks_structured_progress_without_elapsed_seconds():
    from skill import eta_tracker

    task = _task("t-step", log_path="/tmp/step.log", elapsed=1200)
    state = {"tasks": [task]}

    # Poll 1: single SCHEDULEURM_PROGRESS without elapsed_seconds records baseline and displays progress.
    out1 = '===ETA_LOG_t-step===\nSCHEDULEURM_PROGRESS {"loss": 0.3, "step": 71, "total": 128}\n'
    refresh_eta_from_logs(
        state,
        tail_outputs={"n1": out1},
        deps=_deps(by_node={"n1": [(task, "/tmp/step.log")]}, now=1000.0, eta_tracker=eta_tracker),
    )
    assert task["runtime_current_unit"] == 71
    assert task["runtime_total_units"] == 128
    assert len(task["eta_progress_samples"]) == 1

    # Poll 2: 60s later, step moved to 75 -> 15s/step -> (128 - 75) * 15 = 795s.
    task["elapsed"] = 1260
    out2 = '===ETA_LOG_t-step===\nSCHEDULEURM_PROGRESS {"loss": 0.2, "step": 75, "total": 128}\n'
    refresh_eta_from_logs(
        state,
        tail_outputs={"n1": out2},
        deps=_deps(by_node={"n1": [(task, "/tmp/step.log")]}, now=1060.0, eta_tracker=eta_tracker),
    )
    assert task["eta_source"] == "observed_progress_window"
    assert task["eta_seconds"] == 795
    assert task["runtime_current_unit"] == 75
    assert task["runtime_total_units"] == 128


def test_progress_series_trims_startup_outlier_and_ignores_resume_base():
    from skill import eta_tracker

    # Job resumed from checkpoint at step 60/100; first interval took 200s (compile),
    # then steady-state is 10s/step.
    task = _task("t-resumed", log_path="/tmp/r.log", elapsed=50)
    state = {"tasks": [task]}
    polls = [
        (1000.0, 50, 60),
        (1200.0, 250, 61),   # 200s compile/startup outlier
        (1220.0, 270, 63),   # 10s/step
        (1240.0, 290, 65),   # 10s/step
    ]
    for now_ts, elapsed, step in polls:
        task["elapsed"] = elapsed
        out = f'===ETA_LOG_t-resumed===\nstep {step}/100\n'
        refresh_eta_from_logs(
            state,
            tail_outputs={"n1": out},
            deps=_deps(by_node={"n1": [(task, "/tmp/r.log")]}, now=now_ts, eta_tracker=eta_tracker),
        )
    # Outlier trimmed: rate uses (61->65 in 40s = 10s/step), NOT 65/290s or 240s/5.
    assert task["eta_source"] == "observed_progress_window"
    assert task["eta_seconds"] == 350

    # Mid-step attach outlier (artificially short first interval 5s, steady-state 100s/step)
    # is also trimmed once steady-state intervals exist.
    mid = _task("t-mid", log_path="/tmp/m.log", elapsed=5000)
    mid_state = {"tasks": [mid]}
    for now_ts, elapsed, step in (
        (2000.0, 5000, 72),
        (2005.0, 5005, 73),   # 5s artificially short mid-step attach
        (2105.0, 5105, 74),   # 100s/step
        (2205.0, 5205, 75),   # 100s/step
    ):
        mid["elapsed"] = elapsed
        out = f'===ETA_LOG_t-mid===\nSCHEDULEURM_PROGRESS {{"step": {step}, "total": 100}}\n'
        refresh_eta_from_logs(
            mid_state,
            tail_outputs={"n1": out},
            deps=_deps(by_node={"n1": [(mid, "/tmp/m.log")]}, now=now_ts, eta_tracker=eta_tracker),
        )
    assert mid["eta_source"] == "observed_progress_window"
    assert mid["eta_seconds"] == 2500


def test_progress_file_and_artifact_blocks_produce_live_eta_over_inner_tqdm():
    from skill import eta_tracker

    task = _task("t-pf", log_path="/tmp/pf.log", elapsed=60)
    state = {"tasks": [task]}
    inner_tqdm = "90/100 [00:09<00:01, 10.0it/s]\n"
    out1 = (
        "===ETA_LOG_t-pf===\n"
        "===ETA_PROGRESS_FILE===\n"
        '{"current": 2, "total": 10, "unit": "episode"}\n'
        "===ETA_PROGRESS_FILE_END===\n"
        + inner_tqdm
    )
    refresh_eta_from_logs(
        state,
        tail_outputs={"n1": out1},
        deps=_deps(by_node={"n1": [(task, "/tmp/pf.log")]}, now=2000.0, eta_tracker=eta_tracker),
    )
    assert task["runtime_current_unit"] == 2
    assert task["runtime_total_units"] == 10
    assert task.get("eta_source") != "tqdm"

    task["elapsed"] = 180
    out2 = (
        "===ETA_LOG_t-pf===\n"
        "===ETA_PROGRESS_FILE===\n"
        '{"current": 4, "total": 10, "unit": "episode"}\n'
        "===ETA_PROGRESS_FILE_END===\n"
        + inner_tqdm
    )
    refresh_eta_from_logs(
        state,
        tail_outputs={"n1": out2},
        deps=_deps(by_node={"n1": [(task, "/tmp/pf.log")]}, now=2120.0, eta_tracker=eta_tracker),
    )
    assert task["eta_source"] == "progress_file_window"
    assert task["eta_seconds"] == 360

    # Artifact counting from 0 -> 2 over 100s yields 400s remaining for 10 total.
    art_task = _task("t-art", log_path="", elapsed=10)
    art_state = {"tasks": [art_task]}
    a1 = '===ETA_LOG_t-art===\n===ETA_ARTIFACT_PROGRESS===\n{"current": 0, "total": 10, "unit": "artifact"}\n===ETA_ARTIFACT_PROGRESS_END===\n'
    a2 = '===ETA_LOG_t-art===\n===ETA_ARTIFACT_PROGRESS===\n{"current": 2, "total": 10, "unit": "artifact"}\n===ETA_ARTIFACT_PROGRESS_END===\n'
    refresh_eta_from_logs(
        art_state,
        tail_outputs={"n1": a1},
        deps=_deps(by_node={"n1": [(art_task, "")]}, now=3000.0, eta_tracker=eta_tracker),
    )
    art_task["elapsed"] = 110
    refresh_eta_from_logs(
        art_state,
        tail_outputs={"n1": a2},
        deps=_deps(by_node={"n1": [(art_task, "")]}, now=3100.0, eta_tracker=eta_tracker),
    )
    assert art_task["eta_source"] == "artifact_progress"
    assert art_task["eta_seconds"] == 400


def test_inner_loop_counter_reset_disables_naive_progress_rate():
    from skill import eta_tracker

    task = _task("t-inner", log_path="/tmp/in.log", elapsed=300)
    state = {"tasks": [task]}
    for now_ts, elapsed, cur in ((1000.0, 300, 15), (1060.0, 360, 20), (1120.0, 420, 2)):
        task["elapsed"] = elapsed
        out = f"===ETA_LOG_t-inner===\n( {cur}/21 done )\n"
        refresh_eta_from_logs(
            state,
            tail_outputs={"n1": out},
            deps=_deps(by_node={"n1": [(task, "/tmp/in.log")]}, now=now_ts, eta_tracker=eta_tracker),
        )
    assert task["eta_progress_resets"] == 1
    assert task["eta_seconds"] == 0
    assert "inner-loop progress reset detected" in task["eta_detail"]
    assert "eta_source" not in task


def test_slow_step_zero_wait_bootstrap_upgrades_to_window_on_second_sample():
    from skill import eta_tracker, tui

    # Fresh run starting from step=1 -> step=32 over 64000s (2000s/step), no resume_from.
    task = _task("t-slow", log_path="/tmp/slow.log", elapsed=64000)
    state = {"tasks": [task]}
    out1 = (
        '===ETA_LOG_t-slow===\n'
        'SCHEDULEURM_PROGRESS {"step": 1, "total": 128}\n'
        'SCHEDULEURM_PROGRESS {"step": 32, "total": 128}\n'
    )
    refresh_eta_from_logs(
        state,
        tail_outputs={"n1": out1},
        deps=_deps(by_node={"n1": [(task, "/tmp/slow.log")]}, now=5000.0, eta_tracker=eta_tracker),
    )
    assert task["eta_source"] == "observed_progress_bootstrap"
    assert task["eta_seconds"] == (128 - 32) * 2000
    assert tui._fmt_eta(task, {}) == "~53.3h live 32/128"

    # Once step=33 arrives 1000s later, seamlessly switches to windowed rate.
    task["elapsed"] = 65000
    out2 = out1 + 'SCHEDULEURM_PROGRESS {"step": 33, "total": 128}\n'
    refresh_eta_from_logs(
        state,
        tail_outputs={"n1": out2},
        deps=_deps(by_node={"n1": [(task, "/tmp/slow.log")]}, now=6000.0, eta_tracker=eta_tracker),
    )
    assert task["eta_source"] == "observed_progress_window"
    assert task["eta_seconds"] == (128 - 33) * 1000

    # Meanwhile a resumed task waiting for sample #2 surfaces "? live 60/128" instead of hiding progress.
    resumed = _task("t-res", log_path="/tmp/res.log", elapsed=5000, resume_from="/ckpt/step60.pt")
    res_state = {"tasks": [resumed]}
    out_r = '===ETA_LOG_t-res===\nSCHEDULEURM_PROGRESS {"step": 60, "total": 128}\n'
    refresh_eta_from_logs(
        res_state,
        tail_outputs={"n1": out_r},
        deps=_deps(
            by_node={"n1": [(resumed, "/tmp/res.log")]},
            runtime_total_by_id={"t-res": 1000},
            now=5000.0,
            eta_tracker=eta_tracker,
        ),
    )
    assert resumed["eta_source"] == "runtime_history_overrun"
    assert tui._fmt_eta(resumed, {}) == "? live 60/128"

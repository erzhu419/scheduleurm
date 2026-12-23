"""Scheduler-side rolling progress time-series ETA estimator.

Maintains a compact per-task observation buffer across watcher polls so tasks
that emit simple (current, total) progress — without timestamps, without
elapsed_seconds, across checkpoint resumes, or with heavy startup/compile
overhead — still produce accurate steady-state ETAs. Also detects resetting
non-authoritative inner-loop counters so a single shard/epoch sub-loop cannot
masquerade as whole-job progress.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Optional

MAX_PROGRESS_SAMPLES = 24
WINDOW_SIZE = 12
MIN_DELTA_SECONDS = 2.0


def _clean_samples(raw: Any) -> list[dict]:
    if not isinstance(raw, list):
        return []
    out = []
    for row in raw[-MAX_PROGRESS_SAMPLES:]:
        if not isinstance(row, dict):
            continue
        try:
            ts = float(row["ts"])
            cur = int(row["cur"])
            tot = int(row["tot"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(ts) or tot <= 0 or cur < 0:
            continue
        out.append({
            "ts": ts,
            "cur": cur,
            "tot": tot,
            "ctx": str(row.get("ctx") or ""),
            "unit": str(row.get("unit") or "unit"),
            "src": str(row.get("src") or "observed_progress_window"),
        })
    return out


def update_and_project_progress_series(
    task: dict,
    obs: Optional[dict],
    *,
    now: float,
    elapsed_s: float,
) -> Optional[dict]:
    """Update task['eta_progress_samples'] from obs and return a projection dict.

    Returns:
      - projection dict when a reliable ETA (or completion eta=0) can be computed
      - {"inner_loop_reset": True} when a non-authoritative counter reset is detected
      - None when fewer than 2 distinct progress points exist or whole_job_ok is False
    """
    if not isinstance(obs, dict):
        return None
    if not obs.get("whole_job_ok", True):
        return None
    try:
        cur = int(obs["current"])
        tot = int(obs["total"])
        ts = float(now)
    except (KeyError, TypeError, ValueError):
        return None
    if tot <= 0 or cur < 0 or cur > tot or not math.isfinite(ts):
        return None

    authoritative = bool(obs.get("authoritative"))
    ctx = str(obs.get("context") or "")
    unit = str(obs.get("unit") or "unit")
    source = str(obs.get("source") or "observed_progress_window")
    future_s = max(0.0, float(obs.get("future_s") or 0.0))
    unfinished_phases = bool(obs.get("unfinished_phases"))

    if not authoritative and int(task.get("eta_progress_resets") or 0) >= 1:
        return {"inner_loop_reset": True}

    samples = _clean_samples(task.get("eta_progress_samples"))
    if samples:
        prev = samples[-1]
        if prev["ctx"] != ctx or prev["tot"] != tot:
            if not authoritative and prev["tot"] == tot and cur < prev["cur"]:
                task["eta_progress_resets"] = int(task.get("eta_progress_resets") or 0) + 1
                task["eta_progress_samples"] = []
                return {"inner_loop_reset": True}
            samples = []
        elif cur < prev["cur"]:
            if not authoritative:
                task["eta_progress_resets"] = int(task.get("eta_progress_resets") or 0) + 1
                task["eta_progress_samples"] = []
                return {"inner_loop_reset": True}
            samples = []

    if not samples or cur > samples[-1]["cur"]:
        samples.append({
            "ts": round(ts, 3),
            "cur": cur,
            "tot": tot,
            "ctx": ctx,
            "unit": unit,
            "src": source,
        })
        if len(samples) > MAX_PROGRESS_SAMPLES:
            samples = samples[-MAX_PROGRESS_SAMPLES:]
        task["eta_progress_samples"] = samples

    if cur >= tot:
        return {
            "source": source,
            "eta_s": int(future_s),
            "total_s": int(max(0.0, float(elapsed_s or 0.0)) + future_s),
            "current": cur,
            "total_units": tot,
            "unit_s": 0.0,
            "window_points": len(samples),
            "progress_line": f"{unit}={cur}/{tot}" + (
                f"; future_phases={future_s:.0f}s" if unfinished_phases else ""
            ),
        }

    if len(samples) < 2:
        # Zero-wait bootstrap for authoritative runs proven to have started from
        # step 0/1 (not checkpoint-resumed), so slow-step jobs (e.g. 20-40 min/step)
        # show an immediate estimate right after startup or daemon restart instead
        # of waiting a full step for sample #2. Automatically superseded once >=2
        # distinct samples arrive.
        elapsed = max(0.0, float(elapsed_s or 0.0))
        if (
            authoritative
            and obs.get("started_from_zero")
            and not task.get("resume_from")
            and cur >= 2
            and tot > cur
            and elapsed >= 60.0
        ):
            unit_s = elapsed / float(cur)
            if unit_s > 0 and math.isfinite(unit_s):
                eta_s = int(max(0.0, float(tot - cur) * unit_s + future_s))
                return {
                    "source": "observed_progress_bootstrap",
                    "eta_s": eta_s,
                    "total_s": int(elapsed + eta_s),
                    "current": cur,
                    "total_units": tot,
                    "unit_s": unit_s,
                    "window_points": 1,
                    "progress_line": (
                        f"{unit}={cur}/{tot}; ~{unit_s:.1f}s/{unit} (bootstrap)"
                        + (f"; future_phases={future_s:.0f}s" if unfinished_phases else "")
                    ),
                }
        return None

    window = samples[-WINDOW_SIZE:]
    # Trim a startup/compile outlier (too slow) OR a mid-step first-poll attach
    # outlier (artificially short first interval) once steady-state intervals exist.
    if len(window) >= 4:
        interval_rates = []
        for idx in range(1, len(window)):
            dc = window[idx]["cur"] - window[idx - 1]["cur"]
            dt = window[idx]["ts"] - window[idx - 1]["ts"]
            if dc > 0 and dt > 0:
                interval_rates.append(dt / float(dc))
            else:
                interval_rates.append(0.0)
        steady = [r for r in interval_rates[1:] if r > 0]
        if steady:
            med = statistics.median(steady)
            if interval_rates[0] > 2.5 * med or interval_rates[0] < 0.4 * med:
                window = window[1:]

    delta_cur = window[-1]["cur"] - window[0]["cur"]
    delta_t = window[-1]["ts"] - window[0]["ts"]
    if delta_cur <= 0 or delta_t < MIN_DELTA_SECONDS:
        return None

    unit_s = delta_t / float(delta_cur)
    if unit_s <= 0 or not math.isfinite(unit_s):
        return None

    since_last = max(0.0, ts - float(window[-1]["ts"]))
    in_flight_credit = min(since_last, unit_s * 0.9)
    raw_rem = max(0.0, float(tot - cur) * unit_s - in_flight_credit)
    eta_s = int(max(0.0, raw_rem + future_s))
    elapsed = max(0.0, float(elapsed_s or 0.0))
    return {
        "source": source,
        "eta_s": eta_s,
        "total_s": int(elapsed + eta_s),
        "current": cur,
        "total_units": tot,
        "unit_s": unit_s,
        "window_points": len(window),
        "progress_line": (
            f"{unit}={cur}/{tot}; {unit_s:.2f}s/{unit}"
            + (f"; future_phases={future_s:.0f}s" if unfinished_phases else "")
        ),
    }

"""Demand-driven GPU job steps. Embedded in lease_broker.py (Python 3.6)."""


def _enough_batch_time(end_time, now):
    if end_time in ("Unknown", "Unlimited"):
        return True
    try:
        end = time.mktime(time.strptime(end_time, "%Y-%m-%dT%H:%M:%S"))
        return end - now >= 300
    except (ValueError, TypeError, OverflowError):
        return False


def _live_step_ids(args, user):
    try:
        rc, steps, _ = _run_cmd([_slurm_bin(args.slurm_bin_dir, "squeue"), "-s", "-h",
                                  "-u", user, "-o", "%i"], timeout=4)
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = {s.strip().lower() for s in steps.splitlines() if s.strip()}
    if rc or any(not re.fullmatch(r"\d+(?:_\d+)?\.(?:\d+|extern|batch)", s) for s in rows):
        return None
    return rows


def _batch_candidates(args, user_jobs, user, node, occupied):
    # Read-only. Opening the TUI must never start a step.
    wanted = [key for key, job in user_jobs.items()
              if key not in occupied and job["node"] == node and job["state"] == "RUNNING"
              and job["gpus"] == 1 and not job["name"].startswith("sched-lease-")]
    if not wanted:
        return []
    rc, steps, _ = _run_cmd([_slurm_bin(args.slurm_bin_dir, "squeue"), "-s", "-h",
                              "-u", user, "-o", "%i|%j|%N"], timeout=4)
    if rc:
        return []
    available = _candidate_steps(steps, node)
    if not any("batch" in v and "busy" not in v for v in available.values()):
        return []
    rc, details, _ = _run_cmd([_slurm_bin(args.slurm_bin_dir, "scontrol"), "-o", "-d",
                               "show", "job"], timeout=5)
    if rc:
        return []
    profiles = _read_json(os.path.join(args.lease_root, "gpu_step_profiles.json"), {})
    rows = []
    for item in discover_candidates(details, steps, user, node):
        jid = item["slurm_job_id"]
        if jid not in wanted or user_jobs[jid]["cpus"] != item["cpus"]:
            continue
        if not _enough_batch_time(item["end_time"], time.time()):
            continue
        failed = os.path.join(args.lease_root, ".step-" + item["job_id"] + ".failed")
        if os.path.exists(failed) and time.time() - os.path.getmtime(failed) < 45:
            continue
        profile = profiles.get(item["command"]) or {}
        slots = item["cpus"] // 2
        if profile:
            slots = min(slots, int(profile["slots"]))
        if slots > 0:
            item.update(node=node, slots=slots, profile=profile)
            rows.append(item)
    return rows


def _start_step(args, req, user):
    """Serialize per allocation without blocking CPU dispatch. Never scancel a parent."""
    hint = req["batch_parent"]
    node = req["node"]
    job = str(hint["job_id"])
    if not re.fullmatch(r"[1-9][0-9]*", job):
        raise ValueError("invalid batch allocation")
    gate = os.path.join(args.lease_root, ".step-" + job + ".lock")
    with open(gate, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = _query_user_jobs(args.slurm_bin_dir, user)
        leases = _scan_leases(args.lease_root, jobs, time.time())
        for lease in leases:
            if lease["healthy"] and req["task_key"] in lease["active_keys"]:
                return lease["lease_id"]
        occupied = {l["slurm_job_id"] for l in leases if l["healthy"] or l["starting"]}
        candidates = _batch_candidates(args, jobs, user, node, occupied)
        parent = next((p for p in candidates if p == hint), None)
        if (not parent or req.get("target_gpu_idx") != parent["gpu_idx"]
                or req["need_gpus"] != 1 or req["cpus_per_slot"] != 1
                or parent["slots"] < req["reserved_slots"]):
            raise ValueError("batch allocation changed or step already running")
        profile = parent["profile"]
        if (profile.get("group", "") != req.get("gpu_phase_group", "")
                or (profile and (profile["runner"] not in req["wrapped_cmd"]
                    or req["est_vram_mb"] != profile["peak_mb"]
                    or req["gpu_phase_peer_mb"] != profile["peer_mb"]))):
            raise ValueError("incompatible GPU phase profile")
        lid = "step-%s-%s" % (job, secrets.token_hex(6))
        ldir = os.path.join(args.lease_root, "leases", lid)
        os.makedirs(ldir)
        parent["client_id"] = req["client_id"]
        _atomic_write_json(os.path.join(ldir, "parent.json"), parent)
        log = os.path.join(ldir, "slurm.log")
        cmd = [_slurm_bin(args.slurm_bin_dir, "srun"), "--jobid=" + job,
               "--immediate=5", "--ntasks=1", "--nodes=1", "--gres=gpu:1",
               "--cpus-per-task=%d" % parent["slots"], "--job-name=sched-lease-step",
               "bash", "-c", 'PY=$(command -v python3 || command -v "$1") && shift && exec "$PY" -B "$@"',
               "gpu-step", req.get("agent_python") or "python3",
               os.path.join(args.lease_root, "lease_agent.py"), "--batch-step",
               "--lease-dir", ldir, "--broker-lock", os.path.join(args.lease_root, ".broker.lock"),
               "--idle-timeout-s", str(max(30, req["idle_timeout_s"])),
               "--nvidia-smi", req.get("nvidia_smi") or "",
               "--nvidia-ld-path", req.get("nvidia_ld_path") or ""]
        with open(log, "ab") as out:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                    close_fds=True, start_new_session=True)
        deadline = time.monotonic() + min(16, req["lease_start_timeout_s"])
        while time.monotonic() < deadline:
            _nfs_refresh_dir(ldir)
            meta = _read_json(os.path.join(ldir, "meta.json"), {})
            if meta and meta.get("allocation_id") == job:
                return lid
            if proc.poll() is not None:
                break
            time.sleep(.2)
        _atomic_write_json(os.path.join(args.lease_root, ".step-" + job + ".failed"), {"log": log})
        if proc.poll() is not None:
            _atomic_write_json(os.path.join(ldir, "failed.json"), {"ts": time.time()})
        raise ValueError("GPU step did not become ready, see %s" % log)

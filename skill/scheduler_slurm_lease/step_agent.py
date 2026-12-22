"""Batch job steps embedded into the standalone Python 3.6 lease agent."""

import hashlib


def _batch_members(job):
    prefix = "/job_%s/step_batch" % job
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        root = "/proc/" + pid
        try:
            if os.stat(root).st_uid != os.getuid():
                continue
            with open(root + "/cgroup") as f:
                if not any(row.strip().endswith(prefix) for row in f):
                    continue
            with open(root + "/cmdline", "rb") as f:
                argv = f.read().decode("utf-8", "replace").split("\0")
            if argv and argv[0]:
                yield int(pid), argv
        except OSError:
            continue


def _guarded_parent(parent, members):
    profile = parent["profile"]
    if not profile:
        return bool(members)
    with open(profile["guard_path"], "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != profile["guard_sha256"]:
            return False
    driver = profile["parent_module"]
    package = driver.rsplit(".", 1)[0]
    lock = os.path.join(profile["lock_dir"], "%s-%s.lock" % (parent["node"], parent["gpu_idx"]))
    drivers = 0
    for pid, argv in members:
        if "-m" not in argv:
            continue
        idx = argv.index("-m") + 1
        if len(argv) <= idx + 1:
            continue
        module, stage = argv[idx:idx + 2]
        if module == driver:
            drivers += 1
        if module.startswith(package + ".stage") and module + ":" + stage not in profile["shared_stages"]:
            fd_dir = "/proc/%s/fd" % pid
            if not any(os.path.realpath(os.path.join(fd_dir, fd)) == lock for fd in os.listdir(fd_dir)):
                return False
    return drivers == 1


class BatchStepAgent(LeaseAgent):
    """Account for the resident batch without ever making it a killable child."""

    def attach(self):
        parent = _read_json(os.path.join(self.lease_dir, "parent.json"))
        job, gpu, slots = parent["job_id"], parent["gpu_idx"], parent["slots"]
        step = os.environ["SLURM_STEP_ID"]
        with open("/proc/self/cgroup") as f:
            own = any(line.strip().endswith("/job_%s/step_%s" % (job, step)) for line in f)
        affinity = sorted(os.sched_getaffinity(0))
        if not (own and self.slurm_job_id == job and step.isdigit()
                and self.hostname.split(".")[0] == parent["node"]
                and self.physical_gpus == [gpu] and os.environ["SLURM_STEP_GPUS"] == str(gpu)
                and len(self.logical_cuda_devices) == 1 and 0 < slots <= len(affinity)
                and int(os.environ["SLURM_CPUS_PER_TASK"]) == slots < parent["cpus"]):
            raise RuntimeError("invalid Slurm step scope")
        os.sched_setaffinity(0, affinity[-slots:])
        self.cpuset_count = slots
        self.parent = parent
        self.parent_key = parent["slurm_job_id"] + ".batch"
        self.parent_slots = parent["cpus"] - slots
        members = list(_batch_members(job))
        if not _guarded_parent(parent, members):
            raise RuntimeError("no compatible active batch parent")
        profile = parent["profile"]
        reservation = dict(task_id=self.parent_key, reserved_slots=self.parent_slots,
                           reserved_at=time.time(), gpu_phase_group=profile.get("group", ""),
                           est_vram_mb=profile.get("peak_mb", 0),
                           gpu_phase_peer_mb=profile.get("peer_mb", 0))
        _atomic_write_json(os.path.join(self.lease_dir, "tasks.json"), {self.parent_key: reservation})
        self.pending_meta = dict(slurm_job_id=parent["slurm_job_id"], slurm_step_id=step,
                                 allocation_id=job, node=parent["node"], qos=parent["qos"],
                                 slurm_gpus=1, slurm_cpus=parent["cpus"], slots_total=parent["cpus"],
                                 lease_id=os.path.basename(self.lease_dir), created_at=time.time(),
                                 batch_client=parent["client_id"], batch_end=parent["end_time"])
        self.batch_peak = 0

    def _collect_task_telemetry(self, pid_vram_mb=None):
        rows, count, slots = super()._collect_task_telemetry(pid_vram_mb)
        measured = sum((pid_vram_mb or {}).get(pid, 0) for pid, _ in _batch_members(self.slurm_job_id))
        self.batch_peak = max(self.batch_peak, measured)
        rows[self.parent_key] = dict(task_id=self.parent_key, external=True, alive=True,
                                     reserved_slots=self.parent_slots, gpu_idx=self.parent["gpu_idx"],
                                     vram_mb=measured, peak_vram_mb=self.batch_peak)
        return rows, count, slots

    def write_heartbeat(self):
        hb = super().write_heartbeat()
        if self.pending_meta:
            if (hb["gpu_monitor_only"] or [g["idx"] for g in hb["gpus"]] != self.physical_gpus
                    or (not self.parent["profile"] and not self.batch_peak)):
                raise RuntimeError("batch GPU ownership or telemetry unavailable")
            _atomic_write_json(os.path.join(self.lease_dir, "meta.json"), self.pending_meta)
            self.pending_meta = None
        return hb

    def _handle_launch(self, req):
        if req.get("task_key") in self.tasks:
            return super()._handle_launch(req)
        p = self.parent
        profile = p["profile"]
        try:
            ready = _guarded_parent(p, list(_batch_members(p["job_id"])))
        except OSError:
            ready = False
        if (not ready or req.get("client_id") != p["client_id"] or req.get("need_gpus") != 1
                or req.get("target_gpu_idx") != p["gpu_idx"]
                or self._collect_task_telemetry()[2] + req["reserved_slots"] > p["slots"]
                or (profile and profile["runner"] not in req.get("wrapped_cmd", ""))):
            return {"ok": False, "error": "slurm_lease_capacity: incompatible batch step"}
        if profile:
            req["env"][profile["guard_env"]] = profile["guard_sha256"]
        return super()._handle_launch(req)

    def _handle_kill(self, req):
        rec = self.tasks.get(req.get("task_key"))
        if not rec or not _pid_is_live(rec["pid"], rec.get("start_ticks"))[0]:
            return {"ok": False, "error": "no matching live step worker"}
        return super()._handle_kill({"task_key": req["task_key"]})

"""Parse Slurm batch allocations for step sharing. Also embedded on Python 3.6."""

import re


_SINGLE_BATCH_GPU = re.compile(r"gpu(?::[0-9]*[A-Za-z_][A-Za-z0-9_.-]*)?(?::1)?\(IDX:([0-9]+)\)")


def _candidate_fields(line):
    # Preserve spaces in the command and job name. Reject ambiguous fields,
    # including multiple per-node resource records in a single allocation.
    fields = {}
    tokens = re.split(r"(?:^|\s+)([A-Za-z][A-Za-z0-9_/:]*)=", line.strip())
    if tokens[0]:
        return {}
    for key, value in zip(tokens[1::2], tokens[2::2]):
        if key in fields:
            return {}
        fields[key] = value
    return fields


def _candidate_resources_match(fields, cpus):
    if "CPU_IDs" in fields:
        last, count = -1, 0
        for segment in fields["CPU_IDs"].split(","):
            span = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", segment)
            if not span:
                return False
            start, end = int(span.group(1)), int(span.group(2) or span.group(1))
            if start <= last or end < start:
                return False
            last, count = end, count + end - start + 1
        if count != cpus:
            return False
    if "TresPerNode" in fields and not re.fullmatch(
            r"(?:gres/)?gpu(?::[A-Za-z0-9_.-]+)?:1", fields["TresPerNode"]):
        return False
    tres = {}
    for part in fields.get("AllocTRES", fields.get("TRES", "")).split(","):
        key, sep, value = part.partition("=")
        if not sep or key in tres:
            return False
        tres[key] = value
    typed = [v for k, v in tres.items() if k.startswith("gres/gpu:")]
    if (tres.get("node") != "1" or tres.get("cpu") != str(cpus)
            or (typed and typed != ["1"])
            or tres.get("gres/gpu", "1" if typed else "") != "1"):
        return False
    return True


def _candidate_memory(fields, cpus):
    """Return requested RAM in MiB, or zero when Slurm gives no minimum."""
    per_cpu = "MinMemoryCPU" in fields
    text = fields.get("MinMemoryCPU" if per_cpu else "MinMemoryNode", "0")
    match = re.fullmatch(r"([0-9]+)([KMGT]?)", text)
    if not match:
        return 0
    scale = {"K": 1, "": 1024, "M": 1024, "G": 1024**2, "T": 1024**3}
    return int(match.group(1)) * scale[match.group(2)] * (cpus if per_cpu else 1) // 1024


def _candidate_steps(steps, node):
    by_job = {}
    for line in steps.splitlines():
        if not line.strip():
            continue
        step_id, sep, rest = line.strip().partition("|")
        name, _, host = rest.rpartition("|")
        job_id, dot, suffix = step_id.strip().partition(".")
        if not sep or not dot or not job_id:
            return {}  # an incomplete snapshot cannot prove absence of srun
        suffix = suffix.lower()
        if (host.strip() != node or suffix not in ("batch", "extern")
                or name.strip().lower() != suffix):
            suffix = "busy"
        by_job.setdefault(job_id, []).append(suffix)
    return by_job


def discover_candidates(job_details, steps, user, node):
    """Join scontrol -o -d show job with squeue -s -h -u USER -o '%i|%j|%N'.

    Return single-GPU batch parents only. The caller must recheck capacity
    and the exact job identity under the broker lock before starting a step.
    """
    if not user or not node or not job_details or not steps:
        return []
    by_job = _candidate_steps(steps, node)
    eligible, seen = {}, set()
    for line in job_details.splitlines():
        f = _candidate_fields(line)
        # Slurm 19 exposes the physical index in the detailed GRES record.
        # Refuse conflicting ownership even if a second job has active steps.
        gres = _SINGLE_BATCH_GPU.fullmatch(f.get("GRES", ""))
        if not gres or f.get("JobState") != "RUNNING" or f.get("Nodes") != node:
            continue
        idx = int(gres.group(1))
        if idx in seen:
            eligible.pop(idx, None)
            continue
        seen.add(idx)
        job = f.get("JobId", "")
        if (not re.fullmatch(r"[1-9][0-9]*", job)
                or not re.fullmatch(re.escape(user) + r"\([0-9]+\)", f.get("UserId", ""))
                or f.get("BatchFlag") != "1"
                or f.get("NumNodes") != "1" or f.get("NumTasks") != "1"
                or f.get("NodeList") != node or f.get("BatchHost") != node
                or "HetJobId" in f or "PackJobId" in f):
            continue
        name, command = f.get("JobName"), f.get("Command")
        if (not name or name.startswith("sched-lease-") or not command
                or command == "(null)" or not f.get("QOS")
                or not f.get("StartTime") or f["StartTime"] == "Unknown"
                or not f.get("EndTime")):
            continue
        slurm_id = job
        if "ArrayJobId" in f or "ArrayTaskId" in f:
            slurm_id = f.get("ArrayJobId", "") + "_" + f.get("ArrayTaskId", "")
            if not re.fullmatch(r"[1-9][0-9]*_[0-9]+", slurm_id):
                continue
        # Some versions use the numeric allocation ID for a step even when
        # squeue lists the parent as <array>_<index>. Check both spellings.
        kinds = [kind for key in {job, slurm_id} for kind in by_job.get(key, ())]
        if kinds.count("batch") != 1 or "busy" in kinds or kinds.count("extern") > 1:
            continue
        if not re.fullmatch(r"[0-9]+", f.get("NumCPUs", "")):
            continue
        cpus = int(f["NumCPUs"])
        if cpus < 2 or not _candidate_resources_match(f, cpus):
            continue
        row = dict(job_id=job, slurm_job_id=slurm_id, gpu_idx=idx, cpus=cpus,
                   name=name, command=command, qos=f["QOS"], start_time=f["StartTime"],
                   end_time=f["EndTime"], min_memory_mb=_candidate_memory(f, cpus))
        eligible[idx] = row
    return [eligible[idx] for idx in sorted(eligible)]

"""Slurm 19.05 batch/step discovery using the same source as the remote broker."""
import ast
from pathlib import Path

import pytest

from skill.scheduler_slurm_lease.discovery import discover_candidates


DETAILS = (
    "JobId=541 ArrayJobId=523 ArrayTaskId=7 ArrayTaskThrottle=3 JobName=depth "
    "UserId=worker(1234) GroupId=team(104) Priority=1 Nice=0 Account=lab QOS=normal "
    "JobState=RUNNING Reason=None Dependency=(null) Requeue=1 Restarts=0 BatchFlag=1 "
    "Reboot=0 ExitCode=0:0 DerivedExitCode=0:0 RunTime=01:15:27 TimeLimit=08:00:00 "
    "StartTime=2026-12-18T13:55:56 EndTime=2026-12-18T21:55:56 Deadline=N/A "
    "Partition=gpu AllocNode:Sid=login:76109 ReqNodeList=node007 ExcNodeList=(null) "
    "NodeList=node007 BatchHost=node007 NumNodes=1 NumCPUs=6 NumTasks=1 CPUs/Task=6 "
    "ReqB:S:C:T=0:0:*:* TRES=cpu=6,node=1,billing=6,gres/gpu=1 Socks/Node=* "
    "NtasksPerN:B:S:C=0:0:*:* CoreSpec=*   Nodes=node007 CPU_IDs=0-5 Mem=0 "
    "GRES=gpu(IDX:3) MinCPUsNode=6 MinMemoryNode=32G "
    "Command=/work/my models/run.sh WorkDir=/work/my models TresPerNode=gpu:1"
)
STEPS = "523_7.Batch|batch|node007\n523_7.Extern|extern|node007\n"


def test_standalone_36_source_reads_array_and_nonarray_sorted_by_physical_gpu():
    path = Path(__file__).resolve().parents[1] / "scheduler_slurm_lease/discovery.py"
    code = path.read_text(encoding="utf-8")
    ast.parse(code, feature_version=(3, 6))
    ns = {}
    exec(code, ns)
    regular = (DETAILS.replace("541 ArrayJobId=523 ArrayTaskId=7 ArrayTaskThrottle=3", "660")
               .replace("JobName=depth", "JobName=another project")
               .replace("TRES=", "AllocTRES=").replace("gres/gpu=1", "gres/gpu:a100=1")
               .replace("gpu(IDX:3)", "gpu:a100:1(IDX:0)")
               .replace("MinMemoryNode=32G", "MinMemoryCPU=512M")
               .replace("TimeLimit=08:00:00", "TimeLimit=UNLIMITED")
               .replace("EndTime=2026-12-18T21:55:56", "EndTime=Unknown"))
    first, second = ns["discover_candidates"](
        DETAILS + "\n" + regular, STEPS + "660.batch|batch|node007\n", "worker", "node007")
    assert second == dict(job_id="541", slurm_job_id="523_7", gpu_idx=3, cpus=6, name="depth",
                          command="/work/my models/run.sh", qos="normal",
                          start_time="2026-12-18T13:55:56", end_time="2026-12-18T21:55:56",
                          min_memory_mb=32768)
    assert first == dict(second, job_id="660", slurm_job_id="660", gpu_idx=0,
                         name="another project", end_time="Unknown", min_memory_mb=3072)


@pytest.mark.parametrize("before,after", [
    ("worker(", "worker2("), ("worker(", "other("), ("RUNNING", "COMPLETING"),
    ("BatchFlag=1", "BatchFlag=0"), ("BatchHost=node007", "BatchHost=node008"),
    (" NodeList=node007", " NodeList=node[007-008]"), ("Nodes=node007", "Nodes=node008"),
    ("NumNodes=1", "NumNodes=2"), ("NumCPUs=6", "NumCPUs=unknown"), ("cpu=6", "cpu=12"),
    ("NumTasks=1", "NumTasks=2"), ("gres/gpu=1", "gres/gpu=2"), ("gres/gpu=1", "billing2=1"),
    ("CPU_IDs=0-5", "CPU_IDs=0-4"), ("CPU_IDs=0-5", "CPU_IDs=2,2-6"),
    ("TresPerNode=gpu:1", "TresPerNode=gpu:2"),
    ("gres/gpu=1", "gres/gpu=1,gres/gpu:v=2"), ("gpu(IDX:3)", "gpu:2(IDX:3)"),
    ("gpu(IDX:3)", "gpu(IDX:2-3)"), ("gpu(IDX:3)", "gpu(IDX:2,3)"),
    ("gpu(IDX:3)", "gpu:1"), ("gpu(IDX:3)", "gpu(IDX:3) GRES=gpu(IDX:0)"),
    ("ArrayTaskId=7", "ArrayTaskId=7-9"), ("ArrayJobId=523", ""),
    ("JobName=depth", "JobName=sched-lease-node007-gpu"), ("JobName=depth", "PackJobId=21"),
    ("JobName=depth", "JobName=depth UserId=someone(1)"),
    ("StartTime=2026-12-18T13:55:56", "StartTime=Unknown"),
])
def test_rejects_unverified_batch_resources(before, after):
    assert before in DETAILS
    assert not discover_candidates(DETAILS.replace(before, after), STEPS, "worker", "node007")


def test_rejects_small_allocation_and_conflicting_indices():
    small = DETAILS.replace("NumCPUs=6", "NumCPUs=1").replace("cpu=6", "cpu=1")
    assert not discover_candidates(small, STEPS, "worker", "node007")
    conflict = DETAILS.replace("JobId=541", "JobId=542").replace("ArrayTaskId=7", "ArrayTaskId=8")
    assert not discover_candidates(DETAILS + "\n" + conflict, STEPS + STEPS.replace("523_7", "523_8"),
                                   "worker", "node007")
    assert not discover_candidates(conflict + "\n" + DETAILS, STEPS, "worker", "node007")


@pytest.mark.parametrize("steps", [
    "", "523_7.Extern|extern|node007", "523_7.Batch|batch|node008", STEPS + STEPS,
    STEPS + "523_7.0|batch|node007", STEPS + "541.2|lease-agent|node007",
    STEPS + "523_7.3|mpi|node008", STEPS + "523_7.unknown|step|node007",
    STEPS + "523_7.0|step", STEPS + "truncated",
])
def test_missing_or_busy_steps_block_a_candidate(steps):
    assert not discover_candidates(DETAILS, steps, "worker", "node007")


def test_unrelated_steps_do_not_block_candidate_under_physical_job_id():
    steps = STEPS.replace("523_7", "541") + "523_70.0|srun|node007\n99.0|mpi|node[001-005]"
    row, = discover_candidates(DETAILS, steps, "worker", "node007")
    assert row["slurm_job_id"] == "523_7" and row["job_id"] == "541"

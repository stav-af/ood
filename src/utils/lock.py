"""lock.json: one process at a time trains in a run folder.

A lock left by a process that died (killed, out of time, requeued) is taken over
once it is clear its holder is gone:

  - the same process (e.g. all: pretrain then train)   -> take
  - the same SLURM job (a requeue keeps SLURM_JOB_ID)  -> take
  - another SLURM job, squeue says it is still alive   -> refuse; ended -> take
  - this machine, no SLURM: its process still running  -> refuse; gone -> take
  - another machine that can't be checked from here    -> refuse

--break-lock takes it regardless.
"""
import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class RunLocked(Exception):
    pass


# squeue states in which a job's processes may still be running
_ALIVE = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED",
          "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING", "SIGNALING", "STAGE_OUT", "STOPPED"}


def lock_path(run):
    return Path(run) / "lock.json"


def _me(task):
    return {
        "task": task,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _squeue_state(job_id):
    """The job's state from squeue, "" if squeue doesn't know it (ended), None without squeue."""
    try:
        result = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T"],
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        # "Invalid job id specified": gone from SLURM's memory, so ended
        return "" if "invalid job id" in result.stderr.lower() else None
    return result.stdout.strip()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # someone else's process
        return True
    return True


def _can_take(holder, me):
    """(take it?, why) for a lock held by holder."""
    if holder.get("host") == me["host"] and holder.get("pid") == me["pid"]:
        return True, "this process holds it"
    job = holder.get("slurm_job_id")
    if job is not None:
        if job == me["slurm_job_id"]:
            return True, f"held by this SLURM job ({job}), which was requeued"
        state = _squeue_state(job)
        if state is not None:
            if state in _ALIVE:
                return False, f"SLURM job {job} holds it and is {state}"
            return True, f"SLURM job {job} has ended"
    if holder.get("host") == me["host"]:
        if _pid_alive(holder.get("pid")):
            return False, f"process {holder.get('pid')} on this machine holds it and is still running"
        return True, f"process {holder.get('pid')} that held it has ended"
    return False, f"{holder.get('host')} holds it, and whether it is still running can't be checked from here"


def _read(path):
    # a lock created a moment ago may not be written yet
    for _ in range(3):
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            time.sleep(1)
    return {}


def _write(path, me):
    tmp = path.with_name(path.name + f".{me['pid']}.tmp")
    tmp.write_text(json.dumps(me, indent=2) + "\n")
    os.replace(tmp, path)


@contextmanager
def run_lock(run, task, *, break_lock=False):
    """Hold run's lock while the block runs. Raises RunLocked if another live process holds it."""
    path = lock_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    me = _me(task)
    try:
        # O_EXCL: of two processes creating it at once, only one succeeds
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY), "w") as f:
            f.write(json.dumps(me, indent=2) + "\n")
    except FileExistsError:
        holder = _read(path)
        take, why = _can_take(holder, me)
        if not take and not break_lock:
            raise RunLocked(
                f"{run} is locked: {why} ({path}: {holder}).\n"
                "If you're sure nothing is training in it, pass --break-lock."
            )
        print(f"Taking the lock on {run}: {why if take else '--break-lock'}")
        _write(path, me)
    try:
        yield
    finally:
        # leave it if someone took it over (--break-lock), so theirs stays
        holder = _read(path) if path.exists() else {}
        if holder.get("host") == me["host"] and holder.get("pid") == me["pid"]:
            path.unlink(missing_ok=True)

"""One bounded C4 source admission; no execution until exact new owner grant.

The status operation reads only the packet/grant. The source operation uses
the existing parent-owned Windows job, physical single-CPU affinity, native
2GiB process limit and kill-on-guardian-close. It cannot launch a GPU job.
"""
import time
ENTRY_START = time.monotonic()

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from pollux.quality_recovery.c4.source_admission import fp, read, write
from pollux.quality_recovery.c4.source_authority import authorize

CFG = ROOT/"configs/quality_recovery/c4_20261203_r1"
PACKET = CFG/"SOURCE_SETUP_RESOURCE_PACKET.json"
GRANT = CFG/"owner_decisions/SOURCE_SETUP.json"
STUDY = ROOT/".cache/quality_recovery/c4_20261203_r1"


class Meter:
    def __init__(self, plan, out, start):
        self.plan, self.out, self.start = plan, Path(out).resolve(), start
        self.counts, self.opens, self.peak = Counter(), Counter(), {}
        self.current_deadline = plan["analysis_seconds"]

    def reserve(self, key, n=1):
        if type(n) is not int or n < 0 or key not in self.plan["caps"]:
            raise RuntimeError("Undeclared C4 source operation: "+key)
        if self.counts[key]+n > self.plan["caps"][key]:
            raise RuntimeError("C4 source operation cap: "+key)
        self.counts[key] += n

    def check(self):
        from pollux.quality_recovery.r1_main40_cold_v13_observer import memory
        values = memory()
        self.peak = {k: max(self.peak.get(k, 0), v) for k, v in values.items()}
        if max(values["working_set_bytes"], values["private_commit_bytes"]) > self.plan["worker_memory_bytes"]:
            raise MemoryError("C4 source-only 2GiB worker memory limit")
        if time.monotonic()-self.start > self.current_deadline:
            raise TimeoutError("C4 exact source/verification deadline")
        if sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file()) > self.plan["output_bytes"]:
            raise RuntimeError("C4 complete source-output storage limit")

    def install_audit(self):
        from pollux.quality_recovery.d2c2.host_policy import verified_null_device
        null = verified_null_device()
        inputs = {(ROOT/name).resolve() for name in self.plan["inputs"]}
        arrays = {(ROOT/name).resolve() for name in self.plan["array_paths"]}
        code = {(ROOT/name).resolve() for name in read(ROOT/self.plan["code_binding_path"])["files"]}

        def audit(event, args):
            if event == "import" and str(args[0]).split(".")[0] in ("torch", "tensorflow", "jax", "kaggle", "kagglesdk"):
                raise PermissionError("No neural framework or provider client in C4 source admission")
            if event.startswith("socket.") or event in ("subprocess.Popen", "os.fork", "os.posix_spawn"):
                raise PermissionError("Source worker has no network or child-process authority")
            if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
                return
            p = Path(os.fsdecode(args[0])).resolve()
            mode = args[1]
            flags = args[2] if len(args) > 2 else 0
            writing = ((isinstance(mode, str) and any(c in mode for c in "wax+"))
                or (isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))))
            if writing:
                if not (p.is_relative_to(self.out) or p == null):
                    raise PermissionError("Only fresh bounded C4 source-output writes")
                return
            if p.name.lower() in (".env", "kaggle.json", "credentials.json") or p.suffix.lower() in (".rom", ".a26"):
                raise PermissionError("No credentials, native ROM or simulator input")
            if p.suffix.lower() == ".npy" and p not in arrays and not p.is_relative_to(self.out):
                raise PermissionError("Only the four exact existing source/cache arrays")
            if p in inputs:
                self.opens[str(p.relative_to(ROOT))] += 1
                if sum(self.opens.values()) > self.plan["caps"]["input_read_open_events"]:
                    raise PermissionError("Exact declared source input-open cap")
            elif p.is_relative_to(ROOT/".cache") and not p.is_relative_to(self.out) and p not in code:
                raise PermissionError("Undeclared historical cached input")

        sys.addaudithook(audit)


def worker(args):
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.r1_main40_cold_v13_observer import affinity_one
    joined = job.join(args.guardian_pid, args.guardian_creation, args.job_handle)
    affinity = affinity_one()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    plan, grant, authority = authorize(PACKET, GRANT)
    out = STUDY/"source01"
    if read(out/"START.json")["monotonic"] != args.start:
        raise PermissionError("Exact live parent-owned source clock")
    meter = Meter(plan, out, args.start)
    try:
        (out/"tmp").mkdir()
        os.environ["TEMP"] = os.environ["TMP"] = str(out/"tmp")
        meter.install_audit()
        from pollux.quality_recovery.c4.source_admission import inspect, verify_saved
        inspect(plan, out, meter)
        meter.check()
        meter.current_deadline = min(plan["worker_compute_seconds"],
            time.monotonic()-args.start+plan["verification_seconds"])
        result = verify_saved(plan, out, meter)
        meter.check()
        status, error = result["status"], None
    except BaseException as exc:
        status = ("C4_BLOCKED_RESOURCE" if isinstance(exc, (MemoryError, TimeoutError))
            else "C4_BLOCKED_SOURCE_OR_RIGHTS" if isinstance(exc, ValueError)
            else "C4_TECHNICAL_STOP")
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out/"WORKER_RESULT.json", dict(status=status, error=error, joined=joined, affinity=affinity,
        authority_checks=authority, counts=dict(meter.counts), input_open_events=dict(meter.opens),
        memory_samples= meter.peak, whole_seconds=time.monotonic()-args.start,
        new_neural_calls=0, optimizer_updates=0, GPU_jobs_started=0,
        actual_training_quality="NOT_MEASURED"))
    print(json.dumps(dict(status=status, whole_seconds=time.monotonic()-args.start, new_neural_calls=0)))
    return 0 if error is None else 1


def supervise():
    started = ENTRY_START
    plan, grant, authority = authorize(PACKET, GRANT)
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery import r1_main40_cold_v13_observer as observer
    STUDY.mkdir(exist_ok=True)
    out = STUDY/"source01"
    out.mkdir(exist_ok=False)  # A technical stop never gives a free retry.
    handle = job.create()
    process, reason, peak_parent = None, None, 0
    parent_private = 0
    write(out/"START.json", dict(monotonic=started, UTC=datetime.now(timezone.utc).isoformat(),
        scope=plan["scope"], packet_identity=fp(PACKET), hard_seconds=plan["hard_seconds"],
        authority_checks=authority, owner_grant_identity=fp(GRANT)))
    command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "worker",
        "--start", str(started), "--guardian-pid", str(os.getpid()),
        "--guardian-creation", str(job.creation()), "--job-handle", str(handle)]
    try:
        with (out/"STDOUT.txt").open("xb") as stdout, (out/"STDERR.txt").open("xb") as stderr:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW)
            while process.poll() is None:
                memory = observer.memory()
                peak_parent = max(peak_parent, memory["working_set_bytes"])
                parent_private = max(parent_private, memory["private_commit_bytes"])
                if max(peak_parent, parent_private) > plan["supervisor_memory_bytes"]:
                    reason = "Supervisor128MiB limit"
                    break
                if time.monotonic()-started > plan["worker_compute_seconds"]:
                    reason = "Complete worker deadline with final seal reserve"
                    break
                if sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) > plan["output_bytes"]:
                    reason = "Aggregate source-output storage cap"
                    break
                time.sleep(.1)
            if reason:
                job.terminate(handle)
            process.wait(timeout=5)
    finally:
        if process is not None and process.poll() is None:
            job.terminate(handle)
            process.wait(timeout=5)
        job.close(handle)
    native = read(out/"WORKER_RESULT.json") if (out/"WORKER_RESULT.json").is_file() else None
    success = not reason and process is not None and process.returncode == 0 and native and native["error"] is None
    state = native["status"] if native else "C4_TECHNICAL_STOP"
    if reason:
        state = "C4_BLOCKED_RESOURCE"
    files = {p.relative_to(out).as_posix(): fp(p) for p in out.rglob("*") if p.is_file()}
    saved_output_hashes = native.get('counts', {}).get('output_file_SHA256_passes', 0) if native else 0
    output_hash_passes = saved_output_hashes+len(files)+1
    if output_hash_passes > plan['caps']['output_file_SHA256_passes']:
        success, state, reason = False, 'C4_TECHNICAL_STOP', 'Exact output hashing operation cap'
    write(out/"FINAL_SEAL.json", dict(status=state, files=files, process_group_closed=True,
        reason=reason, supervisor_sampled_peak_RSS=peak_parent,
        supervisor_sampled_peak_private_commit=parent_private,
        exit_code=process.returncode if process else None))
    seconds = time.monotonic()-started
    terminal = dict(status=state, verified=bool(success), whole_seconds=seconds,
        hard_seconds=plan["hard_seconds"], seal=fp(out/"FINAL_SEAL.json"),
        output_file_SHA256_passes=output_hash_passes,
        source_only=True, new_neural_calls=0, optimizer_updates=0, GPU_jobs_started=0,
        next="Exact separate complete implementation/resource grant before any neural fixture, transfer or retained training")
    if seconds > plan["hard_seconds"]:
        terminal["verified"] = False
        terminal["status"] = "C4_BLOCKED_RESOURCE"
        terminal["hard_time_exceeded"] = True
    write(out/"TERMINAL.json", terminal)
    print(json.dumps(terminal))
    return 0 if terminal["verified"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("status", "source", "worker"))
    parser.add_argument("--start", type=float)
    parser.add_argument("--guardian-pid", type=int)
    parser.add_argument("--guardian-creation", type=int)
    parser.add_argument("--job-handle", type=int)
    args = parser.parse_args()
    if args.operation == "status":
        try:
            r, g, _ = authorize(PACKET, GRANT, verify_code=False)
            print(json.dumps(dict(status="C4_EXACT_SOURCE_ONLY_GRANTED", private_arrays_opened=0)))
        except PermissionError as exc:
            print(json.dumps(dict(status="C4_SOURCE_NOT_GRANTED", detail=str(exc), private_arrays_opened=0)))
    else:
        raise SystemExit(worker(args) if args.operation == "worker" else supervise())

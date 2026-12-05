"""Single EX-B1-P controller; existing Win32 jobs/watchdog, no forged grant."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pollux.quality_recovery.exploratory.stage1_preflight_common import grant,read,output,fp,STUDY,PREP
from pollux.quality_recovery.exploratory.contracts import require


def worker(stage):
    protocol=grant()  # Deny before arrays, Torch, jobs or model initialization.
    from pollux.quality_recovery.r1_main40_cold_v13_runtime import observer
    token=os.environ.get('POLLUX_STAGE1_TOKEN','');admission=read(STUDY/f'{stage}_ADMISSION.json')
    require(token and hashlib.sha256(token.encode()).hexdigest()==admission['token_sha'],'Authenticated worker')
    output(STUDY/f'{stage}_IDENTITY.json',dict(pid=os.getpid(),creation=observer.creation(),stage=stage,token_sha=admission['token_sha']))
    from pollux.quality_recovery.exploratory.stage1_preflight_common import io_guard
    io_guard(protocol,stage)
    from pollux.quality_recovery.exploratory import stage1_preflight_runtime as runtime
    try:getattr(runtime,stage)(protocol,read(STUDY/'GLOBAL_START.json')['monotonic'])
    except BaseException as exc:
        output(STUDY/f'{stage}_FAILURE.json',dict(exception=repr(exc),traceback=traceback.format_exc()))
        raise


def execute():
    entry=time.monotonic();p=grant();require(not STUDY.exists(),'One preflight, no automatic retry/resume')
    STUDY.mkdir(parents=True)
    from pollux.quality_recovery.r1_main40_cold_v13_runtime import observer,_create_job,_environment,jobs,_limit_self
    from pollux.quality_recovery.r1_main40_cold_v13_control import SuspendedTreeProcess
    observer.affinity_one()
    administrative_job=_limit_self(p['supervisor_memory_bytes'],administrative_breakaway=True)
    output(STUDY/'GLOBAL_START.json',dict(monotonic=entry,epoch=time.time(),hard_cumulative_seconds=p['hard_cumulative_seconds']))
    output(STUDY/'OWNER_GRANT.json',read(PREP/'owner_decisions/EX_B1_P.json'))
    output(STUDY/'BOUND_IDENTITIES.json',dict(protocol=fp(PREP/'PROTOCOL.json'),binding=fp(PREP/'FROZEN_BINDING.json')))
    fallback=STUDY/'RESOURCE_CAP_FALLBACK.receipt'
    with fallback.open('xb') as f:f.write(b' '*65536)
    def expire():
        data=json.dumps(dict(status='ABORT_INTEGRITY_OR_CAP',whole_seconds=time.monotonic()-entry,terminal_seal_complete=False)).encode()
        try:
            with fallback.open('r+b',buffering=0) as f:f.write(data+b' '*(65536-len(data)));os.fsync(f.fileno())
        finally:os._exit(124)
    timer=threading.Timer(max(.001,entry+p['hard_cumulative_seconds']-time.monotonic()),expire);timer.daemon=True;timer.start()
    receipts=[];status='ABORT_INTEGRITY_OR_CAP'
    for stage in ('audit','fitpilot','verify'):
        if time.monotonic()-entry>=p['hard_cumulative_seconds']-p['terminal_reserve_seconds']:
            receipts.append(dict(stage=stage,observed_exit_code=None,reason='No time for stage within terminal reserve',job_closed=True));break
        token=os.urandom(32).hex();env=_environment();env['CUDA_VISIBLE_DEVICES']='';env['POLLUX_STAGE1_TOKEN']=token
        env['GIT_OPTIONAL_LOCKS']='0'
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[name]='1'
        output(STUDY/f'{stage}_ADMISSION.json',dict(token_sha=hashlib.sha256(token.encode()).hexdigest(),start=entry))
        job=_create_job(p['worker_memory_bytes']);child=process=actual=None;peak={};reason=None;code=None
        try:
            child=SuspendedTreeProcess([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--worker',stage],cwd=ROOT,env=env,job=job)
            process=observer.Process(child.pid,observer.creation(child.handle))
            while child.poll() is None:
                if time.monotonic()-entry>=p['hard_cumulative_seconds']-p['terminal_reserve_seconds']:raise TimeoutError('Preflight deadline with terminal reserve')
                path=STUDY/f'{stage}_IDENTITY.json'
                if actual is None and path.exists():
                    actual=read(path);require(actual['token_sha']==hashlib.sha256(token.encode()).hexdigest(),'Actual interpreter token')
                    process.close();process=observer.Process(actual['pid'],actual['creation'])
                try:m=observer.memory(process.handle)
                except OSError:
                    if child.poll() is not None or observer.exit_code(process.handle)!=259:break
                    raise
                peak={k:max(peak.get(k,0),v) for k,v in m.items()}
                require(max(m['working_set_bytes'],m['private_commit_bytes'])<=p['worker_memory_bytes'],'Worker tree memory')
                require(sum(f.stat().st_size for f in STUDY.rglob('*') if f.is_file())<=p['output_bytes'],'Private preflight output')
                time.sleep(.1)
            code=child.wait(timeout=2)
        except BaseException as exc:
            reason=repr(exc)
            if child is not None:child.kill();code=child.wait(timeout=2)
        finally:
            if process is not None:process.close()
            jobs.close(job)
            if child is not None:child.close()
        if actual is None and (STUDY/f'{stage}_IDENTITY.json').exists():actual=read(STUDY/f'{stage}_IDENTITY.json')
        receipt=dict(stage=stage,observed_exit_code=code,reason=reason,actual_interpreter_identity=actual,job_closed=True,
                     launcher_pid_not_assumed_interpreter=True,peak_observed_memory=peak,whole_seconds=time.monotonic()-entry)
        receipts.append(receipt);output(STUDY/f'{stage}_STOPPED.json',receipt)
        if code!=0 or reason or actual is None:break
    else:status=read(STUDY/'PREFLIGHT_DECISION.json')['status']
    files={f.relative_to(STUDY).as_posix():fp(f) for f in sorted(STUDY.rglob('*')) if f.is_file()}
    output(STUDY/'FINAL_SEAL.json',dict(status=status,files=files,writers_stopped=receipts,
        retained_representation_updates=0,new_C0_C1_updates=0,reserved_DEV_FINAL_access=False,historical_results_preserved=True,
        whole_seconds=time.monotonic()-entry))
    output(STUDY/'TERMINAL.json',dict(status=status,seal=fp(STUDY/'FINAL_SEAL.json'),whole_seconds=time.monotonic()-entry,
                                    within_approved_cap=time.monotonic()-entry<=p['hard_cumulative_seconds']))
    timer.cancel();print(json.dumps(dict(status=status,study=str(STUDY))))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--execute',action='store_true');a.add_argument('--worker',choices=['audit','fitpilot','verify']);v=a.parse_args()
    if v.worker:worker(v.worker)
    elif v.execute:execute()
    else:a.error('Exact EX-B1-P grant required before --execute')

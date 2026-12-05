"""Minimal outer supervisor -> guardian -> one cold and one closure child.

The outer process never imports numerical packages or reads scientific inputs.
It owns the kill-on-close guardian tree job and a preallocated fallback slot.
All telemetry has fixed size; clocks and observation counts are monotonic.
"""
from __future__ import annotations
from collections import Counter
import ctypes as ct
from ctypes import wintypes as W
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import secrets
import subprocess
import sys
import threading
import time
from .r1_main40_cold_v13_common import *
from . import r1_main40_saved_exact_recovery_v12_job as jobs
from .r1_main40_cold_v13_control import admit,SuspendedTreeProcess

CLI=ROOT/'scripts/quality_recovery_r1_main40_cold_v13.py'


def _small(path,value,*,preallocated=False):
    """Administrative only; independent of a failed guardian's allocator/quota."""
    data=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(data)<=32768,'Small supervisor/guardian receipt')
    if preallocated:
        with Path(path).open('r+b',buffering=0) as stream:
            stream.seek(0);stream.write(data+b' '*(65536-len(data)));os.fsync(stream.fileno())
        return
    pending=Path(str(path)+'.new')
    with pending.open('wb') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    os.replace(pending,path)


def _create_job(limit):
    handle=jobs.k.CreateJobObjectW(None,None)
    require(handle,'Create bounded job')
    value=jobs.Extended()
    value.Basic.Flags=0x100|0x200|0x2000
    value.ProcessMemory=limit;value.JobMemory=limit
    try:
        require(jobs.k.SetInformationJobObject(handle,9,ct.byref(value),ct.sizeof(value)),
                'Process AND aggregate job private-commit hard limit')
    except BaseException:
        jobs.close(handle);raise
    return int(handle)


def _limit_self(limit,*,administrative_breakaway=False):
    handle=_create_job(limit)
    if administrative_breakaway:
        value=jobs.Extended();value.Basic.Flags=0x100|0x200|0x2000|0x800
        value.ProcessMemory=limit;value.JobMemory=limit
        require(jobs.k.SetInformationJobObject(handle,9,ct.byref(value),ct.sizeof(value)),
                'Only administrative self-job allows suspended guardian admission breakaway')
    require(jobs.k.AssignProcessToJobObject(handle,observer.current()),'Bind own process hard memory job')
    return handle


def _environment():
    value=os.environ.copy();value['PYTHONDONTWRITEBYTECODE']='1'
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):value[name]='1'
    return value


def grants():
    a_path=PREP/'owner_decisions/A.json';b_path=PREP/'owner_decisions/B.json'
    require(a_path.exists() and b_path.exists(),'SAVED_REVIEW_BLOCKED_AUTHORIZATION: separate explicit new A and B missing')
    p=read(PREP/'frozen/PROTOCOL.json');seal=read(PREP/'frozen/BUNDLE.json')
    require(fingerprint(PREP/'frozen/PROTOCOL.json')['sha256']==seal['protocol_sha'],'New exact protocol')
    require(sha(seal['executed_sources'])==seal['code_bundle_sha'],'New executable map')
    for name,identity in seal['executed_sources'].items():require(fingerprint(ROOT/name)==identity,'Frozen executable drift '+name)
    for name,identity in p['bound_inputs'].items():require(fingerprint(ROOT/name)==identity,'Bound administrative input drift '+name)
    a,b=read(a_path),read(b_path)
    validate_decisions(a,b,p,seal)
    return p,seal


def validate_decisions(a,b,p,seal):
    require(a.get('choice')=='APPROVE_ONE_NEW_COLD_ONLY_POST_ABORT_ADJUDICATION','Explicit new A canonical scope')
    require(b.get('choice')=='APPROVE_COLD_ONLY_EXACT_READS_AND_RESOURCES','Explicit new B canonical scope')
    for key in ('protocol_sha','code_bundle_sha','run_id'):
        expected=p['study_id'] if key=='run_id' else seal[key]
        require(a.get(key)==b.get(key)==expected,'Separate A/B same immutable '+key)
    require(a.get('explicit_scope_answer')=='YES_A' and b.get('explicit_scope_answer')=='YES_B',
            'Bare ambiguous OK/old normalized grants cannot dispatch v1.3')
    require(b.get('limits')==p['limits'] and a.get('old_abort_preserved') is True and b.get('retry_resume')==0,'Exact whole new scope')
    require(a.get('question_id')!=b.get('question_id') and a.get('raw_reply') and b.get('raw_reply'),'Two distinct explicit owner scopes with raw response')
    return True


def _valid_local_scope(out,p):
    require(out==RUN or (p.get('synthetic_fixture') is True and out.is_relative_to(PREP)), 'Bound real/virtual output namespace')


def supervise(p,seal,out,*,simulation=False,entry=None):
    entry=time.monotonic() if entry is None else entry
    out=Path(out).resolve();_valid_local_scope(out,p)
    require(simulation==(p.get('synthetic_fixture') is True),'Explicit real/synthetic supervisor boundary')
    require(not out.exists(),'One exclusive new study; no resume')
    observer.affinity_one();self_job=_limit_self(64*1024**2,administrative_breakaway=True)
    out.mkdir(parents=True,exist_ok=False)
    admin=AdministrativeIO(p,out,'supervisor');admin.install()
    _small(out/'GLOBAL_START.json',{'monotonic_start':entry,'epoch':time.time(),'supervisor_pid':os.getpid(),
        'supervisor_creation':observer.creation(),'retry_resume':0,'software_fixture':simulation})
    _small(out/'PROTOCOL_REFERENCE.json',{'path':str(PREP/'frozen/PROTOCOL.json'),'protocol_sha':seal['protocol_sha']})
    # Fixed reserved fallback can be overwritten without allocating another file.
    with (out/'SUPERVISOR_FALLBACK_SLOT.receipt').open('xb') as stream:
        stream.write(b' '*65536);stream.flush();os.fsync(stream.fileno())
    atomic(out/'PROTOCOL.json',p,base=out,ceiling=p['limits']['private_bytes'])
    atomic(out/'BUNDLE.json',seal,base=out,ceiling=p['limits']['private_bytes'])
    if simulation:
        padding=p.get('synthetic_closure_padding_files',0)
        require(0<=padding<=2023,'Bounded representative closure fixtures')
        if padding:
            folder=out/'SOFTWARE_PADDING_NOT_SCIENTIFIC';folder.mkdir()
            for i in range(padding):
                with (folder/f'fixture{i:04d}.txt').open('xb') as stream:stream.write(b'F'*65536)
    if not simulation:
        atomic(out/'SAVED_ONLY_MASTER_AND_OWNER_GRANT.json',{'A':read(PREP/'owner_decisions/A.json'),'B':read(PREP/'owner_decisions/B.json')},base=out,ceiling=p['limits']['private_bytes'])
    reuse=Reuse(read(ROOT/p['primary_reuse_manifest_path']),phase='supervisor')
    reuse.verify_all()
    require(time.monotonic()-entry<=p['limits']['administrative_seconds']['dispatch'],'Bounded dispatch/reuse validation allocation')
    atomic(out/'PRIMARY_REUSE_SUPERVISOR_READ_LEDGER.json',reuse.receipt(),base=out,ceiling=p['limits']['private_bytes'])
    guardian_job=_create_job((2*1024+128)*1024**2)
    token=secrets.token_hex(32)
    _small(out/'GUARDIAN_ADMISSION.json',{'supervisor_pid':os.getpid(),'supervisor_creation':observer.creation(),
        'job':guardian_job,'token_sha':hashlib.sha256(token.encode()).hexdigest(),'deadline':entry+p['limits']['whole_wall_seconds']})
    env=_environment();env['POLLUX_V13_ADMISSION']=token
    args=[sys.executable,'-B','-X','utf8',str(CLI),'--private-guardian',str(out)]
    try:child=SuspendedTreeProcess(args,cwd=ROOT,env=env,job=guardian_job)
    except BaseException as exc:
        value={'decision':'SAVED_REVIEW_ABORT_INTEGRITY_OR_CAP','closure_complete':False,
            'reason':'SUSPENDED_GUARDIAN_ADMISSION_FAILED: '+type(exc).__name__+': '+str(exc),
            'whole_monotonic_seconds':time.monotonic()-entry,'original_raw_inputs_opened':0,'primary_executions':0,
            'software_fixture':simulation}
        _small(out/'SUPERVISOR_FALLBACK_SLOT.receipt',value,preallocated=True)
        _small(out/'EXTERNAL_STUDY_TERMINAL_RECEIPT.json',value);jobs.close(guardian_job)
        return value
    count=0;peak={};last=None;reason=None;identity=None;guard_handle=None;started=time.monotonic()
    try:
        while child.poll() is None:
            tick=time.monotonic();count+=1
            require(count<=SAMPLE_BOUNDS['supervisor_ticks'],'Supervisor hard sample count')
            own=observer.memory();last={'sample':count,'monotonic':tick,'supervisor':own}
            peak={k:max(peak.get(k,0),v) for k,v in own.items()}
            if max(own['private_commit_bytes'],own['peak_working_set_bytes'])>p['limits']['supervisor_memory_bytes']:
                reason='SUPERVISOR_MEMORY_CAP';break
            if tick>=entry+p['limits']['whole_wall_seconds']:
                reason='WHOLE_MONOTONIC_CAP';break
            handshake=out/'GUARDIAN_IDENTITY.json'
            if guard_handle is None and handshake.exists():
                identity=read(handshake);guard_handle=observer.Process(identity['pid'],identity['creation'])
            if guard_handle is not None:
                if observer.exit_code(guard_handle.handle)!=259:
                    break
                try:measured=observer.memory(guard_handle.handle)
                except OSError:
                    if observer.exit_code(guard_handle.handle)!=259:break
                    raise
                last['guardian']=measured
                if max(measured['private_commit_bytes'],measured['peak_working_set_bytes'])>p['limits']['watchdog_memory_separately_declared_bytes']:
                    reason='GUARDIAN_MEMORY_CAP_OUTER_OBSERVER';break
            elif tick-started>p['limits']['administrative_seconds']['admission']:
                reason='GUARDIAN_ADMISSION_TIMEOUT';break
            time.sleep(max(0,CADENCE-(time.monotonic()-tick)))
        if reason:
            jobs.terminate(guardian_job)
            if child.poll() is None:child.kill()
        rc=child.wait(timeout=5)
        result_path=out/'GUARDIAN_TERMINAL.json'
        result=read(result_path) if result_path.exists() and not reason else None
        closure=bool(result and result.get('closure_complete'))
        terminal={'decision':result['decision'] if closure else 'SAVED_REVIEW_ABORT_INTEGRITY_OR_CAP',
            'closure_complete':closure,'reason':reason or (None if closure else 'GUARDIAN_DID_NOT_COMPLETE_CLOSURE'),
            'guardian_exit':rc,'guardian_identity':identity,'last_successful_sample':last,'supervisor_sample_count':count,
            'supervisor_peaks':peak,'whole_monotonic_seconds':time.monotonic()-entry,'software_fixture':simulation,
            'primary_executions':0,'old_aborts_preserved':True,'retry_resume':0,'master_R1_recognized':False,'R2_model_GPU_FINAL':'NOT_RUN'}
        terminal['administrative_io']=admin.receipt()
    except BaseException as exc:
        jobs.terminate(guardian_job)
        if child.poll() is None:child.kill()
        child.wait(timeout=5)
        terminal={'decision':'SAVED_REVIEW_ABORT_INTEGRITY_OR_CAP','closure_complete':False,
            'reason':type(exc).__name__+': '+str(exc),'last_successful_sample':last,'supervisor_sample_count':count,
            'whole_monotonic_seconds':time.monotonic()-entry,'primary_executions':0,'software_fixture':simulation}
    finally:
        if guard_handle is not None:guard_handle.close()
        child.close()
        jobs.close(guardian_job)
    _small(out/'SUPERVISOR_FALLBACK_SLOT.receipt',terminal,preallocated=True)
    # No writer remains for these files: guardian and both phase processes exited.
    terminal['stable_operational_files']={path.name:record(path) for path in sorted(out.iterdir())
        if path.is_file() and path.name in ('GUARDIAN_LAST_STATE.json','GUARDIAN_TERMINAL.json','close.log',
            'close_FINISH.json','close_WORKER_RECEIPT.json','SUPERVISOR_FALLBACK_SLOT.receipt','FINAL_SEAL.json','ABORT_CLOSURE_SEAL.json')}
    _small(out/'EXTERNAL_STUDY_TERMINAL_RECEIPT.json',terminal)
    print(json.dumps(terminal,sort_keys=True),flush=True)
    return terminal


def guardian(out):
    out=Path(out).resolve();p=read(out/'PROTOCOL.json');seal=read(out/'BUNDLE.json');_valid_local_scope(out,p)
    admission=read(out/'GUARDIAN_ADMISSION.json');token=os.environ.pop('POLLUX_V13_ADMISSION','')
    require(token and hashlib.sha256(token.encode()).hexdigest()==admission['token_sha'],'Private guardian admission token')
    observer.affinity_one();admit(admission['supervisor_pid'],admission['supervisor_creation'],admission['job'])
    admin=AdministrativeIO(p,out,'guardian');admin.install()
    _small(out/'GUARDIAN_IDENTITY.json',{'pid':os.getpid(),'creation':observer.creation(),
        'handles':observer.handles(),'pointer_types':len(ct._pointer_type_cache),'memory':observer.memory()})
    if p.get('synthetic_fixture') is True and p.get('synthetic_guardian_memory_fault'):
        injected_payload=bytearray(140*1024**2)
        time.sleep(30)
    error=None;cold_rc=close_rc=None
    try:cold_rc=stage('cold',p,seal,out)
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)
    # The outer supervisor, not this process, handles guardian loss/poisoning.
    if max(observer.memory().values())<=p['limits']['watchdog_memory_separately_declared_bytes']:
        try:close_rc=stage('close',p,seal,out)
        except BaseException as exc:error=(error or '')+'; '+type(exc).__name__+': '+str(exc)
    complete=close_rc==0 and verify_atomic(out/'SAVED_REVIEW_FINAL_DECISION.json') and (
        verify_atomic(out/'FINAL_SEAL.json') or verify_atomic(out/'ABORT_CLOSURE_SEAL.json'))
    decision=read(out/'SAVED_REVIEW_FINAL_DECISION.json')['status'] if complete else 'SAVED_REVIEW_ABORT_INTEGRITY_OR_CAP'
    _small(out/'GUARDIAN_TERMINAL.json',{'decision':decision,'closure_complete':complete,'cold_returncode':cold_rc,
        'close_returncode':close_rc,'error':error,'primary_executions':0,'administrative_io':admin.receipt(),
        'final_handles':observer.handles(),'final_pointer_types':len(ct._pointer_type_cache),'final_memory':observer.memory()})


def stage(name,p,seal,out):
    require(name in ('cold','close') and not (out/(name+'_START.json')).exists(),'One cold and one closure; no primary/manual retry')
    global_start=read(out/'GLOBAL_START.json')['monotonic_start'];now=time.monotonic()
    reserve=p['limits']['phase_seconds']['closure']+p['limits']['administrative_seconds']['fallback'] if name=='cold' else p['limits']['administrative_seconds']['fallback']
    limit=min(p['limits']['phase_seconds']['cold' if name=='cold' else 'closure'],global_start+p['limits']['whole_wall_seconds']-now-reserve)
    require(limit>1,'Reserved closure and independent fallback time')
    used=sum(path.stat().st_size for path in out.rglob('*') if path.is_file())
    require(used<p['limits']['private_bytes']-RESERVE-LOG_RESERVE,'Protected terminal and log pools before child dispatch')
    memory_limit=p.get('synthetic_job_memory_limit_bytes',2*1024**3) if p.get('synthetic_fixture') else 2*1024**3
    job=_create_job(memory_limit);token=secrets.token_hex(32)
    start={'phase':name,'monotonic_start':now,'deadline':now+limit,'guardian_pid':os.getpid(),
        'guardian_creation':observer.creation(),'job':job,'token_sha':hashlib.sha256(token.encode()).hexdigest()}
    _small(out/(name+'_START.json'),start)
    env=_environment();env['POLLUX_V13_ADMISSION']=token
    child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(CLI),'--private-worker',name,str(out)],cwd=ROOT,env=env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    pending=queue.Queue(maxsize=32);stop=threading.Event();reason=None;last=None;count=0;log_bytes=0;worker=None
    def pump():
        try:
            while not stop.is_set():
                block=os.read(child.stdout.fileno(),16384)
                if not block:break
                while not stop.is_set():
                    try:pending.put(block,timeout=.1);break
                    except queue.Full:pass
        finally:
            while not stop.is_set():
                try:pending.put(None,timeout=.1);break
                except queue.Full:pass
    thread=threading.Thread(target=pump,daemon=True);thread.start();eof=False
    try:
        with (out/(name+'.log')).open('xb') as log:
            while True:
                tick=time.monotonic();count+=1
                require(count<=SAMPLE_BOUNDS['guardian_ticks'],'Guardian hard sample count')
                measured=observer.memory();last={'sample':count,'monotonic':tick,'guardian':measured}
                if max(measured['private_commit_bytes'],measured['peak_working_set_bytes'])>p['limits']['watchdog_memory_separately_declared_bytes']:
                    reason='WATCHDOG_MEMORY_CAP';break
                if tick>=start['deadline']:reason='PHASE_OR_WHOLE_MONOTONIC_CAP';break
                identity=out/(name+'_IDENTITY.json')
                if worker is None and identity.exists():
                    info=read(identity);worker=observer.Process(info['pid'],info['creation'])
                if worker is not None:
                    try:last['worker']=observer.memory(worker.handle)
                    except OSError:
                        if observer.exit_code(worker.handle)==259:raise
                        last['worker_exit']=observer.exit_code(worker.handle)
                    if 'worker' in last and max(last['worker']['peak_working_set_bytes'],last['worker']['private_commit_bytes'])>p['limits']['worker_RSS_sentry_bytes']:
                        reason='WORKER_MEMORY_SENTRY';break
                elif tick-now>p['limits']['administrative_seconds']['admission']:
                    reason='WORKER_ADMISSION_TIMEOUT';break
                for _ in range(32):
                    try:block=pending.get_nowait()
                    except queue.Empty:break
                    if block is None:eof=True;break
                    require(log_bytes+len(block)<=p['limits']['phase_log_max_bytes'],'Bounded phase log')
                    log.write(block);log.flush();log_bytes+=len(block)
                if count%100==0:_small(out/'GUARDIAN_LAST_STATE.json',last)
                if child.poll() is not None and eof:break
                time.sleep(max(0,CADENCE-(time.monotonic()-tick)))
        if reason:
            jobs.terminate(job)
            if child.poll() is None:child.kill()
        code=child.wait(timeout=5)
    except BaseException as exc:
        reason=type(exc).__name__+': '+str(exc);jobs.terminate(job)
        if child.poll() is None:child.kill()
        code=child.wait(timeout=5)
    finally:
        stop.set();thread.join(timeout=1);child.stdout.close()
        if worker is not None:worker.close()
        jobs.close(job)
    result={'phase':name,'returncode':124 if reason else code,'reason':reason,'last_successful_sample':last,
        'sample_count':count,'phase_seconds':time.monotonic()-now,'whole_monotonic_seconds':time.monotonic()-global_start,
        'log_bytes':log_bytes,'primary_executions':0}
    _small(out/(name+'_FINISH.json'),result)
    return result['returncode']


def worker(name,out):
    out=Path(out).resolve();p=read(out/'PROTOCOL.json');seal=read(out/'BUNDLE.json');_valid_local_scope(out,p)
    start=read(out/(name+'_START.json'));token=os.environ.pop('POLLUX_V13_ADMISSION','')
    require(token and hashlib.sha256(token.encode()).hexdigest()==start['token_sha'],'Private worker token; no manual phase invocation')
    require(time.monotonic()<start['deadline'] and not (out/(name+'_FINISH.json')).exists(),'No late worker')
    observer.affinity_one();admit(start['guardian_pid'],start['guardian_creation'],start['job'])
    claim=out/(name+'_EXCLUSIVE_CLAIM.txt')
    with claim.open('x',encoding='utf-8') as stream:stream.write(str(os.getpid())+'\n')
    _small(out/(name+'_IDENTITY.json'),{'pid':os.getpid(),'creation':observer.creation()})
    simulation=p.get('synthetic_fixture') is True
    admin=AdministrativeIO(p,out,name);admin.install()
    if not simulation:grants()
    if simulation and p.get('faults',{}).get(name):
        fault=p['faults'][name]
        if fault=='sleep':time.sleep(30)
        if fault=='clock_jump':
            time.time=lambda:1e30
            time.sleep(30)
        if fault=='allocate':
            payload=bytearray(128*1024**2)
            raise AssertionError('The declared64MiB job limit failed to stop a128MiB allocation')
        if fault=='atomic_interruption':
            atomic(out/'INTERRUPTED_NOT_COMMITTED.json',{'synthetic_fixture':True},base=out,
                ceiling=p['limits']['private_bytes'],fault='after_flush')
        if fault=='disk_reserve':
            folder=out/'SYNTHETIC_QUOTA';folder.mkdir()
            atomic(folder/'first.txt',b'x'*(800*1024),base=folder,ceiling=1024**2,reserve=65536,log_reserve=0)
            atomic(folder/'must_reject.txt',b'x'*(200*1024),base=folder,ceiling=1024**2,reserve=65536,log_reserve=0)
        if fault=='log_flood':
            for _ in range(1000):print('X'*16384,flush=True)
        if fault=='kill_guardian':
            with observer.Process(start['guardian_pid'],start['guardian_creation']) as proc:
                import signal
                os.kill(start['guardian_pid'],signal.SIGTERM)
        if fault=='kill_supervisor':
            info=read(out/'GLOBAL_START.json')
            with observer.Process(info['supervisor_pid'],info['supervisor_creation']):
                import signal
                os.kill(info['supervisor_pid'],signal.SIGTERM)
                time.sleep(30)
        raise RuntimeError('Declared synthetic platform fault '+fault)
    budget=Budget(p['limits']['worker_caps']['cold'] if name=='cold' else {},seconds=max(1,start['deadline']-time.monotonic()),
        disk=p['limits']['private_bytes'],directory=out)
    budget.global_monotonic_deadline=read(out/'GLOBAL_START.json')['monotonic_start']+p['limits']['whole_wall_seconds']
    manifest=read(ROOT/p['input_manifest_path'])
    raw=[ROOT/s['arrays']['path'] for s in manifest['sources']] if name=='cold' else []
    for path in raw:safe_path(path,ROOT/p['simulation_inputs'] if simulation else ORIGINAL)
    prior.guard(out,raw_allowlist=raw,cold=name=='cold',budget=budget,reader='cold' if name=='cold' else 'close')
    error=None
    try:
        import numpy,scipy,cv2,PIL
        require({'numpy':numpy.__version__,'scipy':scipy.__version__,'cv2':cv2.__version__,'PIL':PIL.__version__}==p['versions'],
                'Pinned numeric/image library versions on actual worker path')
        if name=='cold':
            from .r1_main40_cold_v13_cold import run
            run(p,seal,budget,output=out,simulation=simulation,
                inputs=ROOT/p['simulation_inputs'] if simulation else None,
                legacy_prep=ROOT/p['simulation_legacy_prep'] if simulation else None)
        else:
            from .r1_main40_cold_v13_close import close
            close(p,seal,output=out,simulation=simulation)
    except BaseException:
        import traceback
        error=traceback.format_exc();print(error,flush=True)
    atomic(out/(name+'_WORKER_RECEIPT.json'),{'status':'PASS' if error is None else 'ABORT','error':error,
        'resource_receipt':budget.receipt(),'administrative_io':admin.receipt(),'primary_executions':0,'software_fixture':simulation},base=out,
        ceiling=p['limits']['private_bytes'],terminal=True)
    if error:raise SystemExit(1)

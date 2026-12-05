"""Bounded local byte-only administration. No provider launch or model runtime."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def worker(args):
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.c3.contract import write,read
    from pollux.quality_recovery.c4.authority import authorize as authority
    job.join(args.guardian_pid,args.guardian_creation,args.job_handle)
    from pollux.quality_recovery.r1_main40_cold_v13_observer import affinity_one
    affinity_one()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    def forbid(event,values):
        if event=='import' and values[0].split('.')[0]=='torch':
            raise PermissionError('Byte-only administration imports no model runtime')
    sys.addaudithook(forbid)
    authority(args.packet,args.grant,numerical=False)
    out=Path(args.output)
    if read(out/'START.json')['monotonic']!=args.start:raise PermissionError('Original supervised administration clock')
    status='PASS';result=None;error=None
    try:
        if args.phase=='close':
            from scripts.c4_close import close
            result=close(args.packet,args.grant)
        else:
            from scripts.c4_kaggle import operation
            result=operation(args.phase,out,args.version)
    except BaseException as exc:
        status='STOPPED';error=dict(type=type(exc).__name__,detail='Sanitized administration failure; preserve existing receipts, no automatic retry')
    write(out/'WORKER_RESULT.json',dict(status=status,phase=args.phase,result=result,error=error,
        seconds=time.monotonic()-args.start,new_model_calls=0,source_array_loads=0,weight_loads=0,GPU_starts=0))
    print(status,args.phase,flush=True)
    return 0 if status=='PASS' else 1


def supervise(args):
    from pollux.quality_recovery.c3.contract import absolute,read,write,fp
    from pollux.quality_recovery.c4.authority import authorize as authority
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.r1_main40_cold_v13_observer import memory,affinity_one
    started=time.monotonic();r,_=authority(args.packet,args.grant,numerical=False);affinity_one()
    phase=args.phase;plan=r['local'];cap=plan['administration_seconds'][phase]
    base=absolute(r['local_base']);roles=base/'local_roles';roles.mkdir(exist_ok=True)
    starts=list(roles.glob('*/START.json'));terms=list(roles.glob('*/TERMINAL.json'))
    if len(starts)!=len(terms):raise PermissionError('An unclosed local operation must be inspected; no repetition')
    prior=[read(p) for p in terms];used=sum(p['whole_seconds'] for p in prior)+plan['pregrant_software_reserve_seconds']
    limit=plan['aggregate_active_seconds']-(0 if phase=='close' else plan['reserved_saved_closure_seconds'])
    if used+cap>limit:
        raise TimeoutError('Preserve complete authorized saved closure allowance')
    repeated=sum(p.get('phase')==phase for p in prior)
    if repeated>=plan['administration_call_caps'][phase]:raise PermissionError('Bounded ordinary readback/one publication cap')
    if repeated and phase not in ('asset_verify','head_verify','inspect_head','inspect_tail','observe_head','observe_tail'):
        raise PermissionError('No automatic retry, recreation or repeated scientific acceptance')
    out=roles/(f'{len(prior)+1:02d}_'+phase);out.mkdir(exist_ok=False)
    write(out/'START.json',dict(monotonic=started,UTC=datetime.now(timezone.utc).isoformat(),phase=phase,
        resource_identity=fp(args.packet),cap=cap,prior_active_seconds=used,version=args.version))
    handle=job.create();process=None;reason=None;peak=0
    try:
        command=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'worker',
            '--packet',args.packet,'--grant',args.grant,'--phase',phase,'--output',str(out),
            '--start',str(started),'--guardian-pid',str(os.getpid()),'--guardian-creation',str(job.creation()),'--job-handle',str(handle)]
        if args.version is not None:command.extend(['--version',str(args.version)])
        with (out/'STDOUT.txt').open('xb') as stdout,(out/'STDERR.txt').open('xb') as stderr:
            process=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            while process.poll() is None:
                peak=max(peak,memory()['working_set_bytes'])
                if peak>r['supervisor_RSS_bytes']:reason='Supervisor RSS cap';break
                if time.monotonic()-started>=cap-5:reason='Whole administration deadline with terminal reserve';break
                if sum(p.stat().st_size for name in r['local_working_roots'] for p in absolute(name).rglob('*') if p.is_file())>plan['working_bytes']:
                    reason='Actual C4 working storage including private staging and extraction';break
                time.sleep(.1)
            if reason:job.terminate(handle)
            process.wait(timeout=3)
    finally:
        if process is not None and process.poll() is None:job.terminate(handle);process.wait(timeout=3)
        job.close(handle)
    native=read(out/'WORKER_RESULT.json') if (out/'WORKER_RESULT.json').is_file() else None
    status='PASS' if not reason and process is not None and process.returncode==0 and native and native['status']=='PASS' else 'STOPPED'
    write(out/'FINAL_SEAL.json',dict(status=status,files={p.name:fp(p) for p in out.iterdir() if p.is_file()},
        process_group_closed=True))
    terminal=dict(status=status,phase=phase,whole_seconds=time.monotonic()-started,cap=cap,
        cumulative_active_seconds=used+time.monotonic()-started,supervisor_peak_RSS=peak,
        reason=reason,seal=fp(out/'FINAL_SEAL.json'),new_model_calls=0,GPU_starts=0)
    write(out/'TERMINAL.json',terminal);print(__import__('json').dumps(terminal))
    return 0 if status=='PASS' else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','worker'])
    for name in ('packet','grant','phase'):p.add_argument('--'+name,required=True)
    p.add_argument('--version',type=int);p.add_argument('--output');p.add_argument('--start',type=float)
    for name in ('guardian-pid','guardian-creation','job-handle'):p.add_argument('--'+name,type=int)
    a=p.parse_args();raise SystemExit(worker(a) if a.mode=='worker' else supervise(a))

"""Bounded owner-authorized Windows source or saved-only C4 role."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import os
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def supervise(packet,grant,role):
    from pollux.quality_recovery.c3.contract import absolute,write,read,fp
    from pollux.quality_recovery.c4.authority import authorize as authority
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.r1_main40_cold_v13_observer import memory,affinity_one
    if role not in ('tensor_checks','saved_verify'):raise PermissionError('Only CPU,no model source/saved roles')
    started=time.monotonic();resources,_=authority(packet,grant,numerical=False)
    affinity_one()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    base=absolute(resources['local_base']);out=base/'local_roles'/role;out.mkdir(parents=True,exist_ok=False)
    root=absolute(resources['output_root']);root.mkdir(parents=True,exist_ok=True)
    role_out=root/'workers'/f'{role}_rank0'
    if role_out.exists():raise PermissionError('One source/saved verification pass,no retry')
    cap=resources['role_hard_seconds'][role]
    previous=list((base/'local_roles').glob('*/TERMINAL.json'))
    used=sum(read(p)['whole_seconds'] for p in previous)+resources['local']['pregrant_software_reserve_seconds']
    remaining_reserve=resources['local']['close_seconds'] if role=='saved_verify' else resources['local']['reserved_saved_closure_seconds']
    if used+cap>resources['local']['aggregate_active_seconds']-remaining_reserve:raise TimeoutError('Preserve complete local closure without implicit renewal')
    write(out/'START.json',dict(UTC=datetime.now(timezone.utc).isoformat(),role=role,
        resource_identity=fp(packet),prior_seconds=used,cap=cap))
    handle=job.create();process=None;reason=None;peak=0
    try:
        with (out/'STDOUT.txt').open('xb') as stdout,(out/'STDERR.txt').open('xb') as stderr:
            command=[sys.executable,'-B','-X','utf8',str(ROOT/'scripts/c4_worker.py'),
                '--packet',str(packet),'--grant',str(grant),'--root',str(root),'--output',str(role_out),
                '--role',role,'--rank','0','--guardian-pid',str(os.getpid()),
                '--guardian-creation',str(job.creation()),'--job-handle',str(handle)]
            process=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            while process.poll() is None:
                peak=max(peak,memory()['working_set_bytes'])
                if time.monotonic()-started>cap-5:reason='Original role deadline with terminal reserve';break
                if peak>resources['supervisor_RSS_bytes']:reason='128MiB local guardian';break
                if sum(p.stat().st_size for name in resources['local_working_roots'] for p in absolute(name).rglob('*') if p.is_file())>resources['local']['working_bytes']:
                    reason='Actual new C4 local working storage';break
                time.sleep(.1)
            if reason:job.terminate(handle)
            process.wait(timeout=3)
    finally:
        if process is not None and process.poll() is None:job.terminate(handle);process.wait(timeout=3)
        job.close(handle)
    result=read(role_out/'WORKER_RESULT.json') if (role_out/'WORKER_RESULT.json').is_file() else None
    status='PASS' if not reason and process.returncode==0 and result and result['status']=='PASS' else 'STOPPED'
    write(out/'FINAL_SEAL.json',dict(status=status,files={p.relative_to(role_out).as_posix():fp(p) for p in role_out.rglob('*') if p.is_file()},
        process_group_closed=True,neural_calls=0))
    terminal=dict(status=status,role=role,whole_seconds=time.monotonic()-started,cap=cap,
        cumulative_local_role_seconds=used+time.monotonic()-started,reason=reason,
        supervisor_peak_RSS=peak,seal=fp(out/'FINAL_SEAL.json'),new_model_calls=0,new_optimizer_updates=0,GPU_starts=0,CPU_leaf_VJP_calls=8 if role=='tensor_checks' and status=='PASS' else 0)
    write(out/'TERMINAL.json',terminal);print(__import__('json').dumps(terminal))
    return 0 if status=='PASS' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--packet',required=True);parser.add_argument('--grant',required=True)
    parser.add_argument('--role',choices=['tensor_checks','saved_verify'],required=True)
    args=parser.parse_args();raise SystemExit(supervise(args.packet,args.grant,args.role))

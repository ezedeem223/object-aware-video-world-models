"""Bound C4 numerical/saved role. No provider API or action on import."""
import argparse
from pathlib import Path
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def main(args):
    started=time.monotonic()
    if os.name=='posix':
        import ctypes,signal
        if args.guardian_pid is None or os.getppid()!=args.guardian_pid:
            raise PermissionError('Original owner-manual C4 supervisor identity')
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=args.guardian_pid:
            raise RuntimeError('Install parent-death guard before protected access')
    else:
        if args.role not in ('tensor_checks','saved_verify'):
            raise PermissionError('Only the bounded short CPU checks/saved verifier run locally')
        from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
        job.join(args.guardian_pid,args.guardian_creation,args.job_handle)
    from pollux.quality_recovery.c4.authority import authorize
    from pollux.quality_recovery.c3.contract import absolute,write
    from pollux.quality_recovery.c4.runtime import Meter
    r,g=authorize(args.packet,args.grant,numerical=False,verify_code=False)
    if args.role not in r['operation_caps']:raise PermissionError('One exact declared role')
    root,output=Path(args.root),Path(args.output)
    if (root.resolve()!=absolute(r['output_root'])
            or output.resolve()!=root.resolve()/'workers'/f'{args.role}_rank{args.rank}'):
        raise PermissionError('Exclusive C4 output namespace')
    output.mkdir(parents=True,exist_ok=False)
    meter=Meter(r,args.role,output,started)
    from pollux.quality_recovery.c3.io_guard import Guard
    guard=Guard(r,meter,root,extra_reads=[args.packet,args.grant])
    # Actual bootstrap before the audit hook. No source tensors were opened.
    meter.reserve('protected_read_opens',7)
    meter.reserve('sha256_file_passes',3)
    meter.reserve('protected_write_opens',1)
    status='PASS';result=None;error=None
    try:
        r,g=authorize(args.packet,args.grant,numerical=True)
        write(output/'PROTECTED_INPUT_GRAPH.json',dict(status='ALL_BOUND_BEFORE_TORCH_OR_CUDA',
            paths=r['input_identities'],resource_identity=r['self_identity'],role=args.role,rank=args.rank))
        if args.role=='tensor_checks':
            from pollux.quality_recovery.c4.tensor_checks import run
            result=run(meter,output)
        else:
            if args.role=='saved_verify':
                def no_torch(event,values):
                    if event=='import' and values[0].split('.')[0]=='torch':
                        raise PermissionError('Saved C4 verification has zero neural runtime')
                sys.addaudithook(no_torch)
            from pollux.quality_recovery.c4.data import Bridge
            if args.role=='saved_verify':
                from pollux.quality_recovery.c4.verification import verify
                result=verify(r,meter,Bridge(r,meter),root,root)
                if 'torch' in sys.modules:raise PermissionError('Saved-only verifier imports no Torch')
            else:
                from pollux.quality_recovery.c4.runtime import configure
                device=configure(r,args.rank,args.cpu,output)
                bridge=None if args.role=='initialize' else Bridge(r,meter)
                if args.role=='diagnostic_single':
                    from pollux.quality_recovery.c4.diagnostics import single
                    result=single(r,meter,bridge,device,output)
                elif args.role=='diagnostic_dual':
                    from pollux.quality_recovery.c4.diagnostics import dual
                    result=dual(r,meter,bridge,device,args.rank,root,output)
                elif args.role in ('initialize','fit_head','fit_tail'):
                    from pollux.quality_recovery.c4.roles import ranked
                    result=ranked(r,meter,bridge,device,args.role,args.rank,root,output)
                elif args.role=='evaluate_final':
                    from pollux.quality_recovery.c4.terminal_roles import evaluation
                    result=evaluation(r,meter,bridge,device,root,output)
                elif args.role=='demo':
                    from pollux.quality_recovery.c4.terminal_roles import demo
                    result=demo(r,meter,bridge,device,root,output)
                else:raise PermissionError('No alternate candidate or undeclared role')
        meter.check(force=True)
    except BaseException as exc:
        status='STOPPED';error=dict(type=type(exc).__name__,message=str(exc))
    try:
        write(output/'WORKER_RESULT.json',dict(status=status,role=args.role,rank=args.rank,
            result=result,error=error,seconds=time.monotonic()-started,
            role_nonce=r['role_nonces']['tail' if args.role in ('fit_tail','evaluate_final','demo') else 'head']))
        meter.close()
    finally:guard.close()
    print(__import__('json').dumps(dict(status=status,role=args.role,rank=args.rank)),flush=True)
    return 0 if status=='PASS' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('packet','grant','root','output','role'):parser.add_argument('--'+name,required=True)
    for name in ('rank','cpu'):parser.add_argument('--'+name,type=int,default=0)
    for name in ('guardian-pid','guardian-creation','job-handle'):parser.add_argument('--'+name,type=int)
    raise SystemExit(main(parser.parse_args()))

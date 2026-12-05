"""One owner-manual head or conditional tail; bounded process-group teardown.

Never invokes a provider API or starts a Kaggle job. It only runs inside the
owner-launched notebook, under a separately bound exact C4 resource decision.
"""
from pathlib import Path
from datetime import datetime,timezone
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from ..c3.contract import absolute,read,write,fp,ROOT
from .authority import authorize


def memory(pid):
    try:
        with open(f'/proc/{pid}/status',encoding='ascii') as stream:
            for line in stream:
                if line.startswith('VmRSS:'):return int(line.split()[1])*1024
    except (FileNotFoundError,ProcessLookupError):return 0
    return 0


def worker_group(resources,packet,grant,root,role,ranks,phase_start,phase):
    cpus=sorted(os.sched_getaffinity(0))
    if len(cpus)<2:raise RuntimeError('Two actual CPU cores for two T4 ranks')
    processes=[];files=[];began=time.monotonic();reason=None
    peak=0
    from .progress import Progress
    monitor=resources['live_observation']
    progress=Progress(root,role,ranks,began,interval=monitor['native_interval_seconds'],stalled_seconds=monitor['native_stall_seconds'])
    print(json.dumps(dict(event='role_start',role=role,ranks=ranks)),flush=True)
    try:
        for rank in ranks:
            output=root/'workers'/f'{role}_rank{rank}'
            if output.exists():raise PermissionError('One role attempt; no resume or overwrite')
            stdout=(root/f'{role}_rank{rank}_STDOUT.txt').open('xb')
            stderr=(root/f'{role}_rank{rank}_STDERR.txt').open('xb');files.extend([stdout,stderr])
            command=[sys.executable,'-B','-X','utf8',str(ROOT/'scripts/c4_worker.py'),
                '--packet',str(packet),'--grant',str(grant),'--root',str(root),'--output',str(output),
                '--role',role,'--rank',str(rank),'--cpu',str(cpus[rank])]
            command.extend(['--guardian-pid',str(os.getpid())])
            process=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,start_new_session=True)
            processes.append(process)
        while any(p.poll() is None for p in processes):
            elapsed=time.monotonic()-phase_start
            rss=[memory(p.pid) for p in processes];peak=max(peak,sum(rss))
            if any(x>resources['rank_RSS_bytes'] for x in rss) or sum(rss)>resources['host_RSS_bytes']:
                reason='Actual per-rank/combined host RSS cap';break
            if memory(os.getpid())>resources['supervisor_RSS_bytes']:
                reason='Native supervisor128MiB cap';break
            if elapsed>=resources['worker_seconds'][phase]-resources['terminal_reserve_seconds']:
                reason='Whole phase deadline with exact terminal reserve';break
            if time.monotonic()-began>=resources['role_hard_seconds'][role]:
                reason='Individual role deadline';break
            if any(p.poll() not in (None,0) for p in processes):
                reason='Native rank failure; common bounded teardown';break
            if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+resources['mounted_input_reserve_bytes'][phase]>resources['working_tree_bytes']:
                reason='Actual working tree including archives and unpacked copies';break
            tick=time.monotonic()
            if progress.due(tick):
                print(json.dumps(progress.snapshot(tick,elapsed)),flush=True)
            stalled=progress.stopped_progress(tick)
            if stalled:
                reason=stalled;break
            time.sleep(.2)
    finally:
        for p in processes:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        deadline=time.monotonic()+5
        for p in processes:
            if p.poll() is None:
                try:p.wait(timeout=max(.01,deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    p.wait(timeout=3)
        for f in files:f.close()
    results=[]
    for rank,p in zip(ranks,processes):
        result=root/'workers'/f'{role}_rank{rank}'/'WORKER_RESULT.json'
        results.append(read(result) if result.is_file() else dict(status='MISSING_NATIVE_TERMINAL',rank=rank))
    if reason or any(p.returncode!=0 for p in processes) or any(r['status']!='PASS' for r in results):
        write(root/f'{role}_GROUP_STOP.json',dict(reason=reason,returncodes=[p.returncode for p in processes],results=results,
            actual_seconds=time.monotonic()-began,combined_peak_RSS=peak,no_retry=True))
        raise RuntimeError('C4 role stopped: '+role)
    write(root/f'{role}_GROUP_COMPLETE.json',dict(role=role,actual_seconds=time.monotonic()-began,
        combined_peak_RSS=peak,returncodes=[p.returncode for p in processes],results=results))
    print(json.dumps(dict(event='role_complete',role=role,seconds=round(time.monotonic()-began,3))),flush=True)
    return results


def _timings(root,*,include_head):
    rows=[]
    for rank in (0,1):
        diagnostic=read(root/'workers'/f'diagnostic_dual_rank{rank}/RESULT.json')
        if diagnostic['status']!='C4_TWO_RANK_NUMERICAL_REPLAY_AND_TIMING_PASS':
            raise ValueError('Actual complete representative diagnostics before retained work')
        rows.extend(diagnostic['timing_rows'])
        if include_head:
            path=root/'workers'/f'fit_head_rank{rank}/UPDATE_TIMINGS.log'
            head=[json.loads(x) for x in path.read_text('utf-8').splitlines()]
            if len(head)!=4096:raise ValueError('Exactly all actual head timing rows, including outliers')
            rows.extend(head)
    from .execution_contracts import timing_bounds
    return timing_bounds(rows)


def prefit(resources,root,started,phase):
    from .execution_contracts import prefit as price
    timings=_timings(root,include_head=phase=='tail')
    # Head proves a complete tail prospectively as well as its own actual
    # remaining route. Tail reprices from every actual head row, no new probe.
    decisions={}
    for target in (('head','tail') if phase=='head' else ('tail',)):
        elapsed=time.monotonic()-started if target==phase else resources['tail_startup_allowance_seconds']
        allowances=resources['remaining_nonfit_seconds'][target]
        decisions[target]=price(begin=0 if target=='head' else 4096,
            end=4096 if target=='head' else 8192,timings=timings,elapsed=elapsed,
            remaining_nonfit=allowances,shutdown=resources['shutdown_reserve_seconds'],
            worker_cap=resources['worker_seconds'][target],
            fit_cap=resources['role_hard_seconds']['fit_'+target],
            fit_nonupdate_remaining=resources['fit_setup_save_allowance_seconds'])
    value=dict(status='C4_COMPLETE_ROUTE_PREFIT_PASS' if all(x['complete_route_fits'] for x in decisions.values())
        else 'C4_BLOCKED_RESOURCE',phase=phase,timings=timings,decisions=decisions,
        additional_optimizer_probes=0,cold_rows_discarded=False,
        actual_lower_bound_required_worker_seconds={k:v['required_worker_seconds'] for k,v in decisions.items()},
        original_model_objective_and_scientific_thresholds_preserved=True)
    write(root/('PREFIT_HEAD_AND_TAIL.json' if phase=='head' else 'TAIL_BOUNDARY_REPRICE.json'),value)
    if value['status']!='C4_COMPLETE_ROUTE_PREFIT_PASS':
        raise TimeoutError('Complete fixed C4 route exceeds actual worker or fit-role bound; no retained fallback or extension')
    return value


def run(packet,grant,phase,*,started,notebook_pid):
    import ctypes
    if (os.name!='posix' or phase not in ('head','tail') or os.getppid()!=notebook_pid
            or started>time.monotonic()):
        raise PermissionError('One actual owner-manual notebook and original monotonic phase clock')
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=notebook_pid:
        raise RuntimeError('Install original parent-death group teardown')
    resources,_=authorize(packet,grant,numerical=True)
    allowed=sorted(os.sched_getaffinity(0))
    if len(allowed)<2:raise RuntimeError('Two CPU cores for the two active T4 ranks')
    os.sched_setaffinity(0,set(allowed[:2]))
    root=absolute(resources['output_root']);root.mkdir(parents=True,exist_ok=True)
    control=root/(phase+'_control');control.mkdir(exist_ok=False)
    before={p.relative_to(root).as_posix():fp(p) for p in root.rglob('*') if p.is_file()}
    write(control/'START.json',dict(UTC=datetime.now(timezone.utc).isoformat(),phase=phase,
        role_nonce=resources['role_nonces'][phase],resource_identity=fp(packet),
        owner_manual_only=True,expected_kernel=resources['notebooks'][phase],
        provider_run_fields={k:os.environ.get(k,'NOT_EXPOSED_BY_PROVIDER') for k in
            ('KAGGLE_KERNEL_RUN_TYPE','KAGGLE_KERNEL_ID','KAGGLE_KERNEL_VERSION_ID','KAGGLE_KERNEL_SESSION_ID')}))
    status='C4_TECHNICAL_STOP';error=None
    try:
        if phase=='head':
            for role,ranks in [('diagnostic_single',[0]),('diagnostic_dual',[0,1]),('initialize',[0,1])]:
                worker_group(resources,packet,grant,root,role,ranks,started,phase)
            single=read(root/'workers/diagnostic_single_rank0/RESULT.json')
            if not single['actual_sealed_C3_baseline_two_arm_H16_parity']:
                raise ValueError('C3 baseline reuse must pass the actual pinned production comparison')
            prefit(resources,root,started,'head')
            worker_group(resources,packet,grant,root,'fit_head',[0,1],started,phase)
            midpoint=read(root/'C4_MIDPOINT.receipt.json')
            if midpoint['cursor']!=16384 or midpoint['pair_event_cursor']!=256:
                raise ValueError('Only the exact registered ordinary/paired midpoint')
            status='C4_HEAD4096_COMPLETE_PENDING_OWNER_SIDE_ACCEPTANCE'
        else:
            accepted=read(absolute(resources['head_acceptance_path']))
            if (accepted['status']!='HEAD4096_SEALED_ACCEPTED_FOR_C4_TAIL'
                    or accepted['resource_identity']!=resources['self_identity']):
                raise PermissionError('Actual exact C4 head acceptance before the planned tail')
            for name,want in accepted['files'].items():
                if fp(root/name)!=want:raise ValueError('Imported accepted head stays immutable')
            prefit(resources,root,started,'tail')
            for role,ranks in [('fit_tail',[0,1]),('evaluate_final',[0]),('demo',[0])]:
                worker_group(resources,packet,grant,root,role,ranks,started,phase)
            status='C4_NATIVE8192_AND_FIXED_EVALUATION_COMPLETE_PENDING_LOCAL_CLOSURE'
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc))
        if isinstance(exc,TimeoutError):status='C4_BLOCKED_RESOURCE'
    write(control/'NATIVE_DISPOSITION.json',dict(status=status,error=error,phase=phase,
        whole_seconds_before_export=time.monotonic()-started,automatic_retry=False,
        scientific_qualification=read(root/'C4_scored/C4_SCIENTIFIC_QUALIFICATION.json')
            if (root/'C4_scored/C4_SCIENTIFIC_QUALIFICATION.json').is_file() else 'NOT_MEASURED',
        actual_default_presentation_model='C0',actual_viewing='PENDING',saved_verifier='NOT_RUN'))
    current={p.relative_to(root).as_posix():fp(p) for p in root.rglob('*') if p.is_file()}
    if any(current.get(k)!=v for k,v in before.items()):raise ValueError('Imported historical/head artifact modified')
    delta={k:v for k,v in current.items() if k not in before}
    if sum(x['bytes'] for x in delta.values())>resources['phase_new_output_bytes'][phase]:
        raise MemoryError('Complete new raw outputs, full logits and checkpoints exceed exact cap')
    stored=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    worst=sum(x['bytes'] for x in delta.values())+resources['export_header_reserve_bytes']
    if stored+worst+resources['mounted_input_reserve_bytes'][phase]>resources['working_tree_bytes']:
        raise MemoryError('Working storage includes archives, inputs and raw output duplicates')
    write(control/'FINAL_SEAL.json',dict(status=status,files=delta,imported_head_dependencies=before,
        role_nonce=resources['role_nonces'][phase],phase=phase))
    seal=fp(control/'FINAL_SEAL.json')
    bundle=ROOT/('C4_'+phase.upper()+'_OUTPUT_BUNDLE.zip')
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name in sorted(delta):archive.write(root/name,root.relative_to(ROOT).as_posix()+'/'+name)
        archive.write(control/'FINAL_SEAL.json',control.relative_to(ROOT).as_posix()+'/FINAL_SEAL.json')
    elapsed=time.monotonic()-started
    if elapsed>resources['worker_seconds'][phase]:
        error=dict(type='TimeoutError',message='Whole actual native phase including export exceeded its cap')
        status='C4_BLOCKED_RESOURCE'
    exported=dict(status=status,phase=phase,phase_control=control.relative_to(ROOT).as_posix(),
        identity=fp(bundle),seal=seal,resource_identity=fp(packet),whole_worker_seconds=elapsed,
        cap=resources['worker_seconds'][phase],raw_new_bytes=sum(x['bytes'] for x in delta.values()),
        head_import_unchanged=True,export_is_delta=phase=='tail',error=error,agent_provider_GPU_starts=0)
    write(ROOT/('C4_'+phase.upper()+'_EXPORT_RECEIPT.json'),exported)
    return exported



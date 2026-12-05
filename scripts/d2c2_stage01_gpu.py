"""One exact manually granted Kaggle FP32 migration profile; no retained fit.

Parent is standard-library only. Child is isolated in a Linux process group,
with one logical CPU and explicit host/VRAM/time/call/output bounds. No source
arrays, pretrained weights, old model, network or experiment retry is admitted.
"""
import argparse
import copy
from collections import Counter
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CAP=240
HOST=8*1024**3
VRAM=14*1024**3
DISK=512*1024**2
RESERVE=20


def write(path,value):
    path=Path(path)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def fp(path):
    p=Path(path)
    with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(bytes=p.stat().st_size,sha256=sha)
def rss(pid):
    try:
        lines=Path(f'/proc/{pid}/status').read_text().splitlines()
        return int(next(x.split()[1] for x in lines if x.startswith('VmRSS:')))*1024
    except (FileNotFoundError,StopIteration):return 0


def validate_grant(path):
    v=json.loads(Path(path).read_text())
    if v.get('status')!='GRANTED' or not v.get('raw_reply') or v.get('wall_seconds')!=CAP or not v.get('manual_start_only') or v.get('retained_updates')!=0:raise PermissionError('Exact GPU migration grant required before CUDA import or query')
    manifest=json.loads((ROOT/'BUNDLE_MANIFEST.json').read_text())
    if v['bundle_manifest_sha256']!=fp(ROOT/'BUNDLE_MANIFEST.json')['sha256']:raise PermissionError('GPU grant code-package binding')
    for name,want in manifest['files'].items():
        if fp(ROOT/name)!=want:raise ValueError('Bound package changed: '+name)
    return v


class Meter:
    def __init__(self,out,start):
        self.directory=out;self.start=start;self.counts=Counter();self.peak={}
        # The closed v9 attempt consumed one encoder and two decoder forwards.
        # Deduct them from the same original remote envelope, not a fresh one.
        self.caps=dict(D2_encoder_forwards=63,D2_decoder_forwards=78,C2_full_or_cached_forward_invocations=160,
                       D2_backward_calls=48,C2_backward_calls=48,D2_optimizer_attempts=10,D2_optimizer_successes=10,
                       C2_optimizer_attempts=10,C2_optimizer_successes=10,synthetic_H32_requests=2,synthetic_generated_frames=64,synthetic_image_ID_predictions=4096)
        self.journal=(out/'GPU_COUNTER_JOURNAL.log').open('xb',buffering=0)
    def check(self):
        import torch
        if time.monotonic()-self.start>=CAP-RESERVE:raise TimeoutError('GPU profile terminal reserve')
        host=rss(os.getpid());gpu=torch.cuda.memory_reserved();allocated=torch.cuda.memory_allocated()
        self.peak={k:max(self.peak.get(k,0),v) for k,v in dict(host_RSS=host,GPU_reserved=gpu,GPU_allocated=allocated).items()}
        if host>HOST or gpu>VRAM or sum(p.stat().st_size for p in self.directory.rglob('*') if p.is_file())>DISK:raise MemoryError('Exact host/VRAM/output bound')
    def reserve(self,key,n=1):
        if key not in self.caps or self.counts[key]+n>self.caps[key]:raise ValueError('Exact GPU operation cap '+key)
        self.counts[key]+=n;self.journal.write((json.dumps(dict(counts=dict(self.counts),peak=self.peak,seconds=time.monotonic()-self.start))+'\n').encode());self.check()
    def optimizer_step(self,kind,opt):
        self.reserve(kind+'_optimizer_attempts');opt.step();self.reserve(kind+'_optimizer_successes')


def child(grant_path,out):
    validate_grant(grant_path)
    clock=json.loads((out/'START.json').read_text());start=clock['monotonic']
    if not sys.platform.startswith('linux'):raise RuntimeError('Linux Kaggle supervisor required')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['TMPDIR']=str(out/'tmp');(out/'tmp').mkdir()
    for name,folder in [('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton'),('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','xdg')]:
        os.environ[name]=str(out/'tmp'/folder)
    import tempfile
    tempfile.tempdir=str(out/'tmp')
    from pollux.quality_recovery.d2c2.host_policy import audit_hook,verified_null_device
    null_device=verified_null_device();sys.addaudithook(audit_hook(out))
    # Exercise the actual Linux device before importing the library chain.
    for mode,buffering in [('r+b',-1),('rb',-1),('wb',-1),('rb',0),('wb',0),('r',-1),('w',-1)]:
        with open(os.devnull,mode,buffering=buffering) as stream:
            if any(c in mode for c in 'w+'):
                stream.write(b'probe' if 'b' in mode else 'probe');stream.flush()
    denied=out.parent/(out.name+'_outside_denied.txt')
    try:denied.write_text('must not write')
    except PermissionError:pass
    else:raise AssertionError('Regular outside-file write was admitted')
    write(out/'HOST_AUDIT_PROOF.json',dict(character_device=str(null_device),null_probe_modes=7,outside_regular_write_denied=True,audit_hook_active=True))
    import importlib.util,importlib.metadata
    versions={}
    for name in ('torch','numpy','dill'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    write(out/'IMPORT_PREFLIGHT_BEGIN.json',dict(Python=sys.version,packages=versions,monotonic=time.monotonic(),no_model_constructed=True))
    if importlib.util.find_spec('dill') is not None:__import__('dill')
    import torch
    import torch._dynamo
    import cv2
    write(out/'IMPORT_PREFLIGHT_COMPLETE.json',dict(Python=sys.version,torch=torch.__version__,cv2=cv2.__version__,monotonic=time.monotonic(),guard_active=True))
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('One selected CUDA T4 required; no CPU fallback')
    properties=torch.cuda.get_device_properties(0)
    if 'T4' not in properties.name:raise RuntimeError('Exact T4 hardware expected; record mismatch and stop')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.set_per_process_memory_fraction(min(VRAM/properties.total_memory,1.),0)
    torch.set_default_device('cuda:0');torch.set_default_dtype(torch.float32)
    write(out/'ENVIRONMENT.json',dict(torch=torch.__version__,CUDA=torch.version.cuda,device=properties.name,device_memory=properties.total_memory,
          visible_devices=1,platform_allocated_devices=2,TF32=False,AMP=False,scaler=None,SDPA='MATH',threads=1,FP32=True,source_inputs=0))
    from pollux.quality_recovery.d2c2.integration import Context
    from pollux.quality_recovery.d2c2 import training as tr
    meter=Meter(out,start)
    try:
        ctx=Context(meter,out)
        spec=importlib.util.spec_from_file_location('gpu_stage01_contracts',ROOT/'tests/test_d2c2_stage01.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.C=ctx
        ids={'T01','T02','T04','T06','T07','T08','T09'}
        names=[n for n in unittest.defaultTestLoader.getTestCaseNames(module.Stage01Contracts) if n.split('_')[1] in ids]
        log=io.StringIO();result=unittest.TextTestRunner(stream=log,verbosity=2,failfast=True).run(unittest.TestSuite(module.Stage01Contracts(n) for n in names))
        (out/'BACKEND_TEST_LOG.txt').write_text(log.getvalue())
        write(out/'BACKEND_RECEIPT.json',dict(success=result.wasSuccessful(),tests=result.testsRun,evidence=ctx.evidence,failures=[dict(test=str(x[0]),traceback=x[1]) for x in result.failures+result.errors],source_checks_pending=True))
        if not result.wasSuccessful():raise RuntimeError('GPU backend contract failure; no profile or fallback')
        rows={}
        for kind in ('D2','C2'):
            ctx.reset();model=ctx.d2 if kind=='D2' else ctx.c2;model.train();opt=tr.optimizer(model)
            if kind=='D2':
                mask=torch.zeros(16,64,64,dtype=torch.bool);mask[:8,20:23,20:23]=True
                batch=dict(rgb=ctx.synthetic_rgb,ball_mask=mask,visible=torch.arange(16)<8);step=tr.d2_step;micro=4
            else:batch=ctx.synthetic_batch(4);step=tr.c2_step;micro=1
            actual=[];saved_path=out/(kind+'_DISPOSABLE_CHECKPOINT.pt');expected=None;checkpoint_proof=None;component_start=time.monotonic()
            for i in range(8):
                if i==6:
                    # The final two physical timed operations execute the same
                    # next step before/after a real full-state restoration.
                    # Eight physical profile operations, logical endpoint7;
                    # no hidden ninth optimizer call or retained update.
                    tr.checkpoint(saved_path,model,opt,6,kind)
                if i==7:
                    replacement=type(model)(meter);replacement_opt=tr.optimizer(replacement)
                    cursor=tr.restore(saved_path,replacement,replacement_opt,kind)
                    if cursor!=6:raise AssertionError('Actual saved sampler cursor')
                    model=replacement;opt=replacement_opt
                    if kind=='D2':ctx.d2=model
                    else:ctx.c2=model
                torch.cuda.synchronize();tick=time.perf_counter();event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True);event0.record()
                value=step(model,opt,batch,micro,meter);event1.record();torch.cuda.synchronize()
                row=dict(index=i+1,logical_update=min(i+1,7),restored_replay=i==7,phase='warmup' if i<2 else 'timed',wall_seconds=time.perf_counter()-tick,CUDA_event_seconds=event0.elapsed_time(event1)/1000,**value)
                actual.append(row);write(out/f'{kind}_PROFILE_STEP_{i+1:02d}.json',row)
                if i==6:expected=dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=tr.rng_state(),loss=value)
                if i==7:
                    def same(a,b):
                        if isinstance(a,torch.Tensor):return torch.equal(a,b)
                        if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
                        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
                        if hasattr(a,'dtype'):
                            import numpy as np
                            return np.array_equal(a,b)
                        return a==b
                    if not all([same(expected['model'],model.state_dict()),same(expected['optimizer'],opt.state_dict()),same(expected['rng'],tr.rng_state()),same(expected['loss'],value)]):raise AssertionError('GPU full-state original/restored next step differs')
                    checkpoint_proof=dict(model_optimizer_CPU_and_CUDA_RNG_exact=True,cursor=6,original_and_replayed_logical_step=7,physical_profile_operations=8,logical_endpoint=7,retained_updates=0)
                    saved_path.unlink();expected=None
            timed=[x['wall_seconds'] for x in actual[2:]];mean=sum(timed)/6
            rows[kind]=dict(steps=actual,mean_timed_seconds=mean,max_timed_seconds=max(timed),conservative_seconds_per_update=max(max(timed),mean*1.25),
                            effective_batch=16 if kind=='D2' else 4,microbatch=micro,accumulation=4,FP32=True,checkpoint_continuation_proof=checkpoint_proof,whole_component_seconds_including_checkpoint_IO=time.monotonic()-component_start,reset=ctx.reset(),retained_updates=0)
            write(out/(kind+'_PROFILE.json'),rows[kind]);del opt
        write(out/'GPU_PROFILE_COMPLETE.json',dict(status='GPU_BACKEND_AND_DISPOSABLE_PROFILES_COMPLETE_SOURCE_INTEGRATION_SEPARATE',components=rows,counts=dict(meter.counts),peak=meter.peak,retained_D2_updates=0,retained_C2_updates=0))
    except BaseException as exc:
        write(out/'GPU_FAILURE.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
    finally:
        meter.journal.close();write(out/'GPU_COUNTERS.json',dict(counts=dict(meter.counts),peak=meter.peak,seconds=time.monotonic()-start))


def parent(grant_path,out,*,child_script_path=None):
    start=time.monotonic();validate_grant(grant_path)
    if out.exists():raise FileExistsError('One attempt only; preserve previous output and request exact exception')
    out.mkdir(parents=True);write(out/'START.json',dict(monotonic=start,epoch=time.time(),cap=CAP,reserve_inside_cap=RESERVE))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    child_process=None;reason=None;peak_host=0
    try:
        with (out/'CHILD_STDOUT.txt').open('xb') as log:
            child_process=subprocess.Popen([sys.executable,'-B','-u',str(child_script_path or __file__),'--child','--grant',str(grant_path),'--out',str(out)],env=env,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
            while child_process.poll() is None:
                peak_host=max(peak_host,rss(child_process.pid))
                if time.monotonic()-start>=CAP-RESERVE:raise TimeoutError('Stop with20second shutdown reserve')
                if peak_host>HOST or rss(os.getpid())>128*1024**2:raise MemoryError('GPU worker/supervisor host cap')
                if sum(x.stat().st_size for x in out.rglob('*') if x.is_file())>DISK:raise OSError('GPU private output cap')
                time.sleep(.05)
            code=child_process.wait()
    except BaseException as exc:
        reason=repr(exc)
        if child_process is not None and child_process.poll() is None:os.killpg(child_process.pid,signal.SIGKILL)
        code=child_process.wait(timeout=10) if child_process is not None else None
    stopped=dict(exit_code=code,reason=reason,process_group_closed=True,peak_host_RSS=peak_host,whole_seconds=time.monotonic()-start)
    write(out/'STOPPED.json',stopped)
    files={p.relative_to(out).as_posix():fp(p) for p in sorted(out.rglob('*')) if p.is_file()}
    write(out/'FINAL_SEAL.json',dict(status='COMPLETE' if code==0 and reason is None else 'TECHNICAL_STOP',files=files,stopped=stopped,retained_updates=0,source_reads=0))
    write(out/'TERMINAL.json',dict(status='COMPLETE' if code==0 and reason is None else 'TECHNICAL_STOP',seal=fp(out/'FINAL_SEAL.json'),whole_seconds=time.monotonic()-start,within_cap=time.monotonic()-start<=CAP))
    if code!=0 or reason is not None:raise RuntimeError('GPU profile stopped; inspect sealed evidence; no retry')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--grant',required=True,type=Path);a.add_argument('--out',required=True,type=Path);a.add_argument('--child',action='store_true');v=a.parse_args()
    if v.child:
        try:child(v.grant,v.out.resolve())
        except BaseException as exc:
            if not (v.out/'GPU_FAILURE.json').exists():write(v.out/'GPU_FAILURE.json',dict(error=repr(exc),traceback=traceback.format_exc()))
            if not (v.out/'GPU_COUNTERS.json').exists() and not (v.out/'GPU_COUNTER_JOURNAL.log').exists():write(v.out/'GPU_COUNTERS.json',dict(counts={},stopped_before_model_construction=True))
            raise
    else:parent(v.grant,v.out.resolve())

"""Exact future R01 authority and finite worker metering; no Torch at import."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[3]
PREP=ROOT/'configs/quality_recovery/r01_20261129_r1'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def fp(p):
    p=Path(p)
    with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(bytes=p.stat().st_size,sha256=digest)


def absolute(p):return (ROOT/Path(p)).resolve() if not Path(p).is_absolute() else Path(p).resolve()


def authority(resource_path,grant_path,*,verify_code=True,require_auxiliary=False):
    from . import OUTLINE_SHA256,TERMS,WEIGHTS
    resources,owner=read(resource_path),read(grant_path)
    if (owner.get('status')!='GRANTED' or owner.get('scope')!='R01_ONE_COMPLETE_R3_EXECUTION'
            or not owner.get('raw_reply') or owner.get('resource_identity')!=fp(resource_path)):
        raise PermissionError('Exact new R01 full-stage owner resource grant required')
    if not (owner.get('new_study_exception_accepted') and owner.get('source_support_accepted')
            and owner.get('owner_manual_GPU_only') and owner.get('no_automatic_retry')):
        raise PermissionError('Prospective R3 exception/support/manual/no-retry boundaries')
    if owner.get('accepted_source_support_identity')!=resources['source_admission_identity']:
        raise PermissionError('Actual measured source support acceptance')
    if resources['outline_sha256']!=OUTLINE_SHA256 or resources['candidate']!='R3':raise PermissionError('Exact one adopted R3 candidate')
    if resources['terms']!=list(TERMS) or resources['weights']!=list(WEIGHTS):raise PermissionError('One unchanged eight-term objective')
    if resources['retained_updates']!=5586 or resources['frame_draws']!=89372:raise PermissionError('Full original meaningful fit')
    if resources['precision']!='FP32' or resources['active_T4s']!=2:raise PermissionError('No implicit precision/topology fallback')
    if resources['future_dynamics_updates']!=0:raise PermissionError('No retained dynamics training')
    if resources['DEV_reads']!=0 or resources['FINAL_reads']!=0:raise PermissionError('Reserved cohorts forbidden')
    if verify_code:
        binding=read(absolute(resources['code_binding_path']))
        if fp(absolute(resources['code_binding_path']))!=resources['code_binding_identity']:raise PermissionError('Bound R01 executable code')
        for name,want in binding['files'].items():
            if fp(absolute(name))!=want:raise PermissionError('R01 code/config drift: '+name)
    if require_auxiliary:
        auxiliary=read(absolute(resources['auxiliary_receipt_path']))
        if auxiliary['producer_binding_identity']!=resources['code_binding_identity'] or auxiliary['status']!='R01_AUXILIARY_REFERENCES_PRODUCED':raise PermissionError('Exactly authorized auxiliary producer')
        generated=auxiliary['generated_inputs']
        if set(generated)!=set(resources['derived_input_rules']):raise PermissionError('No undeclared derived inputs')
        for name,want in generated.items():
            if want['bytes']>resources['derived_input_rules'][name]['maximum_bytes'] or fp(absolute(name))!=want:raise PermissionError('Derived auxiliary input identity/bound')
        overlap=read(absolute(resources['source_overlap_receipt_path']))
        if (overlap['status']!='SOURCE_OVERLAP_COMPLETION_VERIFIED'
                or overlap['source_admission_identity']!=resources['source_admission_identity']
                or not overlap['eligibility_and_areas_equal_all_prior_owner_rows']):
            raise PermissionError('Finish omitted source-overlap columns without changing accepted supervision')
        resources=dict(resources,input_identities={**resources['input_identities'],**generated})
    return dict(resources,self_identity=fp(resource_path)),owner


class ModelMeter:
    def __init__(self,meter,prefix):self.meter,self.prefix=meter,prefix
    def reserve(self,key,n=1):
        if key not in ('D2_encoder_forwards','D2_decoder_forwards'):raise ValueError('Unchanged codec operation names only')
        self.meter.reserve(self.prefix+key[len('D2'):],n)


class Meter:
    def __init__(self,resources,role,out,started):
        self.resources,self.role,self.out,self.started=resources,role,Path(out),started
        self.caps=resources['caps'][role];self.counts=Counter();self.peak={};self.last_check=0.
        self.journal=(self.out/'COUNTERS.log').open('xb',buffering=0)
    def reserve(self,key,n=1):
        if key not in self.caps or type(n)!=int or n<0 or self.counts[key]+n>self.caps[key]:raise RuntimeError('Exact R01 operation cap: '+key)
        self.counts[key]+=n
        self.journal.write((json.dumps(dict(counts=dict(self.counts),seconds=time.monotonic()-self.started))+'\n').encode())
        if time.monotonic()-self.started>=self.resources['worker_seconds']-self.resources['terminal_reserve_seconds']:raise TimeoutError('R01 full-stage deadline with seal reserve')
        if time.monotonic()-self.last_check>=.2:self.check()
    def can_begin_step(self):
        needed=dict(R3_encoder_forwards=2,R3_decoder_forwards=2,R3_backward_calls=2,R3_optimizer_attempts=1,
                    R3_optimizer_physical_successes=1,R3_committed_logical_steps=1,R3_control_all_reduces=8)
        return (all(self.counts[k]+n<=self.caps.get(k,-1) for k,n in needed.items())
                and time.monotonic()-self.started<self.resources['worker_seconds']-self.resources['terminal_reserve_seconds'])
    def check(self):
        import torch
        import resource
        from scripts.d2c2_stage01_gpu import rss
        host=rss(os.getpid());high=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        values=dict(host_RSS=host,peak_host_RSS=high,GPU_reserved=torch.cuda.memory_reserved(),GPU_allocated=torch.cuda.memory_allocated(),GPU_peak_reserved=torch.cuda.max_memory_reserved(),GPU_peak_allocated=torch.cuda.max_memory_allocated())
        self.peak={k:max(self.peak.get(k,0),v) for k,v in values.items()}
        if max(host,high)>self.resources['rank_RSS_bytes'] or values['GPU_peak_reserved']>self.resources['VRAM_reserved_bytes_per_device']:raise MemoryError('R01 actual worker memory bound')
        if time.monotonic()-self.started>=self.resources['worker_seconds']-self.resources['terminal_reserve_seconds']:raise TimeoutError('R01 full-stage deadline')
        if sum(p.stat().st_size for p in absolute(self.resources['output_root']).rglob('*') if p.is_file())>self.resources['output_bytes']:raise RuntimeError('R01 private output cap')
        self.last_check=time.monotonic()
    def close(self):
        failure=None;error=None
        try:self.check()
        except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));error=exc
        self.journal.close()
        write(self.out/'COUNTERS.json',dict(counts=dict(self.counts),peak=self.peak,close_check_failure=failure,scope='Actual role operations; attempts remain charged on failure'))
        if error is not None:raise error


def seed_model(factory,meter,device,*,prefix='R3',rank=0):
    import random
    import numpy as np
    import torch
    from ..d2c2.pipeline import model_on_device
    from ..d2c2.training import state_digest
    torch.manual_seed(20261128);np.random.seed(20261128);random.seed(20261128)
    model=model_on_device(factory,ModelMeter(meter,prefix),device).train()
    if state_digest(model)!='a7e00a3965d9a646381bc6ee8f486953cd2be9d4c64e37ea6290d163304ab15c':
        raise ValueError('R3 must reproduce actual D2 scratch initialization, no seed shopping')
    torch.manual_seed(20261128+1009*rank)
    return model


def safe_rng(rank):
    import torch
    import numpy as np
    import random
    value=np.random.get_state()
    return dict(torch=torch.get_rng_state(),numpy=[value[0],value[1].tolist(),int(value[2]),int(value[3]),float(value[4])],python=random.getstate(),cuda_local=torch.cuda.get_rng_state(rank),rank=rank)


def restore_safe_rng(value,rank):
    import torch
    import numpy as np
    import random
    if value['rank']!=rank:raise ValueError('Rank-owned RNG restoration')
    torch.set_rng_state(value['torch'].cpu());n=value['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]));random.setstate(value['python']);torch.cuda.set_rng_state(value['cuda_local'].cpu(),rank)


def verify_fresh_rng(rank):
    """Compare to private generators; do not reset the live production streams."""
    import torch
    import numpy as np
    import random
    from ..d2c2.state_compare import compare_exact
    actual=safe_rng(rank);seed=20261128+1009*rank
    n=np.random.RandomState(20261128).get_state()
    expected=dict(torch=torch.Generator(device='cpu').manual_seed(seed).get_state(),
        cuda_local=torch.Generator(device=torch.device('cuda',rank)).manual_seed(seed).get_state(),rank=rank,
        numpy=[n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])],python=random.Random(20261128).getstate())
    comparison=compare_exact(actual,expected)
    if not comparison['equal']:raise ValueError('Fresh original CPU/device/NumPy/Python random streams required')
    return dict(status='EXACT_FRESH_STREAMS_VERIFIED',rank=rank,torch_seed=seed,numpy_python_seed=20261128,
        CPU_state_sha256=hashlib.sha256(actual['torch'].cpu().numpy().tobytes()).hexdigest(),
        device_state_sha256=hashlib.sha256(actual['cuda_local'].cpu().numpy().tobytes()).hexdigest(),
        global_streams_reset_by_check=False)


def check_optimizer_devices(opt,device):
    import torch
    for value in opt.state.values():
        for key,tensor in value.items():
            if isinstance(tensor,torch.Tensor):
                expected=torch.device('cpu') if key=='step' else device
                if tensor.device!=expected:raise ValueError('Optimizer device policy: '+key)

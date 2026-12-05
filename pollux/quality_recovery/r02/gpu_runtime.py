"""Exact R02 main authority, input closure and counters. No Torch on import."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from . import OUTLINE_SHA256,TERMS,WEIGHTS,UPDATES,FRAME_DRAWS

ROOT=Path(__file__).resolve().parents[3]


def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def fp(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return dict(bytes=p.stat().st_size,sha256=h.hexdigest())
def absolute(p):return (ROOT/Path(p)).resolve() if not Path(p).is_absolute() else Path(p).resolve()


def authority(resource_path,grant_path):
    if not Path(grant_path).is_file():raise PermissionError('Exact full-stage R02 grant absent; setup cannot load a model')
    r,g=read(resource_path),read(grant_path)
    if (g.get('status')!='GRANTED' or g.get('scope')!='R02_ONE_COMPLETE_R4_EXECUTION'
            or not g.get('raw_reply') or g.get('resource_identity')!=fp(resource_path)):
        raise PermissionError('Exact new whole-stage R4 grant required; setup grant cannot load weights')
    for key in ['R02_exception_adopted','six_preservation_guards_adopted','actual_source_support_accepted',
                'whole_route_planning_account_accepted','owner_manual_GPU_only','no_automatic_retry']:
        if g.get(key) is not True:raise PermissionError('Exact owner boundary missing: '+key)
    if r.get('scope')!='R02_ONE_COMPLETE_R4_EXECUTION' or r['outline_sha256']!=OUTLINE_SHA256 or r['candidate']!='R4':
        raise PermissionError('One exact R02 v1.1.1 candidate')
    if r['terms']!=list(TERMS) or r['weights']!=list(WEIGHTS) or r['retained_updates']!=UPDATES or r['frame_draws']!=FRAME_DRAWS:
        raise PermissionError('No loss/schedule/fit reduction or alternative')
    if r['precision']!='FP32' or r['active_T4s']!=2 or r['trainable_parameters']!=739203 or r['encoder_updates']!=0:
        raise PermissionError('Full original model, decoder-only, twoT4 FP32')
    if any(r[k]!=0 for k in ['future_dynamics_updates','DEV_reads','FINAL_reads','new_sources','ROM_calls','retries','publications']):
        raise PermissionError('No extra study, reserved cohort, automatic retry or publication')
    if g.get('accepted_source_support_identity')!=r['source_admission_identity']:
        raise PermissionError('Actual measured nonobject support must be accepted')
    binding=absolute(r['code_binding_path'])
    if fp(binding)!=r['code_binding_identity']:raise PermissionError('Exact main production code binding')
    for name,want in read(binding)['files'].items():
        if fp(absolute(name))!=want:raise PermissionError('Bound executable/config drift: '+name)
    if set(r['required_protected_inputs'])!=set(r['input_identities']):raise PermissionError('Complete declared input graph, no omitted receipt')
    verified={}
    for name,want in r['input_identities'].items():
        path=absolute(name)
        if not path.is_relative_to(ROOT) or not path.is_file():raise PermissionError('Admitted workspace input only: '+name)
        if fp(path)!=want:raise PermissionError('Protected input identity changed: '+name)
        verified[name]=want
    source=read(absolute(r['source_admission_path']))
    if fp(absolute(r['source_admission_path']))!=r['source_admission_identity']:
        raise PermissionError('Measured source admission bytes')
    if source['term_eligible_owners']['verified_nonobject']!=22252 or not source['all_R01_term_vectors_and_areas_exact']:
        raise PermissionError('Accepted actual source support and unchanged original eight terms')
    if r['producer_identities']['R3_native_seal']!=fp(absolute(r['R3_native_seal_path'])):
        raise PermissionError('Historical R3 native producer is independent of new runtime')
    # All paths and bytes are checked before configure() can touch CUDA. In
    # particular, provenance receipts are declared as active protected inputs.
    return dict(r,self_identity=fp(resource_path),protected_input_graph_verified=verified),g


class ModelMeter:
    def __init__(self,meter,prefix):self.meter,self.prefix=meter,prefix
    def reserve(self,key,n=1):
        if key not in ('D2_encoder_forwards','D2_decoder_forwards'):raise ValueError('Native codec operation names only')
        self.meter.reserve(self.prefix+key[2:],n)


class Meter:
    def __init__(self,resources,role,out,started):
        self.resources,self.role,self.out,self.started=resources,role,Path(out),started
        self.caps=resources['caps'][role];self.counts=Counter();self.peak={};self.last_check=0.
        self.journal=(self.out/'COUNTERS.log').open('xb',buffering=0)
    def reserve(self,key,n=1):
        if key not in self.caps or type(n)!=int or n<0 or self.counts[key]+n>self.caps[key]:raise RuntimeError('Exact R02 operation cap: '+key)
        self.counts[key]+=n
        self.journal.write((json.dumps(dict(counts=dict(self.counts),seconds=time.monotonic()-self.started))+'\n').encode())
        if time.monotonic()-self.started>=self.resources['worker_seconds']-self.resources['terminal_reserve_seconds']:raise TimeoutError('R02 reserve protected')
        if time.monotonic()-self.last_check>=.2:self.check()
    def can_begin_step(self):
        needed=dict(R4_encoder_forwards=2,R4_decoder_forwards=2,R4_backward_calls=2,R4_optimizer_attempts=1,
                    R4_optimizer_physical_successes=1,R4_committed_logical_steps=1,R4_control_all_reduces=8,R4_clipping_operations=1)
        return all(self.counts[k]+n<=self.caps.get(k,-1) for k,n in needed.items()) and time.monotonic()-self.started<self.resources['worker_seconds']-self.resources['terminal_reserve_seconds']
    def check(self):
        import torch
        import resource
        from scripts.d2c2_stage01_gpu import rss
        host=rss(os.getpid());high=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        values=dict(host_RSS=host,peak_host_RSS=high,GPU_reserved=torch.cuda.memory_reserved(),GPU_allocated=torch.cuda.memory_allocated(),
                    GPU_peak_reserved=torch.cuda.max_memory_reserved(),GPU_peak_allocated=torch.cuda.max_memory_allocated())
        self.peak={k:max(self.peak.get(k,0),v) for k,v in values.items()}
        if max(host,high)>self.resources['rank_RSS_bytes'] or values['GPU_peak_reserved']>self.resources['VRAM_reserved_bytes_per_device']:
            raise MemoryError('R02 actual memory envelope')
        if time.monotonic()-self.started>=self.resources['worker_seconds']-self.resources['terminal_reserve_seconds']:raise TimeoutError('R02 work deadline')
        if sum(p.stat().st_size for p in absolute(self.resources['output_root']).rglob('*') if p.is_file())>self.resources['output_bytes']:
            raise RuntimeError('R02 private output budget')
        self.last_check=time.monotonic()
    def close(self):
        failure=None;error=None
        try:self.check()
        except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));error=exc
        self.journal.close();write(self.out/'COUNTERS.json',dict(counts=dict(self.counts),peak=self.peak,close_check_failure=failure))
        if error is not None:raise error


# Existing exact native RNG and optimizer-device helpers, without old authority.
from ..r01.gpu_runtime import safe_rng,restore_safe_rng,check_optimizer_devices,verify_fresh_rng

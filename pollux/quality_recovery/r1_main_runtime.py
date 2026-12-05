"""Fresh scoped A-pilot IO, resource checks and native boundary wrappers."""
from __future__ import annotations
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
PREP=ROOT/'.cache/quality_recovery/r1_main_20261122_a_pilot01_preparation'
RUN=ROOT/'.cache/quality_recovery/r1_main_20261122_a_pilot01'
FROZEN=ROOT/'.cache/quality_recovery/r1_main_20261122_v32_pregrant/prepared'
ROM=ROOT/'.venv/Lib/site-packages/ale_py/roms/pong.bin'
ROM_JSON=ROM.parent/'md5.json'
ROM_SHA='41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3'
DISK=1536*1024**2
MEMORY=2*1024**3

def require(ok,why):
    if not ok:raise ValueError('R1 A-pilot: '+why)
def fp(path):
    with Path(path).open('rb') as f:return {'sha256':hashlib.file_digest(f,'sha256').hexdigest(),'bytes':os.fstat(f.fileno()).st_size}
def record(path):return {'path':Path(path).resolve().relative_to(ROOT).as_posix(),**fp(path)}
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def array_sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def used():return sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()) if RUN.exists() else 0

def write(path,obj):
    path=Path(path);require(path.resolve().is_relative_to(RUN.resolve()) or path.resolve().is_relative_to(PREP.resolve()),'New namespace only')
    text=obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    payload=text.encode();require(not path.exists(),'Preserve existing '+str(path))
    if path.resolve().is_relative_to(RUN.resolve()):require(used()+len(payload)<=DISK,'Private disk cap')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(payload);f.flush()

def grants():
    require(not (PREP/'AUTHORITY_CLOSED.json').exists(),'Pilot authority closed')
    g=read(PREP/'RESOURCE_AUTHORIZATION.json');m=read(PREP/'MASTER_SCOPE_DECISION.json')
    binding=read(FROZEN/'R1_MAIN_EXACT_OWNER_DECISION_BINDING.json')
    require(g['plan']==binding['plan'] and m['plan']==binding['plan'],'Exact approved plan')
    require(g['cost']==binding['cost'] and m['regime']=='A' and m['preserve_R1_3_owner_stop'] is True,'A owner STOP preserved')
    require(g['CPU_seconds']==600 and g['CPU']==1 and g['memory_bytes']==MEMORY and g['output_bytes']==DISK,'Exact600/1CPU/2GiB/1.5GiB')
    require(g['TRAIN_slots']==4 and g['DEV_FINAL_model_GPU']==0 and g['retry_resume']==0,'Four TRAIN only')
    require(g['native_ROM_explicit_scope'] is True and m['one_fixed_study_allocation_approved'] is True,'Two scoped owner decisions')
    require(g['caps']==read(FROZEN/'R1_MAIN_FINITE_NATIVE_CALL_AND_COST_PROPOSAL.json')['A_pilot']['caps'],'Exact35 caps')
    for item in (g,m):require(hashlib.sha256(item['owner_answer'].encode()).hexdigest()==item['owner_answer_utf8_SHA256'],'Original UTF8 answer')
    return g

class Limits:
    def __init__(self,seconds):self.start=time.monotonic();self.end=self.start+seconds;self.poll=0
    def check(self):
        require(time.monotonic()<self.end,'Worker phase time exhausted')
        if time.monotonic()-self.poll>=1:
            self.poll=time.monotonic()
            from .r1o_io import memory
            require(memory()['private_commit_bytes']<MEMORY and used()<DISK,'Memory/output cap')

class Meter:
    def __init__(self,caps,check):
        self.caps=caps.copy();self.counts=dict.fromkeys(caps,0);self.check=check;self.context='entry';self.sequence=0
        self.file=(RUN/'NATIVE_DISPATCH_LEDGER.jsonl').open('x',encoding='utf-8',newline='\n')
    def event(self,event_type,/,**fields):
        self.sequence+=1
        self.file.write(canonical({'sequence':self.sequence,'event':event_type,'context':self.context,**fields})+'\n');self.file.flush()
    def reserve(self,category):
        self.check();require(category in self.caps and self.counts[category]<self.caps[category],'Pre-dispatch cap/unknown API '+category)
        self.counts[category]+=1;self.event('RESERVED',category=category,count=self.counts[category])
    def invoke(self,category,fn,*args,**kwargs):
        self.reserve(category)
        try:return fn(*args,**kwargs)
        except BaseException as exc:
            try:self.event('FAILED_CHARGED',category=category,error=repr(exc))
            except BaseException:pass
            raise

class State:
    def __init__(self,raw,meter):self.raw=raw;self.meter=meter
    def serialize(self):
        # Approved abstract serialize reservation maps to the actual installed
        # pybind state API, not to a nonexistent ALEState.serialize method.
        raw=self.meter.invoke('ALEState.serialize',self.raw.__getstate__)
        value=bytes(raw[0]);require(0<len(value)<=65536,'Serialized SystemState bound');return value
    def mode(self):return self.meter.invoke('ALEState.mode',self.raw.getCurrentMode)
    def difficulty(self):return self.meter.invoke('ALEState.difficulty',self.raw.getDifficulty)

class Native:
    def __init__(self,raw,meter):self.raw=raw;self.meter=meter
    def __getattr__(self,name):
        category='ALE.'+name;require(category in self.meter.caps,'Unregistered actual ALE API '+name)
        def call(*args,**kwargs):
            if name=='loadROM':require(Path(args[0]).resolve()==ROM.resolve(),'Exact local ROM path')
            if name=='restoreSystemState':
                require(len(args)==1 and isinstance(args[0],State),'Only captured full-state restores');args=(args[0].raw,)
            result=self.meter.invoke(category,getattr(self.raw,name),*args,**kwargs)
            return State(result,self.meter) if name=='cloneSystemState' else result
        return call

def guard(stage, meter=None):
    banned={'torch','tensorflow','jax','cupy','kaggle','ocatari','atariari','requests','urllib3'}
    if stage!='capture':banned|={'ale_py','gymnasium','gym'}
    require(not banned.intersection(sys.modules),'Forbidden runtime already imported')
    class Deny(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            head=fullname.split('.')[0]
            if head in banned:raise PermissionError('R1 forbidden module '+fullname)
            if stage=='verify' and fullname.rsplit('.',1)[-1] in {'r1_main_capture','r1_main_analysis','r1_main_policy','r1_main_features','pq1_rgb','pq1_ram','pq1_e1v2_r2_rgb','pq1_e1v2_r2_ram','ps7_exposure','ps7_analysis'}:
                raise PermissionError('Cold verifier must not import producer acceptance/selection '+fullname)
    sys.meta_path.insert(0,Deny())
    state={'rom_context':None}
    def audit(event,args):
        if event in {'socket.connect','socket.connect_ex','socket.getaddrinfo','subprocess.Popen','os.system'}:raise PermissionError('No worker external actions')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] if len(args)>2 else 0
            mutation=isinstance(mode,str) and any(x in mode for x in 'wax+') or isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if mutation:require(p.is_relative_to(RUN.resolve()),'Worker write outside current run');return
            require(not p.name.lower().startswith('.env') and not {v.lower() for v in p.parts}&{'.aws','.codex','.agents'},'Secrets forbidden')
            if p==ROM.resolve():
                require(stage=='capture' and meter is not None and state['rom_context'] in {'SHA','MD5'},'Fresh exact ROM read context')
                meter.reserve('ROM_sha256_byte_reads' if state['rom_context']=='SHA' else 'ROM_md5_byte_reads')
            elif p.suffix.lower() in {'.bin','.rom','.a26','.pt','.pth'}:raise PermissionError('Other ROM/weights forbidden')
            if p==ROM_JSON.resolve():
                require(stage=='capture' and meter is not None,'ROM registry only in capture');meter.reserve('ROM_registry_json_reads')
            if p.suffix.lower() in {'.npz','.npy'}:require(p.is_relative_to(RUN.resolve()),'Only newly captured TRAIN arrays')
    sys.addaudithook(audit)
    return state

def save_npz(path,arrays):
    import numpy as np
    import zipfile
    amount=sum(v.nbytes for v in arrays.values())
    require(used()+amount+1048576<DISK,'Atomic source reservation without compression assumption')
    require(all(not v.dtype.hasobject for v in arrays.values()),'No source object/pickle arrays')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.npz.pending')
    require(not path.exists() and not tmp.exists(),'No source overwrite/resume')
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for key,value in arrays.items():
            with z.open(key+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,value,allow_pickle=False)
    tmp.rename(path);return record(path)

def load_npz(info):
    import numpy as np
    import zipfile
    p=ROOT/info['path'];require(p.resolve().is_relative_to(RUN.resolve()) and record(p)==info,'New source identity')
    with zipfile.ZipFile(p) as z:require(sum(v.file_size for v in z.infolist())<512*1024**2,'Bounded expansion')
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

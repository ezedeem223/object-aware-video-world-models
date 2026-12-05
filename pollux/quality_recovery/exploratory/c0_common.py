"""Small EX-B2 adapter around the existing finite Windows study controls."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from .c0_contracts import digest,require,validate_scientific_amendment

ROOT=Path(__file__).resolve().parents[3]
PREP=ROOT/'configs/quality_recovery/c0_20261127_exb2_pregrant'
STUDY=ROOT/'.cache/quality_recovery/r1s_closed56_exploratory_video_learning_20261125_r1/exb2_20261127_r1'
OUTLINE_SHA='a671c910ee87e07c55f53f08c1957ec7b2e7fc4d28da7475d8d205c8833f422c'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fp(path):
    path=Path(path)
    with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(bytes=path.stat().st_size,sha256=h)


def output(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write((json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())


def grant():
    """No Torch, NumPy, scientific registry or checkpoint before resource grant."""
    path=PREP/'owner_decisions/EX_B2.json'
    require(path.exists(),'EX_B2_NOT_AUTHORIZED: exact resource grant absent; scientific amendment is not a resource grant')
    g=read(path);p=read(PREP/'PROTOCOL.json');binding=read(PREP/'FROZEN_BINDING.json')
    a=read(PREP/'owner_decisions/SCIENTIFIC_AMENDMENT.json');validate_scientific_amendment(a,OUTLINE_SHA)
    require(g.get('raw_reply') and g.get('explicit_scope_accepted') is True,'Actual exact owner resource reply')
    require(g.get('scope')==p['scope']=='EX-B2-ONE-C0-FEASIBILITY','Fresh named feasibility scope')
    require(g.get('binding_sha')==binding['binding_sha']==digest(binding['payload']),'Same frozen executable binding')
    require(fp(PREP/'PROTOCOL.json')['sha256']==binding['payload']['protocol_sha'],'Bound protocol')
    for key in ('hard_cumulative_seconds','worker_memory_bytes','supervisor_memory_bytes','output_bytes','device','threads','caps'):
        require(g.get(key)==p[key],'Exact resource approval '+key)
    require(g.get('disposable_optimizer_calls')==5 and g.get('retained_C0_updates')==0 and g.get('C1_updates')==0,'Pilot only; no retained model authority')
    require(g.get('GPU_jobs')==g.get('reserved_DEV_reads')==g.get('FINAL_reads')==g.get('retries')==0,'Forbidden resource capabilities')
    for name,want in binding['payload']['files'].items():require(fp(ROOT/name)==want,'Bound executable or metadata drift '+name)
    p['protocol_sha']=binding['payload']['protocol_sha'];return p


def io_guard(p,stage):
    inputs={str((ROOT/name).resolve()) for name in p['stage_external_inputs'][stage]}
    outputs={str((STUDY/name).resolve()) for name in p['stage_inputs'][stage]}
    scientific_roots=[ROOT/'.cache',ROOT/'reports/quality_recovery']
    def hook(event,args):
        if event in ('socket.connect','socket.getaddrinfo'):raise PermissionError('Offline EX-B2 only')
        if event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.truncate','os.rename'):
            paths=args[:2] if event=='os.rename' else args[:1]
            for value in paths:
                if isinstance(value,(str,bytes,os.PathLike)):
                    require(Path(os.fsdecode(value)).resolve().is_relative_to(STUDY),'EX-B2 filesystem mutation outside new namespace')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] if len(args)>2 else 0
        mutation=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        require(not mutation or path.is_relative_to(STUDY),'EX-B2 writes only to new namespace')
        require(path.name.lower() not in ('.env','credentials','credentials.json'),'No credential access')
        binary=path.suffix.lower() in ('.npz','.npy','.pt','.pth','.bin','.rom','.a26')
        structured_science=path.suffix.lower() in ('.json','.csv') and any(path.is_relative_to(r) for r in scientific_roots)
        if not mutation and (binary or structured_science):
            require(str(path) in inputs or str(path) in outputs,'EX-B2 stage scientific input denied '+path.name)
    sys.addaudithook(hook)


class Meter:
    def __init__(self,p,stage,started):self.p=p;self.stage=stage;self.started=started;self.counts=Counter();self.peak={};self.next_check=0
    def reserve(self,key,n=1):
        require(n>=0 and self.counts[key]+n<=self.p['caps'][self.stage].get(key,0),'EX-B2 finite cap '+key)
        self.counts[key]+=n;self.check()
    def check(self):
        require(time.monotonic()-self.started<self.p['hard_cumulative_seconds']-self.p['terminal_reserve_seconds'],'EX-B2 elapsed and terminal reserve')
        if time.monotonic()<self.next_check:return
        self.next_check=time.monotonic()+1
        from ..r1_main40_cold_v13_runtime import observer
        info=observer.memory();self.peak={k:max(self.peak.get(k,0),v) for k,v in info.items()}
        require(max(info['working_set_bytes'],info['private_commit_bytes'])<=self.p['worker_memory_bytes'],'EX-B2 worker memory')
        require(sum(q.stat().st_size for q in STUDY.rglob('*') if q.is_file())<=self.p['output_bytes'],'EX-B2 private disk')


def load_members(path,identity,members,meter,prefix):
    import numpy as np
    meter.reserve(prefix+'_hash_passes');require(fp(path)==identity,'Cached input hash before '+Path(path).name)
    meter.reserve(prefix+'_opens');result={}
    with np.load(path,allow_pickle=False) as z:
        require(set(members)<=set(z.files),'Declared cached members exist')
        for name in members:
            meter.reserve(prefix+'_members');value=z[name].copy();meter.reserve(prefix+'_bytes',value.nbytes);result[name]=value
    meter.reserve(prefix+'_hash_passes');require(fp(path)==identity,'Cached input hash after '+Path(path).name)
    return result


def save_arrays(path,arrays,meter):
    import numpy as np
    with Path(path).open('xb') as f:np.savez_compressed(f,**arrays)
    meter.reserve('generated_hash_passes');return fp(path)


def read_input(name,p,meter):
    path=ROOT/name;meter.reserve('registry_hash_passes');require(fp(path)==p['input_identities'][name],'Scientific metadata identity')
    meter.reserve('registry_reads');value=read(path)
    meter.reserve('registry_hash_passes');require(fp(path)==p['input_identities'][name],'Scientific metadata unchanged')
    return value

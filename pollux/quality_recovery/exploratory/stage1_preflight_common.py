"""Exact Stage 1 preflight grant and bounded selective IO, reusing EX-B jobs."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import sys
import time

from .contracts import require,digest

ROOT=Path(__file__).resolve().parents[3]
PREP=ROOT/'configs/quality_recovery/stage1_20261127_pregrant'
SOURCE=ROOT/'.cache/quality_recovery/r1s_closed56_exploratory_video_learning_20261125_r1/exb_data_codec01'
STUDY=SOURCE.parent/'exb1p_20261127_r1'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def fp(p):
    p=Path(p)
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(bytes=p.stat().st_size,sha256=h)
def output(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def grant():
    path=PREP/'owner_decisions/EX_B1_P.json'
    require(path.exists(),'EX_B1_P_NOT_GRANTED: reference acceptance is not the exact preflight resource grant')
    a=read(path);p=read(PREP/'PROTOCOL.json');b=read(PREP/'FROZEN_BINDING.json')
    require(a['scope']==p['scope']=='EX-B1-P' and a['raw_reply'] and a['explicit_scope_accepted'] is True,'Current exact EX-B1-P owner reply')
    require(a['binding_sha']==b['binding_sha']==digest(b['payload']),'Exact Stage1 preflight binding')
    require(a['protocol_sha']==b['payload']['protocol_sha']==fp(PREP/'PROTOCOL.json')['sha256'],'Exact Stage1 protocol')
    for k in ('hard_cumulative_seconds','worker_memory_bytes','supervisor_memory_bytes','output_bytes','device','threads','caps'):
        require(a[k]==p[k],'Current exact resource '+k)
    for name,want in b['payload']['files'].items():require(fp(ROOT/name)==want,'Bound code/reference drift '+name)
    require(p['device']=='cpu' and p['threads']==1,'CPU1 preflight only')
    require(a['retained_updates']==a['GPU_jobs']==a['reserved_DEV_reads']==a['FINAL_reads']==0,'No retained/GPU/reserved data right')
    return p


def io_guard(protocol,stage):
    allowed={Path(x).resolve() for x in []}
    if stage=='audit':
        allowed.update((SOURCE/name).resolve() for name in protocol['derived_inputs'])
        allowed.update((ROOT/s['arrays']['path']).resolve() for s in protocol['diagnostic_original_sources'])
        allowed.update((ROOT/s['arrays']['path']).resolve() for s in protocol['calibration_original_sources'])
    elif stage=='fitpilot':
        allowed.update((STUDY/name).resolve() for name in ('FIT_DATA.npz','FIT_OWNERS.json','FIT_SUPPORT.json'))
        allowed.add((ROOT/protocol['D1_path']).resolve())
    else:
        allowed.update((SOURCE/name).resolve() for name in protocol['verification_derived_inputs'])
        allowed.add((STUDY/'FIT_DATA.npz').resolve())
        allowed.add((STUDY/'CAL_NATURAL_BASELINE32.npz').resolve())
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] if len(args)>2 else 0
        writes=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        require(not writes or p.is_relative_to(STUDY),'Writes confined to the new preflight namespace')
        if p.name.lower() in ('.env','credentials','credentials.json'):raise PermissionError('No credentials in local preflight')
        if not writes and p.suffix.lower() in ('.npz','.npy','.pt','.pth','.ckpt','.rom','.bin','.a26'):
            require(p in allowed,'Stage-specific scientific input denied: '+p.name)
        if stage=='fitpilot' and not writes and p.is_relative_to(ROOT/'.cache') and p.suffix.lower()=='.json':
            require(p.parent==STUDY and p.name in ('FIT_OWNERS.json','FIT_SUPPORT.json','GLOBAL_START.json','fitpilot_ADMISSION.json','fitpilot_IDENTITY.json'),
                    'Trainer cannot read diagnostic JSON labels/outputs')
    sys.addaudithook(hook)


class Meter:
    def __init__(self,p,stage,started):
        self.p=p;self.stage=stage;self.started=started;self.counts=Counter();self.peak={}
    def reserve(self,key,n=1):
        require(key in self.p['caps'][self.stage],'Unregistered resource '+key)
        require(self.counts[key]+n<=self.p['caps'][self.stage][key],'Finite '+self.stage+' '+key)
        self.counts[key]+=n;self.check()
    def check(self):
        from ..r1_main40_cold_v13_runtime import observer
        require(time.monotonic()-self.started<self.p['hard_cumulative_seconds'],'One cumulative preflight clock')
        m=observer.memory();self.peak={k:max(self.peak.get(k,0),v) for k,v in m.items()}
        require(max(m['working_set_bytes'],m['private_commit_bytes'])<=self.p['worker_memory_bytes'],'Preflight worker memory')
        require(sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())<=self.p['output_bytes'],'Preflight output bound')


def load_derived(name,members,protocol,meter):
    import numpy as np
    allowed=protocol['derived_inputs'] if meter.stage=='audit' else protocol['verification_derived_inputs']
    require(name in allowed and set(members)<=set(allowed[name]['members']),'Exact source/member allowlist')
    path=SOURCE/name;want=allowed[name]['identity'];meter.reserve('derived_archive_opens')
    with path.open('rb') as f:
        meter.reserve('derived_hash_passes');require(hashlib.file_digest(f,'sha256').hexdigest()==want['sha256'],'Saved input before hash')
        f.seek(0)
        with np.load(f,allow_pickle=False) as z:
            values={}
            for key in members:
                meter.reserve('derived_member_decompressions');v=z[key].copy();meter.reserve('derived_member_bytes',v.nbytes);values[key]=v
        f.seek(0);meter.reserve('derived_hash_passes');require(hashlib.file_digest(f,'sha256').hexdigest()==want['sha256'],'Saved input after hash')
    return values


def frame_sha(frame):
    import numpy as np
    require(frame.shape==(3,64,64) and frame.dtype==np.uint8,'Canonical RGB64 target layout')
    return hashlib.sha256(b'INTER_AREA64|CHW|uint8|3,64,64|'+np.ascontiguousarray(frame).tobytes()).hexdigest()
def token_sha(tokens):
    import numpy as np
    require(tokens.shape==(16,) and tokens.dtype==np.int64 and tokens.min()>=0 and tokens.max()<64,'Exact native16-code grid')
    return hashlib.sha256(b'D1|int64|4,4|'+np.ascontiguousarray(tokens).tobytes()).hexdigest()

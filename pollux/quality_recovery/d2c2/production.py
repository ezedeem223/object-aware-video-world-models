"""Source-owned terminal D2 evaluator, one GO-only cache and C2 cache loader.

All neural entrypoints require an explicit downstream phase meter. The Stage01
meter has none of these rights. Existing masks/reductions are reused; this
module does not fit a detector or create a new cohort.
"""
from collections import Counter
from pathlib import Path
import math
import numpy as np
import torch
from . import runtime as c
from .codec import disk_ids,collate_ids
from .evaluation import ordinary,paired_case,summarize_rows,d2_decision
from .training import state_digest,tensor_window


def arm_ids(data,rid,parent,arm):
    p=data.parents[rid,parent];past=[data.keymap[rid,'NATURAL',None,None,p['elapsed']+h] for h in range(-4,1)]
    future=[data.keymap[rid,'BRANCH',parent,arm,h] for h in range(1,33)]
    stream=data.streams['|'.join(map(str,(rid,'BRANCH',parent,arm)))]
    return past,future,stream


@torch.no_grad()
def d2_terminal(codec,data,registry,units,old_d1,out,meter):
    if not getattr(meter,'allow_d2_terminal',False):raise PermissionError('D2 terminal evaluation requires its exact downstream grant')
    codec.eval();before=state_digest(codec);device=next(codec.parameters()).device;out=Path(out);out.mkdir()
    arms=registry['evaluation_arms'];c.require(len(arms)==55 and len(units)==39,'Original fixed55/39 cohort')
    selected=set();lookup={}
    for a in arms:
        key=(a['root_id'],a['parent'],a['arm']);past,future,stream=arm_ids(data,*key);lookup[key]=(past,future,stream)
        selected.update((past[-1],future[7]))
    for u in units:
        r=u['case']
        for a in r['pair'].split('_vs_'):selected.add(lookup[r['root_id'],r['parent'],a][1][r['h']-1])
    selected=sorted(selected);reconstructed={};ids={}
    for start in range(0,len(selected),4):
        ii=selected[start:start+4];x=torch.as_tensor(data.frames(ii)['rgb'],device=device).float()/255
        image,z=codec(x)
        for i,pred,grid in zip(ii,image.cpu().numpy(),disk_ids(z)):
            reconstructed[i]=pred;ids[i]=grid.reshape(64)
        meter.check()
    ordinary_rows=[];paired_rows=[]
    for a in arms:
        rid,parent,arm=a['root_id'],a['parent'],a['arm'];past,future,stream=lookup[rid,parent,arm];h=8;i=future[7]
        source=data.frames([i])['rgb'][0];raw=data.frames([past[-1]])['rgb'][0];m=data.eval_masks(i)
        masks={k:m[k] for k in ('ball','player','opponent','background')};first=next((j+1 for j,x in enumerate(stream['labels']['rewards']) if x!=0),None)
        valid=stream['valid'][7];regime='AT_OR_AFTER_SCORE' if first is not None and h>=first else 'PRE_SCORE'
        for method,image in [('raw_RGB_copy',raw),('same_code_copy',reconstructed[past[-1]]),('D2_true_code',reconstructed[i])]:
            values=ordinary(source,image,masks) if valid else {k:None for k in (*masks,'whole_image')}
            ordinary_rows.append(dict(**a,family_id=data.records[i]['family_id'],h=8,method=method,source_valid=valid,source_score_regime=regime,**values))
    aliases=[]
    for u in units:
        r=u['case'];a,b=r['pair'].split('_vs_');pa,fa,sa=lookup[r['root_id'],r['parent'],a];pb,fb,sb=lookup[r['root_id'],r['parent'],b];h=r['h'];ia,ib=fa[h-1],fb[h-1]
        true_a,true_b=data.frames([ia,ib])['rgb'];mask=np.zeros(4096,bool);mask[u['evaluation_source_ball_indices']]=True;mask=mask.reshape(64,64)
        valid=sa['valid'][h-1] and sb['valid'][h-1] and (r['score_boundary'] is None or h<r['score_boundary'])
        methods=dict(raw_RGB_copy=(data.frames([pa[-1]])['rgb'][0],data.frames([pb[-1]])['rgb'][0]),same_code_copy=(reconstructed[pa[-1]],reconstructed[pb[-1]]),D2_true_code=(reconstructed[ia],reconstructed[ib]))
        for method,(ga,gb) in methods.items():paired_rows.append(dict(**paired_case(true_a,true_b,ga,gb,r,mask,valid),method=method))
        aliases.append(dict(**r,whole_grid_alias=bool(np.array_equal(ids[ia],ids[ib])),hamming_distance=int(np.count_nonzero(ids[ia]!=ids[ib])),tokens=64,diagnostic_not_causal_ownership=True))
    summaries={method:summarize_rows(ordinary_rows,paired_rows,method) for method in ('raw_RGB_copy','same_code_copy','D2_true_code')}
    gate=d2_decision(summaries['D2_true_code'],summaries['raw_RGB_copy'],summaries['same_code_copy'],old_d1,membership_verified=True,technical_complete=True)
    c.require(state_digest(codec)==before,'No D2 inference mutation')
    gate.update(codec_state_sha=before,fit_support_identity=c.fp(data.path/'SOURCE_SUPPORT.json'))
    np.savez(out/'D2_SOURCE_RECONSTRUCTIONS.npz',owner_indices=np.asarray(selected,np.int64),tokens=np.stack([ids[i] for i in selected]).astype(np.uint16),frames=np.stack([reconstructed[i] for i in selected]))
    counts=np.bincount(np.concatenate([ids[i] for i in selected]).astype(np.int64),minlength=512);prob=counts[counts>0]/counts.sum()
    diagnostic=dict(scope='fixed mandatory gate source frames only',frames=len(selected),token_count=int(counts.sum()),used_IDs=int((counts>0).sum()),entropy_bits=float(-(prob*np.log2(prob)).sum()),counts=counts.tolist(),pair_aliases=aliases,not_an_AR_lower_bound=True,trajectory_metrics='NOT_MEASURED')
    c.output(out/'ORDINARY_METRICS.json',dict(rows=ordinary_rows));c.output(out/'PAIRED_METRICS.json',dict(rows=paired_rows));c.output(out/'D2_SUMMARIES.json',summaries)
    c.output(out/'D2_TOKEN_DIAGNOSTICS.json',diagnostic);c.output(out/'D2_GATE.json',gate)
    return gate


@torch.no_grad()
def build_cache(codec,data,gate,out,meter,checkpoint_identity):
    if not getattr(meter,'allow_cache_build',False) or gate['status']!='GO':raise PermissionError('Exactly one B cache only after the required D2 GO and conditional grant')
    before=state_digest(codec)
    c.require(before==gate['codec_state_sha'] and c.fp(data.path/'SOURCE_SUPPORT.json')==gate['fit_support_identity'],'Exact GO codec and source ownership')
    out=Path(out);out.mkdir();codec.eval();device=next(codec.parameters()).device
    target=np.lib.format.open_memmap(out/'D2_B_IDS.npy',mode='w+',dtype=np.uint16,shape=(data.count,64))
    for start in range(0,data.count,4):
        indices=list(range(start,min(start+4,data.count)));x=torch.as_tensor(data.frames(indices)['rgb'],device=device).float()/255
        _,z=codec.encode(x);target[start:start+len(indices)]=disk_ids(z).reshape(-1,64);meter.check()
    target.flush();del target
    c.require(state_digest(codec)==before,'Frozen D2 during one B cache')
    manifest=dict(status='FROZEN_D2_GO_CACHE',codec_state_sha=before,checkpoint_identity=checkpoint_identity,fit_support_identity=gate['fit_support_identity'],
                  count=data.count,spatial_tokens=64,vocabulary=512,levels=[8,8,8],storage='uint16',runtime='int64',identity=c.fp(out/'D2_B_IDS.npy'),ownership_identity=c.fp(data.path/'FIT_OWNERS.json'),
                  old_D1_cache_used=False,reserved_DEV_FINAL_access=False)
    c.output(out/'CACHE_MANIFEST.json',manifest);return manifest


class CacheData:
    def __init__(self,data,path,expected_state_sha):
        self.data=data;self.path=Path(path);self.manifest=c.read(self.path/'CACHE_MANIFEST.json')
        m=self.manifest
        c.require(m['status']=='FROZEN_D2_GO_CACHE' and m['codec_state_sha']==expected_state_sha and m['count']==data.count and m['storage']=='uint16','Exact new D2 cache interface')
        c.require(c.fp(self.path/'D2_B_IDS.npy')==m['identity'] and c.fp(data.path/'FIT_OWNERS.json')==m['ownership_identity'],'Cache bytes and ownership identity')
        self.tokens=np.load(self.path/'D2_B_IDS.npy',mmap_mode='r')
        c.require(self.tokens.shape==(data.count,64) and self.tokens.dtype==np.uint16,'Actual512-ID disk schema')
    def window(self,row):
        value=self.data.window(row,include_rgb=False);z=self.tokens[value['owner_indices']]
        if z.min()<0 or z.max()>511:raise ValueError('Cache ID range before narrowing/collating')
        return tensor_window(value,collate_ids(z,device='cpu'))

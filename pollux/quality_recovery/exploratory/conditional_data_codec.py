# Additive correction for explicit past-context clarification; v1 bytes preserved.
"""Prepared EX-B worker. Real use requires both current hash-bound owner grants.

This module has no dataset/model import side effects. Existing metered subset
reader is reused unchanged; it does not decode state/RAM/repeat1 members.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from . import STUDY_ID,D1_SHA
from .contracts import require,validate_owner_scopes,digest

ROOT=Path(__file__).resolve().parents[3]
PREP=ROOT/'.cache/quality_recovery/exploratory_20261125_context_amendment01'
ORIGINAL_PREP=ROOT/'.cache/quality_recovery/exploratory_20261125_pregrant_v101'
STUDY=ROOT/'.cache/quality_recovery'/STUDY_ID/'exb_data_codec01'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fp(path):
    path=Path(path)
    with path.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
    return {'bytes':path.stat().st_size,'sha256':h}


def output(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    with path.open('xb') as stream:stream.write(payload)


def grant():
    binding=read(PREP/'FROZEN_BINDING.json')
    a_path=ORIGINAL_PREP/'owner_decisions/EX_A.json';b_path=PREP/'owner_decisions/EX_B.json'
    require(a_path.exists() and b_path.exists(),'EXPLORATORY_RENEWED_EX_B_REQUIRED: past-context implementation changed')
    a,b=read(a_path),read(b_path)
    require(a['binding_sha']==binding['payload']['retained_EX_A_original_binding'],'Retained approved EX-A identity')
    require(a['scope']=='EX-A' and a['explicit_scope_accepted'] is True and a['raw_reply'] and a['partition']=='B' and a['former_DEV_reuse'] is True,'Explicit unchanged EX-A')
    require(a['old_results_preserved']==['SAVED_REVIEW_UNDERCOVERED','R1_S_UNDERCOVERED'],'Historical outcomes')
    require(b['scope']=='EX-B' and b['study_id']==STUDY_ID and b['binding_sha']==binding['binding_sha'] and b['explicit_scope_accepted'] is True and b['raw_reply'],'Renewed exact EX-B')
    require(binding['binding_sha']==digest(binding['payload']),'Current binding')
    for name,want in binding['payload']['files'].items():require(fp(ROOT/name)==want,'Bound byte drift '+name)
    protocol=read(PREP/'EX_B_PROTOCOL.json')
    for name in ('hard_cumulative_seconds','worker_memory_bytes','output_bytes'):
        require(b.get(name)==protocol[name],'Exact approved resource '+name)
    require(b.get('source_root_ids')==[s['root_id'] for s in protocol['sources']],'Exact approved TRAIN sources')
    require(b.get('device')=='cpu' and b.get('threads')==1,'CPU one-thread scope')
    for k in ('optimizer_updates','GPU_jobs','ALE_calls','ROM_reads','DEV_neural_forwards','FINAL_reads','retries'):
        require(b.get(k)==0,'Forbidden operation '+k)
    return protocol


class Meter:
    def __init__(self,protocol,started):
        self.protocol=protocol;self.started=started;self.counts=Counter();self.peak={};self.next_check=0
    def reserve(self,key,n=1):
        require(n>=0 and self.counts[key]+n<=self.protocol['caps'].get(key,0),'EX-B finite reservation '+key)
        self.counts[key]+=n;self.check()
    def check(self):
        from ..r1_main40_cold_v13_runtime import observer
        require(time.monotonic()-self.started<self.protocol['hard_cumulative_seconds'],'Shared EX-B elapsed cap')
        if time.monotonic()<self.next_check:return
        self.next_check=time.monotonic()+1
        info=observer.memory()
        self.peak={k:max(self.peak.get(k,0),v) for k,v in info.items()}
        require(max(info['private_commit_bytes'],info['working_set_bytes'])<=self.protocol['worker_memory_bytes'],'EX-B RAM')
        require(sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())<=self.protocol['output_bytes'],'EX-B private disk')


def wanted_members(source):
    fields=('native_rgb','frames','actions','rewards','terminated','truncated')
    names=['reset_native_rgb','reset_frames']+['nat__'+f for f in fields]
    for p in source['parents']:
        for t in p['tapes']:
            if t['repeat']==0:names += [f'p{p["number"]}__{t["arm"]}__r0__'+f for f in fields]
    return names


def io_guard(protocol):
    allowed={(ROOT/s['arrays']['path']).resolve() for s in protocol['sources']}
    allowed.add((ROOT/protocol['D1_path']).resolve())
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve()
        mode=args[1];flags=args[2] if len(args)>2 else 0
        mutating=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        require(not mutating or p.is_relative_to(STUDY),'Writes stay inside the fresh study')
        if p.suffix.lower() in ('.npz','.npy','.pt','.pth','.bin','.rom','.a26'):
            require(p in allowed or p.is_relative_to(STUDY),'Denied non-allowlisted scientific input '+p.name)
        require(p.name.lower() not in ('.env','credentials','credentials.json'),'No credentials in local saved-only experiment')
    sys.addaudithook(hook)


def run(protocol,started):
    import numpy as np
    import cv2
    import torch
    from .diagnostics import ball_roi,paired_measurement,threshold_from_calibration,decision
    from ..r1s.subset_reader import load_root
    from pollux.phase3 import load_config,load_model,codec_hash
    meter=Meter(protocol,started);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    def denied(*a,**kw):raise PermissionError('EX-B forbids optimizers and GPU')
    torch.optim.Optimizer.__init__=denied
    meter.reserve('D1_checkpoint_loads');meter.reserve('D1_hash_passes')
    model=load_model(ROOT/protocol['D1_path'],load_config(ROOT/'configs/phase3_main_tf.json'),device='cpu')
    model.eval().requires_grad_(False);codec_before=codec_hash(model)
    index=[];pairs=[];reachability=[];frame_total=0;decode_total=0;duplicate_rows=0
    past_records=[];past_payload={'native':[],'real':[],'codes':[]}
    from .context_diagnostics import native_center,analyze_contexts,combined_decision
    families=protocol['families'];calibration=protocol['calibration_families'];seen_windows={}
    # Immutable source metadata fixes ordering, pulse, and case registry before any inference.
    for source in protocol['sources']:
        meter.check();rid=source['root_id'];family=families[rid]
        d=load_root(source,'EXB',meter,allowed_base=ROOT/Path(source['arrays']['path']).parent,wanted=wanted_members(source))
        frames=np.concatenate([d['reset_frames'][None],d['nat__frames']])
        native=np.concatenate([d['reset_native_rgb'][None],d['nat__native_rgb']])
        require(len(frames)==source['natural_steps']+1,'Natural true successor retained')
        for rgb,frame in zip(native,frames):
            require(np.array_equal(cv2.resize(rgb,(64,64),interpolation=cv2.INTER_AREA).transpose(2,0,1),frame),'Pinned real preprocessing')
        def encode(values):
            out=[]
            for k in range(0,len(values),32):
                batch=values[k:k+32];meter.reserve('encode_frames',len(batch))
                meter.reserve('encoder_forward_calls')
                with torch.no_grad():z=model.encode(torch.from_numpy(batch.copy()).float()/255).cpu().numpy()
                require(z.shape==(len(batch),16) and z.dtype.kind in 'iu' and int(z.min())>=0 and int(z.max())<64,'Exact native discrete vocabulary')
                out.append(z)
            return np.concatenate(out)
        codes=encode(frames);frame_total+=len(frames)
        def decode(values):
            out=[]
            for k in range(0,len(values),32):
                batch=values[k:k+32];meter.reserve('decode_frames',len(batch))
                meter.reserve('decoder_forward_calls')
                with torch.no_grad():x=model.decode(torch.from_numpy(batch.copy()).long()).cpu().numpy()
                require(x.shape==(len(batch),3,64,64) and np.isfinite(x).all(),'Complete finite native decoded frame')
                out.append(x)
            return np.concatenate(out)
        def add_windows(images,actions,*,stream,parent=None,arm=None,origin_t=0):
            nonlocal duplicate_rows
            hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in images]
            for t in range(len(actions)-19):
                key=digest([hashes[t:t+21],actions[t:t+20].tolist()])
                row={'root_id':rid,'family_id':family,'original_role':source['role'],'new_role':'TRAIN_EXPLORATORY',
                    'stream':stream,'parent':parent,'arm':arm,'start':origin_t+t,'key':key,'repeat':0,'valid_transitions':20,
                    'statistical_unit':family,'is_isolated_pulse':False,'direct_action_label':'SOURCE_METADATA_JOIN_REQUIRED'}
                if key in seen_windows:
                    old=index[seen_windows[key]]
                    old.setdefault('duplicate_owners',[]).append(row);duplicate_rows+=1
                    if old['family_id']!=family:
                        # Static/reset windows need not be eligible under the old dynamic matcher.
                        # Preserve every owner and exclude this exact window in ALL families.
                        # This does not amend the old graph or silently create a new family.
                        old['excluded_cross_component_exact_duplicate']=True
                else:seen_windows[key]=len(index);index.append(row)
        add_windows(frames,d['nat__actions'],stream='NATURAL')
        # Replace 320 generic natural probes by the actual 310 past-context frames.
        locals_=read(ROOT/protocol['local_metadata'][rid])
        for p in source['parents']:
            elapsed=p['elapsed'];n=p['number'];hist=frames[elapsed-4:elapsed+1]
            require(len(hist)==5 and p['past4_actions']==d['nat__actions'][elapsed-4:elapsed].tolist(),'Five genuine past images/four actions')
            meter.reserve('past_context_records')
            current_context=dict(root_id=rid,family_id=family,parent=n,past4_actions=p['past4_actions'],future_reference={})
            past_records.append(current_context)
            past_payload['native'].append(native[elapsed-4:elapsed+1].copy())
            past_payload['real'].append(hist.copy())
            past_payload['codes'].append(codes[elapsed-4:elapsed+1].copy())
            arms={};actions={}
            for tape in p['tapes']:
                if tape['repeat']!=0:continue
                arm=tape['arm'];stem=f'p{n}__{arm}__r0__'
                future=d[stem+'frames'];native_future=d[stem+'native_rgb'];acts=d[stem+'actions']
                require(len(future)==tape['steps'] and np.array_equal(acts,np.array(next(x['actions'] for x in p['registered_actions']['arms'] if x['arm']==arm)[:len(acts)])),'Registered real arm actions')
                for rgb,fr in zip(native_future,future):
                    require(np.array_equal(cv2.resize(rgb,(64,64),interpolation=cv2.INTER_AREA).transpose(2,0,1),fr),'Branch preprocessing')
                z=encode(future);x=decode(z[:16]);frame_total+=len(future);decode_total+=len(x)
                arms[arm]=(future,native_future,z,x);actions[arm]=acts
                boundaries=[c['first_boundary_either'] for c in locals_['pair_cases'] if c['parent']==n and arm in c['pair'].split('_vs_') and c['first_boundary_either'] is not None]
                boundaries += [int(k)+1 for k in np.flatnonzero(d[stem+'rewards']!=0)]
                current_context['future_reference'][arm]=dict(centers=[native_center(im) for im in native_future[:16]],actions=acts[:16].tolist(),score_boundary=min(boundaries,default=None))
                add_windows(np.concatenate([hist,future]),np.concatenate([d['nat__actions'][elapsed-4:elapsed],acts]),stream='BRANCH',parent=n,arm=arm,origin_t=-4)
                np.savez_compressed(STUDY/f'paired_{rid}_{n}_{arm}.npz',decoded=x,codes=z,real=future[:16],actions=acts,
                    native_reference=native_future[:16],rewards=d[stem+'rewards'],terminated=d[stem+'terminated'],truncated=d[stem+'truncated'])
            for contrast in ('UP_vs_DOWN','UP_vs_NOOP','DOWN_vs_NOOP'):
                a,b=contrast.split('_vs_');tail_equal=actions[a][p['pulse']:].tolist()==actions[b][p['pulse']:].tolist()
                sensor=[r['h'] for r in locals_['sensors'] if r['parent']==n and r['pair']==contrast and r['case_kind']=='E1_PRE_SCORE' and r['status']=='NATIVE_BALL_EFFECT_VISIBLE_64']
                anchor=min(sensor) if sensor else None
                for h in range(1,min(16,len(arms[a][0]),len(arms[b][0]))+1):
                    case=next(c for c in locals_['pair_cases'] if c['parent']==n and c['pair']==contrast and c['h']==h)
                    if not case['eligible_pre_score_E1']:continue
                    mask=ball_roi(arms[a][1][h-1],arms[b][1][h-1])
                    m=paired_measurement(arms[a][0][h-1],arms[b][0][h-1],arms[a][3][h-1],arms[b][3][h-1],arms[a][2][h-1],arms[b][2][h-1],mask)
                    pairs.append({'root_id':rid,'family_id':family,'parent':n,'pair':contrast,'h':h,'source_label':case['joint_label'],
                        'anchor':h==anchor,'tail_equal':tail_equal,'pulse':p['pulse'],'score_boundary':case['first_boundary_either'],
                        'ball_roi_flat_indices':[] if mask is None else np.flatnonzero(mask).tolist(),**m})
        from ..r1s.contracts import reachability as source_reachability
        parent_map={p['number']:p for p in source['parents']}
        for window in locals_['masks']:
            if window.get('stream')!='PAIRED_BRANCH_WINDOW':continue
            p=parent_map[window['parent']];a,b=window['pair'].split('_vs_')
            action={r['arm']:r['actions'] for r in p['registered_actions']['arms']};offset=window['start']+4
            case=[r for r in locals_['pair_cases'] if r['parent']==p['number'] and r['pair']==window['pair']]
            effect=next((r['h'] for r in case if r['joint_label']=='E1_PRE_SCORE'),None)
            visible=next((r['h'] for r in locals_['sensors'] if r['parent']==p['number'] and r['pair']==window['pair'] and r['case_kind']=='E1_PRE_SCORE' and r['status']=='NATIVE_BALL_EFFECT_VISIBLE_64'),None)
            boundaries=[r['first_boundary_either'] for r in case if r['first_boundary_either'] is not None]
            axis=source_reachability(context_start=window['start'],effect_h=effect,visible_h=visible,pulse=p['pulse'],history_equal=window['equal_observed_history'],
                prior_actions_equal=(p['past4_actions']+action[a])[offset:offset+4]==(p['past4_actions']+action[b])[offset:offset+4],
                parent_history_equal=all(t['start_exact'] for t in p['tapes']),tail_equal=action[a][p['pulse']:]==action[b][p['pulse']:],
                boundary=min(boundaries,default=None),valid_until=min(t['steps'] for t in p['tapes'] if t['arm'] in (a,b)))
            if not window['all_real_targets_exist']:
                axis['direct_action_target_supported']=False
                axis['labels']=[k for k in axis['labels'] if k!='DIRECT_ACTION_WITHIN_TARGET']
                if 'CENSORED' not in axis['labels']:axis['labels'].append('CENSORED')
            reachability.append({'root_id':rid,'family_id':family,'original_role':source['role'],'new_role':'TRAIN_EXPLORATORY','parent':p['number'],
                'pair':window['pair'],'context_start_relative_parent':window['start'],'source_E1_accepted':effect is not None,**axis})
        np.savez_compressed(STUDY/f'natural_tokens_{rid}.npz',codes=codes,actions=d['nat__actions'],rewards=d['nat__rewards'],
            terminated=d['nat__terminated'],truncated=d['nat__truncated'])
        output(STUDY/f'root_{rid}_complete.json',{'root':rid,'source_identity':source['arrays'],'case_rows':sum(x['root_id']==rid for x in pairs),
            'raw_original_role':source['role'],'prospective_role':'TRAIN_EXPLORATORY','meter':dict(meter.counts)})
        del d,frames,native,codes
    # No provisional accepted index if either mandatory stratum is absent.
    for f in sorted(set(families.values())):
        require(all(any(r['family_id']==f and r['stream']==s and not r.get('excluded_cross_component_exact_duplicate') for r in index) for s in ('NATURAL','BRANCH')),'Empty required family/stream stratum')
    active=[r for r in index if not r.get('excluded_cross_component_exact_duplicate')]
    fs=sorted(set(families.values()))
    for f in fs:
        natural=[r for r in active if r['family_id']==f and r['stream']=='NATURAL']
        branch=[r for r in active if r['family_id']==f and r['stream']=='BRANCH']
        parents=Counter((r['root_id'],r['parent']) for r in branch)
        for r in natural:r['sampling_probability_rational']=str(Fraction(3,4*len(fs)*len(natural)))
        for r in branch:r['sampling_probability_rational']=str(Fraction(1,4*len(fs)*len(parents)*parents[(r['root_id'],r['parent'])]))
    for r in index:
        r.setdefault('sampling_probability_rational','0')
        r['loss_normalization']='per-example 320 valid categorical token mean; draw using rational probability'
    require(sum(Fraction(r['sampling_probability_rational']) for r in index)==1,'Exact family/stratum probability normalization')
    # All 62*5 past frames are batched globally: ceil(310/32)=10 decoder
    # calls, exactly replacing the ten old 32-frame natural-probe calls.
    past_arrays={k:np.stack(v) for k,v in past_payload.items()}
    shape=past_arrays['codes'].shape
    past_arrays['decoded']=decode(past_arrays['codes'].reshape(-1,16)).reshape(shape[0],5,3,64,64)
    decode_total+=shape[0]*5
    np.savez_compressed(STUDY/'PAST_CONTEXT_ARRAYS.npz',**past_arrays)
    context=analyze_contexts(past_records,past_arrays,calibration,check=meter.check,reserve=meter.reserve)
    output(STUDY/'PAST_CONTEXT_CONDITIONAL_DIAGNOSTIC.json',context)
    threshold=threshold_from_calibration(pairs,calibration);outcome=decision(pairs,calibration,threshold)
    require(codec_hash(model)==codec_before,'Codec parameters/buffers changed during inference')
    meter.reserve('D1_hash_passes');require(fp(ROOT/protocol['D1_path'])['sha256']==D1_SHA,'D1 file remains unchanged')
    output(STUDY/'EXPLORATORY_MODEL_DATA_INDEX.json',{'status':'TRAIN_ONLY_PROVISIONAL_NOT_C0_RELEASED','rows':index,
        'duplicate_owners_collapsed':duplicate_rows,'sampler':protocol['sampler'],'DEV_numeric_reads':0,
        'nominal_weight_Kish_ESS':1/sum(float(Fraction(r['sampling_probability_rational']))**2 for r in index),
        'Kish_is_not_independent_sample_count':True,'planned_component_mass_Kish_ESS':len(fs),
        'realized_optimizer_or_gradient_mass':'NOT_RUN'})
    output(STUDY/'SOURCE_ACTION_TARGET_REACHABILITY.json',{'rows':reachability,'not_D1_or_model_learning_evidence':True,
        'direct_parent_pair_units':len({(r['root_id'],r['parent'],r['pair']) for r in reachability if r['direct_action_target_supported']})})
    output(STUDY/'PAIRED_D1_TRAIN_DIAGNOSTIC.json',{'rows':pairs,'calibration_families':calibration,'decision':outcome,
        'encode_frame_reservations':frame_total,'decode_frame_reservations':decode_total,'codec_state_unchanged':codec_before,
        'original_D1_Validation_tuning_exposure':'DISCLOSED; new DEV pipeline independence not cleared','no_causal_model_claim':True})
    output(STUDY/'WORKER_RESULT.json',{'outcome':combined_decision(outcome,context),'future_target_outcome':outcome,'counts':dict(meter.counts),'peak_memory':meter.peak,
        'worker_wall_seconds':time.monotonic()-started,'optimizer_updates':0,'TF_forwards':0,'DEV_neural_forwards':0,'GPU_ALE_ROM_FINAL':0})


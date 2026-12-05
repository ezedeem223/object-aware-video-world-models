"""Independent grouped-input alias audit and image/kinematics recomputation."""
from __future__ import annotations
from collections import defaultdict,Counter
from itertools import combinations
import hashlib
import math


def independent_native_center(image):
    import numpy as np
    region=image[34:194,20:140]
    ys,xs=np.where(np.logical_and.reduce(region==236,axis=2))
    if not xs.size:return None
    return [float((min(xs)+max(xs)+41)*.2),float((min(ys)+max(ys)+69)*32/210)]


def independent_candidates(image):
    """Explicit flood fill, independent of OpenCV connectedComponents."""
    import numpy as np
    x=image.astype(np.float64)/(255 if image.dtype==np.uint8 else 1)
    bg=np.array([144,72,17],np.float64)/255;line=np.array([236,236,236],np.float64)/255-bg
    centered=x.transpose(1,2,0)-bg
    alpha=np.einsum('ijk,k->ij',centered,line)/float(line@line)
    residual=np.max(np.abs(centered-alpha[:,:,None]*line),axis=2)
    mask=(alpha>=.15)&(residual<=.06)
    court=np.zeros((64,64),bool);court[11:59,8:56]=True
    points=set(zip(*np.nonzero(mask&court)));result=[]
    while points:
        seed=min(points);points.remove(seed);todo=[seed];component=[]
        while todo:
            y,z=todo.pop();component.append((y,z))
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    q=y+dy,z+dx
                    if q in points:points.remove(q);todo.append(q)
        if 1<=len(component)<=12:
            weight=sum(max(float(alpha[y,z]),0) for y,z in component)
            result.append([sum((z+.5)*max(float(alpha[y,z]),0) for y,z in component)/weight,
                           sum((y+.5)*max(float(alpha[y,z]),0) for y,z in component)/weight])
    return result


def dist(a,b):return None if a is None or b is None else math.hypot(a[0]-b[0],a[1]-b[1])
def sign(x):return int(x>.125)-int(x<-.125)


def recompute(records,arrays,check=lambda:None):
    import numpy as np
    measured=[]
    for i,r in enumerate(records):
        check();native=[independent_native_center(x) for x in arrays['native'][i]]
        candidates={name:[independent_candidates(x) for x in arrays[key][i]] for name,key in [('rgb64','real'),('decoded','decoded')]}
        tracks={'native':native,**{k:[x[0] if len(x)==1 else None for x in v] for k,v in candidates.items()}}
        calculated={}
        for name,track in tracks.items():
            velocities=[None if a is None or b is None else [b[0]-a[0],b[1]-a[1]] for a,b in zip(track,track[1:])]
            v=velocities[-1]
            calculated[name]=dict(position=track[-1],velocity=v,direction=None if v is None else [sign(v[0]),sign(v[1])],complete_five=all(c is not None for c in track))
            want=r['features']['tracks'][name]
            for actual,expected in zip(track,want):
                if (actual is None)!=(expected is None) or (actual is not None and dist(actual,expected)>2e-6):raise ValueError('Independent past image-only track discrepancy')
            if calculated[name]['direction']!=r['features']['motion'][name]['direction']:raise ValueError('Independent past direction discrepancy')
        measured.append(dict(motion=calculated,tracks=tracks,candidates=candidates))
    # Grouping by complete conditioning inputs is independent of primary's
    # context-pair-first traversal. Outcomes are used only after group formation.
    groups=defaultdict(list)
    for i,r in enumerate(records):
        for arm,f in r['future_reference'].items():
            for h in (1,4,8,16):
                if h>len(f['centers']) or f['centers'][h-1] is None or (f['score_boundary'] is not None and h>=f['score_boundary']):continue
                groups[(tuple(r['past4_actions']),tuple(f['actions'][:h]),h)].append((i,arm,f['centers'][h-1]))
    equal=Counter({k:0 for k in ('native5','rgb64_5','D1_80','D1_last16')});bad=equal.copy();witness={}
    keys=[]
    for i,r in enumerate(records):
        h=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        keys.append(dict(native5=h(arrays['native'][i]),rgb64_5=h(arrays['real'][i]),D1_80=h(arrays['codes'][i]),D1_last16=h(arrays['codes'][i,-1])))
        if keys[-1]!=r['keys']:raise ValueError('Independent history hashes')
    for (_,_,h),cases in groups.items():
        check()
        for a,b in combinations(cases,2):
            if a[0]==b[0]:continue
            if a[0]>b[0]:a,b=b,a
            i,j=a[0],b[0];flags={k:keys[i][k]==keys[j][k] for k in keys[i]}
            for k,v in flags.items():equal[k]+=int(v)
            difference=dist(a[2],b[2])
            if difference<=2:continue
            for k,v in flags.items():bad[k]+=int(v)
            ham=int(np.count_nonzero(arrays['codes'][i]!=arrays['codes'][j]))
            if any(flags.values()) or 0<ham<=4:witness[(i,j,a[1],b[1],h)]=difference
    return measured,dict(equal),dict(bad),witness


def verify_context_outputs(protocol,started):
    import numpy as np
    from .conditional_data_codec import STUDY,read,output,Meter
    meter=Meter(protocol,started)
    value=read(STUDY/'PAST_CONTEXT_CONDITIONAL_DIAGNOSTIC.json');records=value['contexts']
    with np.load(STUDY/'PAST_CONTEXT_ARRAYS.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in ('native','real','decoded','codes')}
    assert len(records)==len(arrays['native'])==protocol['context_clarification']['past_contexts']
    measured,equal,bad,witness=recompute(records,arrays,meter.check)
    got={(r['i'],r['j'],r['arm_i'],r['arm_j'],r['h']):r['distance'] for r in value['state_aliases']}
    if set(got)!=set(witness) or any(abs(got[k]-witness[k])>2e-6 for k in witness):raise ValueError('Independent conditional alias completeness')
    if equal!=value['alias_summary']['matched_future_comparisons'] or bad!=value['alias_summary']['contradictory_future_comparisons']:raise ValueError('Independent alias denominators/counts')
    future_checked=0
    for r in records:
        meter.check()
        for arm,future in r['future_reference'].items():
            with np.load(STUDY/f'paired_{r["root_id"]}_{r["parent"]}_{arm}.npz',allow_pickle=False) as z:
                native=z['native_reference'];actions=z['actions'][:16].tolist()
                gt=[independent_native_center(image) for image in native]
            if actions!=future['actions']:raise ValueError('Future action-prefix identity')
            for a,b in zip(gt,future['centers']):
                if (a is None)!=(b is None) or (a is not None and dist(a,b)>2e-6):raise ValueError('Future native-label discrepancy')
            future_checked+=len(gt)
    prediction_checks=0
    for p in value['constant_velocity_and_copy_predictions']:
        row=measured[p['context']];name=p['method'].split('_')[0];f=row['motion'][name]
        if f['position'] is None:prediction=None
        elif p['method'].endswith('position_copy'):prediction=list(f['position'])
        elif f['velocity'] is None:prediction=None
        else:prediction=[f['position'][k]+p['h']*f['velocity'][k] for k in (0,1)]
        if (prediction is None)!=(p['prediction'] is None) or (prediction is not None and dist(prediction,p['prediction'])>2e-6):raise ValueError('Past-only predictive-control discrepancy')
        target=records[p['context']]['future_reference'][p['arm']]['centers'][p['h']-1]
        if p['status']=='EVALUABLE':
            expected=dist(prediction,target)
            if (expected is None)!=(p['error'] is None) or (expected is not None and abs(expected-p['error'])>2e-6):raise ValueError('Predictive-control error')
        if p['future_used_in_prediction'] is not False:raise ValueError('Prediction used future')
        prediction_checks+=1
    # Recompute the family macro decision from independently localized tracks.
    fam=defaultdict(list);cal=protocol['calibration_families'];tp=fp=fn=visible=0;ce=[]
    for r,q in zip(records,measured):
        if r['family_id'] in cal:
            for ref,candidates in zip(q['tracks']['native'],q['candidates']['rgb64']):
                if ref is None:fp+=len(candidates);continue
                visible+=1;ds=[dist(ref,c) for c in candidates]
                if ds and min(ds)<=2:tp+=1;fp+=len(ds)-1;ce.append(min(ds))
                else:fn+=1;fp+=len(ds)
            continue
        n,rgb,decoded=q['motion']['native'],q['motion']['rgb64'],q['motion']['decoded']
        eligible=n['complete_five'] and rgb['complete_five'] and all(dist(a,b)<=2 for a,b in zip(q['tracks']['native'],q['tracks']['rgb64']))
        if eligible:fam[r['family_id']].append(dict(complete=decoded['complete_five'],position=dist(n['position'],decoded['position']),velocity=dist(n['velocity'],decoded['velocity']),direction=None if n['direction'] is None or decoded['direction'] is None else n['direction']==decoded['direction']))
    source_ok=visible>=20 and tp/(tp+fp if tp+fp else 1)>=.95 and tp/(tp+fn if tp+fn else 1)>=.95 and bool(ce) and sum(ce)/len(ce)<=1
    def macro(k):
        values=[]
        for rs in fam.values():
            v=[r[k] for r in rs if r[k] is not None]
            if v:values.append(sum(v)/len(v))
        return sum(values)/len(values) if values else None
    ms={k:macro(k) for k in ('complete','position','velocity','direction')}
    supported=source_ok and len(fam)>=4 and all(v is not None for v in ms.values()) and ms['complete']>=.75 and ms['position']<=2 and ms['velocity']<=1 and ms['direction']>=.75 and bad['D1_80']==0
    if bool(supported)!=value['decision']['past_context_supported']:raise ValueError('Independent context qualification decision')
    result=read(STUDY/'WORKER_RESULT.json');target=read(STUDY/'PAIRED_D1_TRAIN_DIAGNOSTIC.json')['decision']
    if result['outcome']['both_information_conditions_supported']!=(bool(supported) and target.get('paired_TRAIN_retention_pass',False)):raise ValueError('Independent two-condition entry gate')
    if result['outcome']['C0_allowed'] is not False:raise ValueError('No automatic C0 grant')
    output(STUDY/'INDEPENDENT_CONTEXT_VERIFICATION.json',dict(status='PASS_INDEPENDENT_PAST_FEATURE_CONDITIONAL_ALIAS_AND_GATE_CHECK',
        contexts=len(records),past_frames=len(records)*5,reference_future_frames_checked=future_checked,
        predictive_control_rows_checked=prediction_checks,alias_rows_checked=len(witness),
        original_source_reopens=0,neural_calls=0,method='Independent native bounding box, flood fill, conditioning-group index, kinematic and macro recomputation',
        limitation='Saved exports trace to the one bounded original read; this is not a second original archive replay.'))

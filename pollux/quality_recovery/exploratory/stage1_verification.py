"""Independent saved-output geometry/ownership verification; no raw replay."""
from collections import defaultdict,Counter
from fractions import Fraction
from types import FunctionType
import hashlib
import math

from .stage1_preflight_common import ROOT,SOURCE,STUDY,read,fp,output,load_derived,frame_sha,token_sha,Meter
from .contracts import require


def components(mask):
    import numpy as np
    points=set(zip(*np.nonzero(mask)));result=[]
    while points:
        point=min(points);points.remove(point);todo=[point];group=[]
        while todo:
            y,x=todo.pop();group.append((y,x))
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    q=y+dy,x+dx
                    if q in points:points.remove(q);todo.append(q)
        result.append(group)
    return result


def independent_native_reference(image):
    import numpy as np
    mask=np.logical_and.reduce(image[34:194]==236,axis=2);groups=components(mask)
    if len(groups)!=1:return ('NO_VISIBLE_NATIVE_BALL' if not groups else 'AMBIGUOUS_NATIVE_COMPONENTS'),None
    g=groups[0];ys=[q[0]+34 for q in g];xs=[q[1] for q in g]
    return 'VISIBLE',[(min(xs)+max(xs)+1)/5,(min(ys)+max(ys)+1)*16/105]


def independent_native_center(image):return independent_native_reference(image)[1]


def independent_image_readout(image):
    """Normal-equation palette fits, analytic projection and flood fill."""
    import numpy as np
    rgb=image.transpose(1,2,0).astype(np.float64)/(255 if image.dtype==np.uint8 else 1)
    flat=rgb.reshape(-1,3).T
    def fit(color):
        a=np.array([color,(144,72,17)],np.float64).T/255
        c=np.linalg.solve(a.T@a,a.T@flat).T.reshape(64,64,2)
        error=np.max(np.abs(rgb-c@a.T),axis=2)
        return c,error
    white,error=fit((236,236,236));best=np.full((64,64),np.inf)
    for color in ((92,186,92),(213,130,74)):
        c,e=fit(color);valid=(c.min(2)>=-.02)&(c.sum(2)<=1.02)
        best=np.minimum(best,np.where(valid,e,np.inf))
    mask=(white[:,:,0]>=.025)&(white[:,:,1]>=-.02)&(white.sum(2)<=1.02)&(error<=.06)&(error+1/255<best)
    visible_rows=np.array([max(0.,min((y+1)*210/64,194)-max(y*210/64,34)) for y in range(64)])
    mask&=visible_rows[:,None]>0;result=[];boundary=False;oversized=0
    for g in components(mask):
        if not 1<=len(g)<=12:oversized+=len(g);continue
        if not any(visible_rows[y]>=210/64-1e-6 for y,x in g):boundary=True;continue
        w=sum(max(float(white[y,x,0]),0) for y,x in g)
        result.append([sum((x+.5)*max(float(white[y,x,0]),0) for y,x in g)/w,
                       sum((y+.5)*max(float(white[y,x,0]),0) for y,x in g)/w])
    return dict(centers=result,boundary=boundary,oversized_pixels=oversized)


def independent_candidates(image):
    result=independent_image_readout(image)
    return [] if result['boundary'] else result['centers']


def verify(p,started):
    import numpy as np
    from . import context_verification as previous
    meter=Meter(p,'verify',started);value=read(STUDY/'FULLCOURT_BASELINE_CONTEXT.json');records=value['contexts']
    require(len(records)==62 and len(value['constant_velocity_and_copy_predictions'])==4464,'Complete unchanged context/control registry')
    arrays=load_derived('PAST_CONTEXT_ARRAYS.npz',('native','real','codes','decoded'),p,meter)
    source_fit={}
    def remember(owner,native,real,codes,decoded):
        source_fit[owner]=dict(frame_sha256=frame_sha(real),token_sha256=token_sha(codes),
            native_sha=hashlib.sha256(native.tobytes()).hexdigest(),decoded_sha=hashlib.sha256(decoded.tobytes()).hexdigest(),
            native_reference=independent_native_reference(native),masks=independent_object_masks(native))
    for i,r in enumerate(records):
        if r['family_id'] in p['calibration_families']:
            for k in range(5):remember(f'{r["root_id"]}:p{r["parent"]}:PAST_NATURAL:HISTORY:{k-4}',arrays['native'][i,k],arrays['real'][i,k],arrays['codes'][i,k],arrays['decoded'][i,k])
    bound={**previous.recompute.__globals__,'independent_native_center':independent_native_center,'independent_candidates':independent_candidates}
    recompute=FunctionType(previous.recompute.__code__,bound,previous.recompute.__name__,previous.recompute.__defaults__,previous.recompute.__closure__)
    measured,equal,bad,witness=recompute(records,arrays,meter.check)
    require(equal==value['alias_summary']['matched_future_comparisons'] and bad==value['alias_summary']['contradictory_future_comparisons'],'Independent fullcourt alias denominators')
    want={(r['i'],r['j'],r['arm_i'],r['arm_j'],r['h']):r['distance'] for r in value['state_aliases']}
    require(set(want)==set(witness) and all(abs(want[k]-witness[k])<=2e-6 for k in want),'Independent alias witness completeness')
    # The original independent recompute already checks past positions/direction,
    # complete keys and every matching input group with a different algorithm.
    source_counts=Counter();source_errors=[];per=defaultdict(list)
    for i,(r,q) in enumerate(zip(records,measured)):
        if r['family_id'] in p['calibration_families']:
            for native,candidates in zip(arrays['native'][i],q['candidates']['rgb64']):
                state,center=independent_native_reference(native)
                if state=='AMBIGUOUS_NATIVE_COMPONENTS':source_counts['ambiguous']+=1;continue
                if center is None:source_counts['absent']+=1;source_counts['fp']+=len(candidates);continue
                source_counts['visible']+=1;ds=[math.dist(center,c) for c in candidates]
                if ds and min(ds)<=2:source_counts['tp']+=1;source_counts['fp']+=len(ds)-1;source_errors.append(min(ds))
                else:source_counts['fn']+=1;source_counts['fp']+=len(ds)
        else:
            n,rgb,d=q['motion']['native'],q['motion']['rgb64'],q['motion']['decoded']
            eligible=n['complete_five'] and rgb['complete_five'] and all(previous.dist(a,b)<=2 for a,b in zip(q['tracks']['native'],q['tracks']['rgb64']))
            if eligible:per[r['family_id']].append(dict(complete=d['complete_five'],position=previous.dist(n['position'],d['position']),velocity=previous.dist(n['velocity'],d['velocity']),
                direction=None if n['direction'] is None or d['direction'] is None else n['direction']==d['direction']))
    tp,fpn,fn=source_counts['tp'],source_counts['fp'],source_counts['fn'];precision=tp/(tp+fpn) if tp+fpn else None;recall=tp/(tp+fn) if tp+fn else None
    ce=sum(source_errors)/len(source_errors) if source_errors else None
    source_ok=bool(source_counts['visible']>=20 and precision is not None and precision>=.95 and recall is not None and recall>=.95 and ce is not None and ce<=1)
    cal=value['source64_detector_calibration']
    require((tp,fpn,fn,source_counts['visible'],source_counts['absent'],source_counts['ambiguous'])==(cal['true_positive'],cal['false_positive_components'],cal['false_negative'],cal['visible'],cal['no_visible_native_ball'],cal['native_ambiguous_excluded']),'Independent source calibration denominators')
    for calculated,k in ((precision,'precision'),(recall,'recall'),(ce,'mean_center_error')):
        expected=cal[k];require((calculated is None)==(expected is None) and (calculated is None or abs(calculated-expected)<=2e-6),'Independent calibration '+k)
    def macro(k):
        means=[]
        for rs in per.values():
            values=[x[k] for x in rs if x[k] is not None]
            if values:means.append(sum(values)/len(values))
        return sum(means)/len(means) if means else None
    m={k:macro(k) for k in ('complete','position','velocity','direction')}
    for local,name in (('complete','complete_decoded_track_fraction'),('position','mean_position_error'),('velocity','mean_velocity_error'),('direction','direction_agreement')):
        expected=value['decision']['macro'][name];calculated=m[local]
        require((expected is None)==(calculated is None) and (expected is None or abs(expected-calculated)<=2e-6),'Independent fullcourt family macro '+name)
    supported=bool(source_ok and len(per)>=4 and all(x is not None for x in m.values()) and m['complete']>=.75 and m['position']<=2 and m['velocity']<=1 and m['direction']>=.75 and bad['D1_80']==0)
    require(supported==value['decision']['past_context_supported'],'Independent corrected past gate')
    future_count=0
    for r in records:
        for arm,reference in r['future_reference'].items():
            name=f'paired_{r["root_id"]}_{r["parent"]}_{arm}.npz'
            members=('native_reference','real','codes','decoded') if r['family_id'] in p['calibration_families'] else ('native_reference',)
            a=load_derived(name,members,p,meter)
            if r['family_id'] in p['calibration_families']:
                for k in range(16):remember(f'{r["root_id"]}:p{r["parent"]}:BRANCH:{arm}:{k+1}',a['native_reference'][k],a['real'][k],a['codes'][k],a['decoded'][k])
            for native,want_center in zip(a['native_reference'],reference['centers']):
                calculated=independent_native_center(native)
                require((calculated is None)==(want_center is None) and (calculated is None or math.dist(calculated,want_center)<=2e-6),'Independent future native reference')
                future_count+=1
    for row in value['constant_velocity_and_copy_predictions']:
        ref=records[row['context']]['future_reference'][row['arm']]
        expected_status='SCORING_CENSORED' if ref['score_boundary'] is not None and row['h']>=ref['score_boundary'] else 'TARGET_NOT_VISIBLE' if ref['centers'][row['h']-1] is None else 'EVALUABLE'
        require(row['status']==expected_status,'Independent conditional control eligibility/censoring')
        f=measured[row['context']]['motion'][row['method'].split('_')[0]]
        prediction=None if f['position'] is None or (not row['method'].endswith('position_copy') and f['velocity'] is None) else list(f['position']) if row['method'].endswith('position_copy') else [f['position'][k]+row['h']*f['velocity'][k] for k in (0,1)]
        require((prediction is None)==(row['prediction'] is None) and (prediction is None or math.dist(prediction,row['prediction'])<=2e-6),'Independent past-only control')
        if row['status']=='EVALUABLE':
            target=records[row['context']]['future_reference'][row['arm']]['centers'][row['h']-1]
            error=None if prediction is None or target is None else math.dist(prediction,target)
            require((error is None)==(row['error'] is None) and (error is None or abs(error-row['error'])<=2e-6),'Independent prediction error')
        require(row['future_used_in_prediction'] is False,'No future in predictor')
    support=read(STUDY/'FIT_SUPPORT.json');ownership=read(STUDY/'FIT_OWNERS.json');hashes=read(STUDY/'DIAG_TARGET_HASH_CERTIFICATE.json')
    cal_certificate=read(STUDY/'CAL_NATURAL_HASH_CERTIFICATE.json')
    require(len(cal_certificate['rows'])==2813 and len(cal_certificate['source_receipts'])==2,'Two exact CAL natural streams')
    for r in cal_certificate['rows']:
        source_fit[r['owner_id']]=dict(frame_sha256=r['frame_sha256'],token_sha256=r['token_sha256'],native_sha=r['native_sha'],
            native_reference=(r['native_ref']['status'],r['native_ref']['center']))
    require(len(source_fit)==3396,'All original CAL ownership occurrences,including natural frames')
    require(len(hashes['rows'])==18474 and hashes['original_source_opens']==11,'Complete one-read target certificate')
    diagnostic_hashes={r['frame_sha256'] for r in hashes['rows']}
    meter.reserve('fit_cache_opens');meter.reserve('fit_cache_hash_passes');require(fp(STUDY/'FIT_DATA.npz')==support['fit_cache'],'Clean FIT cache identity')
    with np.load(STUDY/'FIT_DATA.npz',allow_pickle=False) as z:
        cache={}
        for k in z.files:meter.reserve('fit_cache_members');cache[k]=z[k].copy();meter.reserve('fit_cache_bytes',cache[k].nbytes)
    meter.reserve('fit_cache_hash_passes');require(fp(STUDY/'FIT_DATA.npz')==support['fit_cache'],'FIT cache unmodified by pilot')
    for r in ownership['frames']:
        i=r['index'];require(frame_sha(cache['real'][i])==r['frame_sha256'] and token_sha(cache['codes'][i])==r['token_sha256'],'Independent FIT frame/code identity')
        require(r['frame_sha256'] not in diagnostic_hashes,'No exact cross-role target leaked into FIT')
        require(all(o['family_id'] in p['calibration_families'] for o in r['owners']),'No DIAG in FIT')
        native_hash=hashlib.sha256(cache['native'][i].tobytes()).hexdigest();native_ref=independent_native_reference(cache['native'][i])
        masks=independent_object_masks(cache['native'][i])
        require(native_hash==r['native_sha'],'Canonical native variant is explicit')
        for o in r['owners']:
            source=source_fit[o['owner_id']]
            require((source['frame_sha256'],source['token_sha256'],source['native_sha'])==(r['frame_sha256'],r['token_sha256'],native_hash),'Every shared FIT owner has exact RGB/code/native identity')
            state,center=source['native_reference']
            require(state==native_ref[0] and ((center is None and native_ref[1] is None) or (center is not None and native_ref[1] is not None and math.dist(center,native_ref[1])<=2e-6)),'Independent kept natural/cached native reference')
            if 'masks' in source:require(np.array_equal(masks,source['masks']),'Immutable cached owner mask agreement')
        old_index=int(cache['old_decoded_index'][i]);require(old_index==r['old_decoded_index'],'Explicit sparse old-decode index')
        if old_index>=0:
            old_owner=source_fit[r['old_decoded_owner']]
            require(hashlib.sha256(cache['old_decoded'][old_index].tobytes()).hexdigest()==old_owner['decoded_sha'],'Sparse old decode traces to actual immutable CAL output')
        else:require(r['old_decoded_owner'] is None,'Missing old decode remains missing')
        require(np.array_equal(cache['masks'][i],masks),'Independent projected FIT mask ownership')
    for r in ownership['source_fit_occurrences']:
        source=source_fit[r['owner_id']]
        require(source['frame_sha256']==r['frame_sha256'] and source['token_sha256']==r['token_sha256'] and source['native_sha']==r['native_sha'],'Every original CAL occurrence traces to saved arrays or exact original-source certificate')
        state,center=source['native_reference'];require(state==r['native_ref']['status'] and ((center is None and r['native_ref']['center'] is None) or (center is not None and r['native_ref']['center'] is not None and math.dist(center,r['native_ref']['center'])<=2e-6)),'Independent CAL source coordinates')
        kept=r['owner_id'] in set(ownership['kept_owner_ids']);require(kept==(r['frame_sha256'] not in diagnostic_hashes),'FIT exclusion has exact target,not token equality reason')
    pilot=read(STUDY/'PILOT_RESULT.json');probe=read(STUDY/'READOUT_RESULT.json')
    if pilot['status']=='GENUINE_DISPOSABLE_PILOT_AND_EXACT_RESET_COMPLETE':
        require(pilot['actual_optimizer_calls']==8 and pilot['retained_codec_updates']==0,'Independent pilot count/reset receipt')
        require(pilot['full_model_reset'] and pilot['optimizer_empty'] and pilot['RNG_and_sampler_reset'] and not pilot['temporary_pilot_checkpoint_retained'],'Complete pilot rollback evidence')
        require(len(pilot['exposures'])==8 and [r['logical_step'] for r in pilot['exposures']]==[1,2,3,4,5,6,7,7],'Actual replay work counted')
        require(pilot['exposures'][-1]['batch_identity']==pilot['exposures'][-2]['batch_identity'],'Resume same batch')
        require(pilot['evaluation_weights']=='ORIGINAL_D1_AFTER_FULL_RESET','No disposable candidate baseline selection')
        guards=read(STUDY/'CAL_NATURAL_GUARDS.json');baseline_path=STUDY/'CAL_NATURAL_BASELINE32.npz'
        meter.reserve('baseline_archive_opens');meter.reserve('baseline_hash_passes');require(fp(baseline_path)==guards['baseline'],'Natural baseline identity before')
        with np.load(baseline_path,allow_pickle=False) as z:
            require(set(z.files)=={'indices','decoded'},'Only natural baseline indices and decoded images')
            saved={}
            for k in ('indices','decoded'):
                meter.reserve('baseline_members');saved[k]=z[k].copy();meter.reserve('baseline_bytes',saved[k].nbytes)
        meter.reserve('baseline_hash_passes');require(fp(baseline_path)==guards['baseline'],'Natural baseline identity after')
        ids=saved['indices'].tolist();require(ids==guards['frame_indices'] and 0<len(ids)<=32 and not guards['candidate_used'],'Bounded source-only natural CAL baseline')
        independently_selected=[]
        for family in p['calibration_families']:
            eligible_rows=[row for row in ownership['frames'] if any(o['family_id']==family and o['stream']=='NATURAL_EPISODE' for o in row['owners'])]
            ordered=sorted(eligible_rows,key=lambda x:min((str(o['root_id']),o['step'],x['index']) for o in x['owners'] if o['family_id']==family and o['stream']=='NATURAL_EPISODE'))
            seen=set();choices=[]
            for row in ordered:
                if row['frame_sha256'] in seen or not any(o['family_id']==family and o['stream']=='NATURAL_EPISODE' for o in row['owners']):continue
                choices.append(row['index']);seen.add(row['frame_sha256'])
            require(choices,'Natural source selection has both families')
            independently_selected.extend(choices[int(k)] for k in np.linspace(0,len(choices)-1,min(16,len(choices)),dtype=int))
        require(ids==independently_selected,'Independently reproduced chronological natural selection')
        verify_natural_guards(cache,ownership,saved,guards)
    else:require(pilot['actual_optimizer_calls']==0,'No unreported pilot')
    for r in probe.get('rows',[]):
        i=r['index'];require(np.array_equal(cache['centers'][i],np.array(r['target'])),'Readout held target source')
        for field,key in (('prediction','error'),('permuted_prediction','permuted_error'),('prior_prediction','prior_error')):
            require(abs(math.dist(r[field],r['target'])-r[key])<=2e-6,'Readout control error recomputation')
    if probe.get('rows'):
        require(abs(sum(r['summary_weight'] for r in probe['rows'])-1)<=1e-12,'Readout target weights sum to one')
        for name,key in (('mean_error','error'),('permuted_mean_error','permuted_error'),('prior_mean_error','prior_error')):
            require(abs(sum(r['summary_weight']*r[key] for r in probe['rows'])-probe[name])<=2e-6,'Independent readout summary '+name)
    output(STUDY/'INDEPENDENT_PREFLIGHT_VERIFICATION.json',dict(status='PASS_SAVED_PREFLIGHT_GEOMETRY_OWNERSHIP_CONTROL_AND_RESET_RECEIPTS',counts=dict(meter.counts),
        past_contexts=62,past_frames=310,future_native_references=future_count,predictive_controls=4464,fit_targets=len(ownership['frames']),
        original_source_reopens=0,neural_forwards=0,optimizer_updates=0,
        limitations='Independent geometry/reductions and hash-certificate ownership;no second raw-source replay or optimizer-trajectory rerun'))
    output(STUDY/'PREFLIGHT_DECISION.json',dict(status='EX_B1_P_COMPLETE_RETAINED_DECISION_READY' if pilot['status']=='GENUINE_DISPOSABLE_PILOT_AND_EXACT_RESET_COMPLETE' else 'EX_B1_P_STOP_SOURCE_OR_FIT_INSUFFICIENT',
        route='ACTUAL_COST_AND_CAL_EVIDENCE_READY_FOR_ONE_RETAINED_REPAIR_OWNER_DECISION' if pilot['actual_optimizer_calls'] else 'NO_RETAINED_REPAIR_STARTED',
        retained_repair_authorized=False,C0_authorized=False,original_results_preserved=True,
        fit_support=support,probe_status=probe['status'],pilot_status=pilot['status'],corrected_past_status=value['decision']['status']))


def verify_natural_guards(cache,ownership,saved,guards):
    """Independent image residuals, palette geometry and hierarchical means."""
    import numpy as np
    groups=defaultdict(list)
    for index,image in zip(saved['indices'],saved['decoded']):
        i=int(index);frame=ownership['frames'][i];masks=independent_object_masks(cache['native'][i])
        error=np.abs(image.astype(np.float64)-cache['real'][i].astype(np.float64)/255).mean(0)
        readout=independent_image_readout(image);state,center=independent_native_reference(cache['native'][i])
        distances=[] if center is None else [math.dist(center,c) for c in readout['centers']]
        values=dict(whole_image=float(error.mean()),oversized_pixels=float(readout['oversized_pixels']))
        for k,name in enumerate(('ball','player','opponent','background')):
            if masks[k].any():values[name]=float(error[masks[k]].mean())
        if state=='NO_VISIBLE_NATIVE_BALL':values['ghost_components']=float(len(readout['centers']))
        elif state=='VISIBLE':values['ghost_components']=float(len(distances)-int(bool(distances) and min(distances)<=2))
        for name,value in values.items():
            for owner in frame['owners']:groups[name].append((owner['family_id'],owner['parent_id'],frame['frame_sha256'],str(i),value))
    for name,want in guards['margins'].items():
        families=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
        for f,parent,target,unit,value in groups[name]:families[f][parent][target][unit]=value
        if set(families)!=set(ownership_family for ownership_family in ('PROSPECTIVE_FINITE_649b0f4491b34df1c719','PROSPECTIVE_FINITE_93e6ca077072fb345e71')):
            require(want['status']=='EMPTY_REQUIRED_CAL_STRATUM' and want['baseline'] is None,'Natural missing guard is not silently normalized');continue
        total=0.
        for parents in families.values():
            for targets in parents.values():
                for units in targets.values():
                    weight=Fraction(1,len(families)*len(parents)*len(targets)*len(units))
                    total+=sum(float(weight)*v for v in units.values())
        margin=0. if name in ('ghost_components','oversized_pixels') else max(1/255,.05*total)
        require(want['status']=='CAL_BASELINE_MEASURED' and abs(total-want['baseline'])<=2e-6 and abs(margin-want['margin'])<=2e-6,'Independent original-D1 natural guard '+name)


def independent_object_masks(native):
    """Exact source-pixel overlap projection without cv2.resize."""
    import numpy as np
    masks=[]
    for color in ((236,236,236),(92,186,92),(213,130,74)):
        region=np.logical_and.reduce(native[34:194]==np.asarray(color,np.uint8),axis=2)
        ys,xs=np.nonzero(region);mask=np.zeros((64,64),bool)
        for y,x in zip(ys+34,xs):
            top=int(y*64//210);bottom=int(math.ceil((int(y)+1)*64/210))
            left=int(x*64//160);right=int(math.ceil((int(x)+1)*64/160))
            mask[top:bottom,left:right]=True
        masks.append(mask)
    masks.append(~np.logical_or.reduce(masks))
    return np.stack(masks)

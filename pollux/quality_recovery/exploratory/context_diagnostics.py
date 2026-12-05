"""Past-only physical observability and matched-input alias diagnostics.

No fitting, optimizer, Transformer, emulator or IO. Native future references
enter scoring/alias inspection only, never the past feature extraction.
"""
from __future__ import annotations
from collections import defaultdict, Counter
import hashlib
import json
import math

SETTINGS = dict(direction_epsilon=0.125, position_tolerance=2.0,
    velocity_tolerance=1.0, source_calibration_min_visible=20,
    source_calibration_precision_min=.95, source_calibration_recall_min=.95,
    source_calibration_center_error_max=1.0, diagnostic_families_min=4,
    complete_track_fraction_min=.75, direction_agreement_min=.75,
    future_difference_pixels=2.0, near_context_hamming_max=4,
    horizons=[1,4,8,16], units='64px image-edge coordinates per frameskip4 env.step')


def native_center(image):
    import numpy as np
    m=np.all(image==np.array([236,236,236],np.uint8),axis=-1)
    m[:34]=False;m[194:]=False;m[:,:20]=False;m[:,140:]=False
    yy,xx=np.nonzero(m)
    if not len(xx):return None
    return [float((xx.min()+xx.max()+1)*.5*64/160),float((yy.min()+yy.max()+1)*.5*64/210)]


def image_candidates(image):
    """Existing full-court detector takes NO reference ROI or future input."""
    import numpy as np
    from pollux.phase4.metrics import detect_ball
    value=image.astype(np.float64)/(255 if image.dtype==np.uint8 else 1)
    return detect_ball(value)


def motion(centers):
    """Instantaneous velocity uses the final consecutive observed pair only."""
    if len(centers)!=5:raise ValueError('Exactly five genuine past observations')
    deltas=[None if a is None or b is None else [b[k]-a[k] for k in (0,1)] for a,b in zip(centers,centers[1:])]
    v=deltas[-1]
    sign=lambda x:1 if x>SETTINGS['direction_epsilon'] else -1 if x < -SETTINGS['direction_epsilon'] else 0
    return {'position':centers[-1], 'velocity':v,
        'direction':None if v is None else [sign(v[0]),sign(v[1])],
        'observed_step_velocities':deltas, 'complete_five':all(x is not None for x in centers),
        'past_turn':any(a is not None and b is not None and any(sign(a[k])*sign(b[k])==-1 for k in (0,1)) for a,b in zip(deltas,deltas[1:]))}


def past_features(native, rgb64, decoded):
    """Function signature deliberately cannot accept future labels/actions."""
    tracks={'native': [native_center(x) for x in native]}
    candidates={}
    for name,images in [('rgb64',rgb64),('decoded',decoded)]:
        candidates[name]=[image_candidates(x) for x in images]
        tracks[name]=[c[0] if len(c)==1 else None for c in candidates[name]]
    return {'tracks':tracks,'candidates':candidates,'motion':{k:motion(v) for k,v in tracks.items()},
        'selection':'exactly one image-only candidate, never closest to reference'}


def sha(value):return hashlib.sha256(value.tobytes()).hexdigest()


def vector_distance(a,b):
    return None if a is None or b is None else math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def calibration_quality(records, calibration):
    tp=fp=fn=visible=absent=0;errors=[]
    for r in records:
        if r['family_id'] not in calibration:continue
        for truth,centers in zip(r['features']['tracks']['native'],r['features']['candidates']['rgb64']):
            if truth is None:
                absent+=1;fp+=len(centers);continue
            visible+=1;ds=[vector_distance(truth,c) for c in centers]
            if ds and min(ds)<=2:
                tp+=1;fp+=len(ds)-1;errors.append(min(ds))
            else:fn+=1;fp+=len(ds)
    p=tp/(tp+fp) if tp+fp else None;q=tp/(tp+fn) if tp+fn else None
    err=sum(errors)/len(errors) if errors else None
    reliable=(visible>=20 and p is not None and p>=.95 and q>=.95 and err is not None and err<=1)
    return dict(true_positive=tp,false_positive_components=fp,false_negative=fn,visible=visible,
        no_visible_native_ball=absent,precision=p,recall=q,mean_center_error=err,
        reliable=bool(reliable),absence_specificity='NOT_MEASURED' if not absent else 'OBSERVABLE_RGB_ONLY')


def predict_from_past(features,h,copy=False):
    position=features['position'];velocity=features['velocity']
    if position is None or (not copy and velocity is None):return None
    return list(position) if copy else [position[k]+h*velocity[k] for k in (0,1)]


def analyze_contexts(records, arrays, calibration, check=lambda:None, reserve=lambda *a:None):
    """62 contexts maximum; no new neural calls. Reference futures are scores."""
    import numpy as np
    measurements=[];predictions=[]
    for i,r in enumerate(records):
        check()
        f=past_features(arrays['native'][i],arrays['real'][i],arrays['decoded'][i])
        row={**r,'features':f,'keys':{
            'native5':sha(arrays['native'][i]),'rgb64_5':sha(arrays['real'][i]),
            'D1_80':sha(arrays['codes'][i]),'D1_last16':sha(arrays['codes'][i,-1])}}
        measurements.append(row)
        for arm,reference in r['future_reference'].items():
            for h in SETTINGS['horizons']:
                target=reference['centers'][h-1] if h<=len(reference['centers']) else None
                pre_score=reference['score_boundary'] is None or h<reference['score_boundary']
                status='SCORING_CENSORED' if not pre_score else 'TARGET_NOT_VISIBLE' if target is None else 'EVALUABLE'
                for name,feat in f['motion'].items():
                    for copy in (False,True):
                        p=predict_from_past(feat,h,copy)
                        predictions.append(dict(context=i,root_id=r['root_id'],family_id=r['family_id'],arm=arm,h=h,
                            method=name+('_position_copy' if copy else '_constant_velocity'),prediction=p,
                            target=target,status=status,error=None if status!='EVALUABLE' else vector_distance(p,target),
                            future_used_in_prediction=False))
    # Pairs compare identical prior actions and identical future action prefixes.
    # Different intervention arms are NEVER called alias contradictions merely
    # because their true outcomes differ under different commands.
    names=('native5','rgb64_5','D1_80','D1_last16')
    aliases=[];motion_aliases=[];counts=Counter({k:0 for k in names});compatible=Counter({k:0 for k in names});exact_context_pairs=Counter({k:0 for k in names})
    for i in range(len(measurements)):
        a=measurements[i]
        for j in range(i+1,len(measurements)):
            check();reserve('past_context_pair_comparisons')
            b=measurements[j]
            if a['past4_actions']!=b['past4_actions']:continue
            flags={k:a['keys'][k]==b['keys'][k] for k in a['keys']}
            hamming=int(np.count_nonzero(arrays['codes'][i]!=arrays['codes'][j]))
            for k,v in flags.items():exact_context_pairs[k]+=int(v)
            da=a['features']['motion']['native'];db=b['features']['motion']['native']
            pos=vector_distance(da['position'],db['position']);vel=vector_distance(da['velocity'],db['velocity'])
            for key,same in flags.items():
                if same and ((pos is not None and pos>2) or (vel is not None and vel>1)):
                    motion_aliases.append(dict(i=i,j=j,representation=key,position_difference=pos,velocity_difference=vel,
                        same_family=a['family_id']==b['family_id']))
            for arm_a,fa in a['future_reference'].items():
                for arm_b,fb in b['future_reference'].items():
                    for h in SETTINGS['horizons']:
                        reserve('conditional_future_comparisons')
                        if h>len(fa['centers']) or h>len(fb['centers']) or fa['actions'][:h]!=fb['actions'][:h]:continue
                        if (fa['score_boundary'] is not None and h>=fa['score_boundary']) or (fb['score_boundary'] is not None and h>=fb['score_boundary']):continue
                        distance=vector_distance(fa['centers'][h-1],fb['centers'][h-1])
                        if distance is None:continue
                        for key,same in flags.items():compatible[key]+=int(same)
                        if distance<=SETTINGS['future_difference_pixels']:continue
                        for key,same in flags.items():counts[key]+=int(same)
                        near=0<hamming<=SETTINGS['near_context_hamming_max']
                        if any(flags.values()) or near:
                            aliases.append(dict(i=i,j=j,arm_i=arm_a,arm_j=arm_b,h=h,distance=distance,
                                exact_same=flags,near_D1_80=near,hamming=hamming,
                                same_family=a['family_id']==b['family_id'],past_actions_equal=True,future_prefix_equal=True))
    cal=calibration_quality(measurements,calibration);per=defaultdict(list)
    for r in measurements:
        if r['family_id'] in calibration:continue
        f=r['features']['motion'];native=f['native'];rgb=f['rgb64'];dec=f['decoded']
        eligible=native['complete_five'] and rgb['complete_five'] and all(vector_distance(a,b)<=2 for a,b in zip(r['features']['tracks']['native'],r['features']['tracks']['rgb64']))
        per[r['family_id']].append(dict(eligible=eligible,decoded_complete=dec['complete_five'],
            position_error=vector_distance(native['position'],dec['position']),
            velocity_error=vector_distance(native['velocity'],dec['velocity']),
            direction_agreement=None if native['direction'] is None or dec['direction'] is None else native['direction']==dec['direction']))
    family_results={}
    for fam,rs in per.items():
        eligible=[x for x in rs if x['eligible']]
        mean=lambda key:sum(x[key] for x in eligible if x[key] is not None)/sum(x[key] is not None for x in eligible) if any(x[key] is not None for x in eligible) else None
        family_results[fam]=dict(contexts=len(rs),source_qualified_contexts=len(eligible),
            complete_decoded_track_fraction=mean('decoded_complete'),mean_position_error=mean('position_error'),
            mean_velocity_error=mean('velocity_error'),direction_agreement=mean('direction_agreement'))
    eligible=[v for v in family_results.values() if v['source_qualified_contexts']]
    def macro(key):
        vals=[x[key] for x in eligible if x[key] is not None]
        return sum(vals)/len(vals) if vals else None
    metrics={k:macro(k) for k in ('complete_decoded_track_fraction','mean_position_error','mean_velocity_error','direction_agreement')}
    enough=len(eligible)>=4
    readout=(enough and all(v is not None for v in metrics.values()) and metrics['complete_decoded_track_fraction']>=.75 and
        metrics['mean_position_error']<=2 and metrics['mean_velocity_error']<=1 and metrics['direction_agreement']>=.75)
    observed_alias=counts['D1_80']>0
    supported=bool(cal['reliable'] and readout and not observed_alias)
    status=('PAST_CONTEXT_SUPPORTED_ON_MEASURED_TRAIN' if supported else
        'PAST_CONTEXT_SOURCE_DETECTOR_UNQUALIFIED' if not cal['reliable'] else
        'PAST_CONTEXT_UNDERPOWERED' if not enough else
        'PAST_CONTEXT_EXACT_CONDITIONAL_ALIAS_OBSERVED' if observed_alias else 'PAST_CONTEXT_READOUT_UNRESOLVED')
    return dict(settings=SETTINGS,contexts=measurements,past_motion_family_results=family_results,
        constant_velocity_and_copy_predictions=predictions,source64_detector_calibration=cal,
        state_aliases=aliases,motion_aliases=motion_aliases,alias_summary=dict(
            exact_past_context_pairs=dict(exact_context_pairs),matched_future_comparisons=dict(compatible),
            contradictory_future_comparisons=dict(counts),
            interpretation='Finite saved-data collision audit only. Zero witnesses never proves global Markov sufficiency; near aliases do not prove information loss.'),
        decision=dict(status=status,past_context_supported=supported,diagnostic_source_qualified_families=len(eligible),macro=metrics,
            no_model_training_or_inference=True,stochastic_learnability_not_determined=True,
            missing_decoded_tracks_are_unknown_not_evidence_of_hidden_state_loss=True))


def combined_decision(target,context):
    good=target.get('paired_TRAIN_retention_pass',False) and context['decision']['past_context_supported']
    return dict(status='EXPLORATORY_E_DATA_E_CODEC_TRAIN_PASS' if good else 'EXPLORATORY_E_DATA_E_CODEC_NOT_QUALIFIED',
        future_target_decision=target,past_context_decision=context['decision'],both_information_conditions_supported=bool(good),
        C0_allowed=False,reason='A diagnostic does not grant hardware profiling, optimizer updates or DEV access.')

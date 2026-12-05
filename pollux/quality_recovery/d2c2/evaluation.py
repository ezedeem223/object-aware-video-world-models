"""Frozen A5/A8 decision adapter over the unchanged RGB metric reductions.

This module never runs a model on import. Missing evidence stays unresolved;
true-code reconstruction is diagnostic, never an autoregressive lower bound.
"""
import math
from ..exploratory.c0_main_metrics import ordinary,paired,hierarchy

MARGIN=1/255
NULL_THRESHOLD=.10008446155115958
TIERS=('BOTH_PASS','PREDICTIVE_ONLY','ACTION_ONLY','PARTIAL_SECONDARY_GAIN','NO_UPGRADE','UNDERPOWERED_UNRESOLVED','TECHNICAL_STOP')


def number(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
def le(a,b):return number(a) and number(b) and a<=b
def ge(a,b):return number(a) and number(b) and a>=b
def plus(a,b):return a+b if number(a) and number(b) else None
def minimum(*xs):return min(xs) if all(number(x) for x in xs) else None


def summarize_rows(ordinary_rows,paired_rows,method):
    video=[r for r in ordinary_rows if r['method']==method and r['h']==8 and r['source_valid'] and r['source_score_regime']=='PRE_SCORE']
    positive=[r for r in paired_rows if r['method']==method and r['source_kind']=='POSITIVE_SOURCE_ANCHOR']
    negative=[r for r in paired_rows if r['method']==method and r['source_kind']=='PURE_NO_BALL_EFFECT']
    values={k:hierarchy(video,k)['value'] for k in ('ball','player','opponent','background','whole_image')}
    values.update({k:hierarchy(positive,k)['value'] for k in ('matched_MAE','assignment_gain','signed_effect_improvement')})
    values['null_false_effect']=hierarchy(negative,'false_effect')['value']
    primary=hierarchy(video,'ball');ps=hierarchy(positive,'matched_MAE');ns=hierarchy(negative,'false_effect')
    values['support']=dict(ordinary_families=primary['families'],ordinary_parents=primary['parents'],positive_families=ps['families'],positive_parents=ps['parents'],null_families=ns['families'])
    values['missing_rows']=dict(ordinary=primary['missing_rows'],positive=ps['missing_rows'],null=ns['missing_rows'])
    return values


def enough(value,membership_verified):
    s=value['support']
    return bool(membership_verified and s['ordinary_families']>=2 and s['ordinary_parents']>=4 and s['positive_families']>=2 and s['positive_parents']>=4 and s['null_families']>=2)


def d2_decision(candidate,raw,same_code,old_d1,*,membership_verified,technical_complete):
    """Exact pre-fit A5 conjunction. Inputs are full-precision sealed scalars."""
    support=enough(candidate,membership_verified)
    bounds=dict(ball=.1618556814,player=plus(old_d1['player'],MARGIN),opponent=plus(old_d1['opponent'],MARGIN),
                background=plus(raw['background'],MARGIN),whole_image=plus(raw['whole_image'],MARGIN),
                matched_MAE=plus(minimum(raw['matched_MAE'],same_code['matched_MAE']),-MARGIN),
                assignment_gain=MARGIN,signed_effect_improvement=MARGIN,null_false_effect=.10)
    checks={k:le(candidate.get(k),bounds[k]) for k in ('ball','player','opponent','background','whole_image','matched_MAE','null_false_effect')}
    checks.update({k:ge(candidate.get(k),bounds[k]) for k in ('assignment_gain','signed_effect_improvement')});checks['fixed_source_support']=support
    unknown=any(not number(candidate.get(k)) or not number(v) for k,v in bounds.items())
    status='TECHNICAL_STOP' if not technical_complete else 'UNRESOLVED' if unknown or not support else 'GO' if all(checks.values()) else 'NO_GO'
    return dict(status=status,checks=checks,bounds=bounds,null_threshold=NULL_THRESHOLD,all_required_conjuncts=True,C2_may_start=status=='GO',scope='TRAIN_FEASIBILITY_ONLY',no_failed_codec_exception=True)


def c2_decision(final,initial,raw,same_code,c0,*,membership_verified,technical_complete):
    support=enough(final,membership_verified)
    ball_refs=[.1706700980259,plus(raw['ball'],-MARGIN),plus(same_code['ball'],-MARGIN),plus(initial['ball'],-MARGIN)]
    prediction=dict(ball=le(final.get('ball'),minimum(*ball_refs)),player=le(final.get('player'),plus(c0['player'],MARGIN)),opponent=le(final.get('opponent'),plus(c0['opponent'],MARGIN)))
    for metric in ('background','whole_image'):prediction[metric]=all(le(final.get(metric),plus(r[metric],MARGIN)) for r in (raw,same_code))
    prediction['fixed_source_support']=support
    action=dict(absolute=le(final.get('matched_MAE'),plus(minimum(c0['matched_MAE'],raw['matched_MAE'],same_code['matched_MAE']),-MARGIN)),
                assignment=ge(final.get('assignment_gain'),MARGIN),assignment_vs_initial=ge(final.get('assignment_gain'),plus(initial['assignment_gain'],MARGIN)),
                signed=ge(final.get('signed_effect_improvement'),MARGIN),null=le(final.get('null_false_effect'),.10),fixed_source_support=support)
    pp=all(prediction.values());ap=all(action.values());unknown=any(not number(final.get(k)) for k in ('ball','player','opponent','background','whole_image','matched_MAE','assignment_gain','signed_effect_improvement','null_false_effect'))
    secondary=any(number(final.get(k)) and number(c0.get(k)) and c0[k]-final[k]>=MARGIN for k in ('player','opponent'))
    tier='TECHNICAL_STOP' if not technical_complete else 'UNDERPOWERED_UNRESOLVED' if unknown or not support else 'BOTH_PASS' if pp and ap else 'PREDICTIVE_ONLY' if pp else 'ACTION_ONLY' if ap else 'PARTIAL_SECONDARY_GAIN' if secondary else 'NO_UPGRADE'
    return dict(tier=tier,prediction_pass=pp,action_pass=ap,prediction_checks=prediction,action_checks=action,ball_bound=minimum(*ball_refs),null_threshold=NULL_THRESHOLD,
                scope='TRAIN_FEASIBILITY_ONLY',independent_generalization='NOT_MEASURED',trajectory_detector='UNQUALIFIED',historical_results_preserved=True)


def paired_case(source_a,source_b,predicted_a,predicted_b,case,mask,source_valid=True):
    """Actual inherited paired adapter; censoring never becomes an easy null."""
    if not source_valid:return dict(**case,status='SOURCE_CENSORED_UNKNOWN',roi_pixels=int(mask.sum()),source_valid=False,false_effect=None,source_kind='POSITIVE_SOURCE_ANCHOR' if case['anchor'] else 'PURE_NO_BALL_EFFECT')
    value=paired(source_a,source_b,predicted_a,predicted_b,mask)
    false=float(value['generated_contrast']>NULL_THRESHOLD) if not case['anchor'] and value.get('matched_MAE') is not None else None
    return dict(**case,**value,source_valid=True,false_effect=false,source_kind='POSITIVE_SOURCE_ANCHOR' if case['anchor'] else 'PURE_NO_BALL_EFFECT')

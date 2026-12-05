"""Prospective fixed RGB reductions and family/parent/contrast estimands.

No IO, model, fitting, detector tuning, result-driven cohort or threshold choice.
"""
from collections import defaultdict
from .c0_contracts import require


def image01(value):
    import numpy as np
    value=np.asarray(value)
    require(value.shape==(3,64,64),'RGB64 CHW image required')
    x=value.astype(np.float64)/(255 if value.dtype==np.uint8 else 1)
    require(np.isfinite(x).all() and x.min()>=0 and x.max()<=1,'Finite RGB01; missing prediction is never excluded')
    return x


def masked_mae(a,b,mask):
    import numpy as np
    require(mask.shape==(64,64) and mask.dtype==np.bool_,'Fixed boolean source ROI')
    if not mask.any():return None
    return float(np.abs(a-b)[:,mask].mean())


def paired(a,b,ga,gb,mask):
    """One common source mask for all four assignments and signed effect."""
    import numpy as np
    x,y,g,h=map(image01,(a,b,ga,gb))
    aa=masked_mae(g,x,mask);bb=masked_mae(h,y,mask)
    if aa is None:return dict(status='SOURCE_ROI_EMPTY_UNKNOWN',roi_pixels=0)
    ab=masked_mae(g,y,mask);ba=masked_mae(h,x,mask)
    contrast=float(np.abs(x-y)[:,mask].mean())
    residual=float(np.abs((g-h)-(x-y))[:,mask].mean())
    return dict(status='SOURCE_ROI_MEASURABLE',roi_pixels=int(mask.sum()),matched_MAE=(aa+bb)/2,swapped_MAE=(ab+ba)/2,
        assignment_gain=(ab+ba-aa-bb)/2,signed_effect_residual=residual,zero_effect_residual=contrast,
        signed_effect_improvement=contrast-residual,generated_contrast=float(np.abs(g-h)[:,mask].mean()),
        true_contrast=contrast,absolute_A=aa,absolute_B=bb)


def ordinary(real,prediction,masks):
    import numpy as np
    x,g=map(image01,(real,prediction))
    return {**{name:masked_mae(g,x,mask) for name,mask in masks.items()},'whole_image':float(np.abs(g-x).mean())}


def hierarchy(rows,field,exclude_family=None):
    """Equal contrast/arm within parent, parents within family, then families."""
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));missing=0;used=0
    for r in rows:
        if r['family_id']==exclude_family:continue
        value=r.get(field)
        if value is None:missing+=1;continue
        unit=r.get('pair',r.get('arm','ONE'))
        grouped[r['family_id']][(r['root_id'],r['parent'])][unit].append(float(value));used+=1
    family_rows=[];parent_rows=[]
    for family,parents in sorted(grouped.items()):
        pp=[]
        for (root,parent),contrasts in sorted(parents.items()):
            values=[sum(xs)/len(xs) for xs in contrasts.values()];value=sum(values)/len(values);pp.append(value)
            parent_rows.append(dict(family_id=family,root_id=root,parent=parent,value=value,contrasts_or_arms=len(values)))
        family_rows.append(dict(family_id=family,value=sum(pp)/len(pp),parents=len(pp)))
    result=dict(value=sum(r['value'] for r in family_rows)/len(family_rows) if family_rows else None,
        families=len(family_rows),parents=len(parent_rows),measurable_rows=used,missing_rows=missing,
        family_rows=family_rows,parent_rows=parent_rows,statistical_power='NOT_ESTABLISHED')
    return result


def contrast_support(rows):
    measurable=[r for r in rows if r.get('matched_MAE') is not None]
    return dict(families=len({r['family_id'] for r in measurable}),parents=len({(r['root_id'],r['parent']) for r in measurable}),contrasts=len(measurable))


def summarize(ordinary_rows,paired_rows,teacher,p):
    """Same fixed cases; no horizon/threshold choice from candidate results."""
    h=p['primary_horizon'];margin=p['margins'];macro={};video=[];primary_regime=p.get('primary_score_regime','PRE_SCORE')
    def regime_ok(r,regime):return regime=='ALL_SOURCE_VALID' or r.get('source_score_regime','PRE_SCORE')==regime
    for method in ('raw_RGB_copy','same_code_copy','true_code_reconstruction_reference','initial','final'):
        for horizon in (4,8,16,32):
            for regime in ('ALL_SOURCE_VALID','PRE_SCORE','AT_OR_AFTER_SCORE'):
                xs=[r for r in ordinary_rows if r['method']==method and r['h']==horizon and r['source_valid'] and regime_ok(r,regime)]
                for metric in ('ball','player','opponent','background','whole_image'):
                    row=dict(method=method,h=horizon,source_score_regime=regime,metric=metric,**hierarchy(xs,metric));video.append(row)
                    if regime==primary_regime:macro[method,horizon,metric]=row['value']
    action=[];paired_macro={};supports={}
    for method in ('raw_RGB_copy','same_code_copy','true_code_reconstruction_reference','initial','final'):
        positive=[r for r in paired_rows if r['method']==method and r['source_kind']=='POSITIVE_SOURCE_ANCHOR']
        negative=[r for r in paired_rows if r['method']==method and r['source_kind']=='PURE_NO_BALL_EFFECT']
        supports[method]=dict(positive=contrast_support(positive),negative=contrast_support(negative))
        for cohort,xs in (('positive',positive),('negative',negative)):
            fields=('matched_MAE','assignment_gain','signed_effect_residual','signed_effect_improvement','generated_contrast','false_effect')
            for metric in fields:
                row=dict(method=method,cohort=cohort,metric=metric,**hierarchy(xs,metric));action.append(row)
                paired_macro[method,cohort,metric]=row['value']
    def number(x):return x is not None
    def improves(value,control,m):return number(value) and number(control) and control-value>=m
    final_ball=macro['final',h,'ball'];ball_gain=all(improves(final_ball,macro[m,h,'ball'],margin['object']) for m in ('raw_RGB_copy','same_code_copy','initial'))
    guard=all(number(macro['final',h,k]) and number(macro[m,h,k]) and macro['final',h,k]<=macro[m,h,k]+margin[k]
              for m in ('raw_RGB_copy','same_code_copy') for k in ('background','whole_image'))
    final_primary=[r for r in ordinary_rows if r['method']=='final' and r['h']==h and r['source_valid'] and regime_ok(r,primary_regime) and r.get('ball') is not None]
    ps=contrast_support([{**r,'matched_MAE':r['ball']} for r in final_primary]);video_support=ps['families']>=2 and ps['parents']>=4
    enough=supports['final']['positive']['families']>=2 and supports['final']['positive']['parents']>=4 and supports['final']['negative']['families']>=2
    g=paired_macro['final','positive','assignment_gain'];initg=paired_macro['initial','positive','assignment_gain']
    fidelity=paired_macro['final','positive','signed_effect_improvement'];null=paired_macro['final','negative','false_effect']
    absolute=all(improves(paired_macro['final','positive','matched_MAE'],paired_macro[m,'positive','matched_MAE'],margin['object']) for m in ('raw_RGB_copy','same_code_copy'))
    action_ok=bool(enough and number(g) and g>=margin['assignment'] and number(fidelity) and fidelity>=margin['signed_effect'] and absolute
                   and number(null) and null<=p['no_effect_family_max'] and number(initg) and g-initg>=margin['assignment'])
    predictive=bool(video_support and ball_gain and guard)
    initial_nll=teacher['initial']['token_NLL'];final_nll=teacher['final']['token_NLL'];nllgain=(initial_nll-final_nll)/initial_nll if initial_nll>0 else None
    token_learning=bool(nllgain is not None and nllgain>=.01)
    if not video_support or not enough:status='UNDERPOWERED_TRAIN_FEASIBILITY'
    elif predictive and action_ok:status='TRAIN_ONLY_SHORT_HORIZON_PREDICTION_AND_CONTROLLED_ROI_ACTION_SUPPORTED'
    elif predictive:status='TRAINED_BUT_ACTION_UNFAITHFUL'
    else:
        paddle=any(all(improves(macro['final',h,k],macro[m,h,k],margin['object']) for m in ('raw_RGB_copy','same_code_copy','initial')) for k in ('player','opponent'))
        status='PARTIAL_PREDICTIVE_OR_PADDLE_GAIN' if paddle else 'NO_MEASURABLE_PREDICTIVE_GAIN'
    candidate=p['C1_scientific_choice']=='RETAIN_CONDITIONAL'
    trigger=bool(candidate and token_learning and video_support and enough and not (predictive and action_ok))
    sensitivity={}
    families=sorted({r['family_id'] for r in paired_rows if r['source_kind']=='POSITIVE_SOURCE_ANCHOR'})
    for family in families:
        xs=[r for r in paired_rows if r['method']=='final' and r['source_kind']=='POSITIVE_SOURCE_ANCHOR']
        sensitivity[family]={k:hierarchy(xs,k,exclude_family=family)['value'] for k in ('matched_MAE','assignment_gain','signed_effect_improvement')}
    return dict(status=status,cohort='TRAIN_FEASIBILITY_ONLY',primary_horizon=h,primary_score_regime=primary_regime,predictive_pass=predictive,controlled_ROI_action_pass=action_ok,
        primary_ball_gain_vs_initial_and_both_copies=ball_gain,background_whole_image_guard=guard,source_support=supports,
        token_NLL_relative_gain=nllgain,token_learning=token_learning,video_tables=video,action_tables=action,
        leave_one_family_out=sensitivity,C1_trigger=trigger,C1_execution_authorized=False,
        calibrated_trajectory_velocity_collision='UNRESOLVED',independent_generalization='NOT_MEASURED',historical_codec_R1_gates_unchanged=True)

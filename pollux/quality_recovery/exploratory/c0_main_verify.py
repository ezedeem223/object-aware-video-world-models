"""Independent saved-tensor, native-logit, exposure and pixel reductions.

No neural inference, decoder, encoder, simulator or optimizer execution.
"""
from collections import Counter,defaultdict
import csv
import json
import math
from fractions import Fraction

from . import c0_main_common as c
from .c0_contracts import require,digest


def reduce_rows(rows,key):
    """Independent nested arithmetic, not the primary hierarchy function."""
    cells={}
    for r in rows:
        value=r.get(key)
        if value is not None:cells.setdefault((r['family_id'],r['root_id'],r['parent'],r.get('pair',r.get('arm','ONE'))),[]).append(value)
    parents={}
    for (f,root,parent,unit),values in cells.items():parents.setdefault((f,root,parent),[]).append(math.fsum(values)/len(values))
    families={}
    for (f,root,parent),values in parents.items():families.setdefault(f,[]).append(math.fsum(values)/len(values))
    means=[math.fsum(values)/len(values) for values in families.values()]
    return math.fsum(means)/len(means) if means else None


def close(a,b,tol=3e-6):
    require((a is None and b is None) or (a is not None and b is not None and abs(a-b)<=tol),'Independent numerical reduction mismatch')


def ce(logits,target):
    import numpy as np
    x=logits.astype(np.float64);maximum=x.max(-1)
    return maximum+np.log(np.exp(x-maximum[...,None]).sum(-1))-np.take_along_axis(x,target[...,None],axis=-1)[...,0]


def verify(p,started):
    c.setup('verify');c.configure_torch()
    import numpy as np
    from pollux.continuous import state_hash
    from pollux.checkpoint import assert_equal
    from .fullcourt_repair_geometry import reconstruction_masks
    meter=c.Meter(p,'verify',started);data=c.load_tokens(p,meter);ref=c.load_reference(p,meter)
    index=c.read_input(p['index_path'],p,meter);schedule=c.read_input(p['schedule_path'],p,meter)['indices']
    require(digest(schedule)==p['schedule_sha'] and len(schedule)==p['target_updates']*p['batch_size'],'Exact finite sampler identity')
    registry=c.read(c.STUDY/'FROZEN_EVALUATION_REGISTRY.json');ready=c.read(c.STUDY/'REFERENCE_READY.json')
    require(digest(registry)==ready['registry_sha'] and ready['status']=='SOURCE_REFERENCES_FROZEN_BEFORE_C0','Preregistered source registry immutable')
    groups=defaultdict(list)
    for i,r in enumerate(index['rows']):
        if Fraction(r['sampling_probability_rational'])>0:groups[r['family_id'],r['stream']].append(i)
    expected=[]
    for key,v in sorted(groups.items()):expected.extend([v[0],v[(len(v)-1)//3],v[2*(len(v)-1)//3],v[-1]])
    require(registry['teacher_indices']==expected and len(set(expected))==80,'Independent source-only evaluation-window construction')
    recorded=[];event_total=valid_total=0
    for stage,first,last in [('train_first',1,p['checkpoint_update']),('train_second',p['checkpoint_update']+1,p['target_updates'])]:
        rows=list(csv.DictReader((c.STUDY/(stage+'_TRACE.csv')).open(encoding='utf-8',newline='')))
        require([int(r['update']) for r in rows]==list(range(first,last+1)),'All successful retained updates, no hidden skip')
        for r in rows:
            meter.check();ids=json.loads(r['window_ids']);step=int(r['update']);require(ids==schedule[(step-1)*p['batch_size']:step*p['batch_size']],'Actual consumed successful draws match frozen schedule')
            count=0;valid=0
            for wi in ids:
                window=data.window(index['rows'][wi]);valid+=16*sum(window['valid'])
                count+=sum(bool(window['valid'][t]) for t,k in p['direct_event_targets_by_window'].get(str(wi),()))
            require(valid==int(r['native_valid_tokens']) and count==int(r['direct_event_tokens']),'Independent actual loss/event denominator')
            close(float(r['loss']),sum(float(r[k]) for k in ('token_NLL','reward_CE','termination_CE')),2e-6)
            require(r['codec_unchanged']=='True' and float(r['gradient_norm'])>0,'Actual immutable codec/native gradient trace')
            recorded.extend(ids);event_total+=count;valid_total+=valid
    require(recorded==schedule and event_total==p['planned_direct_event_occurrences'] and valid_total==p['planned_native_valid_tokens'],'Actual exposure equals the precommitted finite schedule')
    initial=c.read_checkpoint(c.ROOT/p['initial_path'],p['initial_identity'],meter)
    half_receipt=c.read(c.STUDY/'C0_HALF_RECEIPT.json');final_receipt=c.read(c.STUDY/'C0_FINAL_RECEIPT.json')
    half=c.read_checkpoint(c.STUDY/'C0_HALF.pt',half_receipt['identity'],meter);final=c.read_checkpoint(c.STUDY/'C0_FINAL.pt',final_receipt['identity'],meter)
    restore_receipt=c.read(c.STUDY/'train_second_START_PROOF.json');restored=c.read_checkpoint(c.STUDY/'C0_RESTORED_STATE.pt',restore_receipt['actual_restore_snapshot'],meter)
    for key in ('model','optimizer','rng','sampler'):assert_equal(half[key],restored[key])
    codec=lambda saved:{k:v for k,v in saved['model'].items() if not k.startswith('transformer.')}
    require(state_hash(codec(initial))==state_hash(codec(half))==state_hash(codec(final))==p['D1_codec_sha'],'Independent exact frozen codec through trajectory')
    require(state_hash(initial['model'])==p['initial_full_state_sha'] and not initial['optimizer']['state'],'Exact zero-update initial checkpoint')
    for saved,step in ((half,p['checkpoint_update']),(final,p['target_updates'])):
        require(saved['updates']==step and saved['protocol_sha']==p['protocol_sha'] and saved['optimizer']['param_groups']==initial['optimizer']['param_groups'],'One unchanged optimizer recipe/trajectory')
        require(all(int(s['step'].item())==step for s in saved['optimizer']['state'].values()),'Every actual Adam step counter exact')
        require(state_hash(saved['model'])!=p['initial_full_state_sha'],'Genuine retained model changes')
    actual_windows=Counter(recorded);actual_units=Counter()
    for wi,n in actual_windows.items():
        for unit in p['event_units_by_window'].get(str(wi),[]):actual_units[unit]+=n
    require(final['exposure']['units']==dict(actual_units) and final['exposure']['windows']=={str(k):v for k,v in sorted(actual_windows.items())},'Independent per-unit and per-window successful exposure')
    for arm in p['evaluation_arms']:
        prefix=data.branch[arm['root_id'],arm['parent'],arm['arm']]
        for h,native in enumerate(ref[prefix+'__native_reference']):
            meter.reserve('source_projection_calls');m=reconstruction_masks(native);original=m['ball'].copy();m['ball']=m['ball']&~(m['player']|m['opponent'])
            for key,mask in {**m,'ball_original':original}.items():require(np.array_equal(mask,ref[prefix+'__mask_'+key][h]),'Independent source-native object support')
    manifest=c.read(c.STUDY/'GENERATED_MANIFEST.json');predictions={}
    require(set(manifest['files'])==set(p['generated_names']),'All and only frozen initial/final requests')
    for name,record in manifest['files'].items():
        a=c.load_members(c.STUDY/name,record['identity'],['tokens','frames','reward_logits','end_logits'],meter,'generated')
        require(a['tokens'].shape==(1,32,16) and a['frames'].shape==(1,32,3,64,64) and np.isfinite(a['frames']).all(),'All requested generated frames present')
        require(a['tokens'].dtype.kind in 'iu' and a['tokens'].min()>=0 and a['tokens'].max()<64 and a['frames'].min()>=0 and a['frames'].max()<=1,'Valid generated vocabulary/pixels')
        require(record['reprime_count']==12 and all(r['origin']=='GENERATED_ONLY' for r in record['cache_primes'][1:]),'Fixed generated-only cache regime')
        key=(record['root_id'],record['parent'],record['arm']);predictions[record['checkpoint'],key]=a
    ordinary=c.read(c.STUDY/'ORDINARY_METRICS.json')['rows'];paired=c.read(c.STUDY/'PAIRED_METRICS.json')['rows']
    methods=('raw_RGB_copy','same_code_copy','true_code_reconstruction_reference','initial','final')
    actual_case_keys=[(r['method'],r['root_id'],r['parent'],r['pair'],r['h']) for r in paired]
    expected_case_keys={(m,r['root_id'],r['parent'],r['pair'],r['h']) for m in methods for r in registry['cases']}
    require(len(actual_case_keys)==len(set(actual_case_keys))==195 and set(actual_case_keys)==expected_case_keys,'Complete39 by5 paired rows')
    ordinary_keys=[(r['method'],r['root_id'],r['parent'],r['arm'],r['h']) for r in ordinary]
    expected_ordinary={(m,r['root_id'],r['parent'],r['arm'],h) for m in methods for r in p['evaluation_arms'] for h in (4,8,16,32)}
    require(len(ordinary_keys)==len(set(ordinary_keys))==1100 and set(ordinary_keys)==expected_ordinary,'Complete fixed ordinary rows, including unsupported reconstruction H32')
    for r in ordinary:
        rid,parent,arm,h,method=r['root_id'],r['parent'],r['arm'],r['h'],r['method'];prefix=data.branch[rid,parent,arm];i=data.parents[rid,parent]['cache_row']
        labels=data.arm(rid,parent,arm);valid=not bool((labels['terminated'][:h-1]|labels['truncated'][:h-1]).any());require(valid==r['source_valid'],'Independent genuine target censor mask')
        first_score=next((i+1 for i,v in enumerate(labels['rewards']) if v!=0),None)
        require(r['source_score_regime']==('AT_OR_AFTER_SCORE' if first_score is not None and h>=first_score else 'PRE_SCORE'),'Independent pre-score versus post-score naming')
        if not valid or method=='true_code_reconstruction_reference' and h>16:
            require(all(r[k] is None for k in ('ball','player','opponent','background','whole_image')),'Unknown target/reference not fabricated');continue
        if method=='raw_RGB_copy':g=ref['past__real'][i,-1].astype(np.float64)/255
        elif method=='same_code_copy':g=ref['past__decoded'][i,-1].astype(np.float64)
        elif method=='true_code_reconstruction_reference':g=ref[prefix+'__decoded'][h-1].astype(np.float64)
        else:g=predictions[method,(rid,parent,arm)]['frames'][0,h-1].astype(np.float64)
        x=ref[prefix+'__real'][h-1].astype(np.float64)/255;difference=np.abs(g-x)
        for k in ('ball','player','opponent','background'):
            mask=ref[prefix+'__mask_'+k][h-1];value=float(difference[:,mask].sum()/(3*mask.sum())) if mask.any() else None;close(value,r[k])
        close(float(difference.sum()/difference.size),r['whole_image'])
    for r in paired:
        rid,parent,pair,h,method=r['root_id'],r['parent'],r['pair'],r['h'],r['method'];a,b=pair.split('_vs_');pa=data.branch[rid,parent,a];pb=data.branch[rid,parent,b]
        mask=(ref[pa+'__mask_ball_original'][h-1]|ref[pb+'__mask_ball_original'][h-1])&~(ref[pa+'__mask_player'][h-1]|ref[pb+'__mask_player'][h-1]|ref[pa+'__mask_opponent'][h-1]|ref[pb+'__mask_opponent'][h-1])
        require(np.flatnonzero(mask).tolist()==r['source_ball_indices'],'Exact same four-term paired source ROI')
        la=data.arm(rid,parent,a);lb=data.arm(rid,parent,b)
        valid=not bool((la['terminated'][:h-1]|la['truncated'][:h-1]|lb['terminated'][:h-1]|lb['truncated'][:h-1]).any()) and (r['score_boundary'] is None or h<r['score_boundary'])
        require(valid==r['source_valid'],'Independent paired source censoring, never predicted termination')
        truth=ref[pa+'__real'][h-1].astype(np.float64)/255;other=ref[pb+'__real'][h-1].astype(np.float64)/255
        contrast=float(np.abs(truth-other)[:,mask].sum()/(3*mask.sum())) if mask.any() else None
        expected_kind=('POSITIVE_SOURCE_ANCHOR' if contrast is not None and contrast>0 else 'REGISTERED_ANCHOR_CLEAN_BALL_UNEVALUABLE') if r['anchor'] else ('PURE_NO_BALL_EFFECT' if contrast==0 else 'REGISTERED_NEGATIVE_CLEAN_BALL_UNEVALUABLE')
        require(r['source_kind']==expected_kind,'Independent positive/null versus unknown source separation')
        if not r['source_valid'] or not mask.any():require(r.get('matched_MAE') is None,'Source unknown retained');continue
        i=data.parents[rid,parent]['cache_row'];x=ref[pa+'__real'][h-1].astype(np.float64)/255;y=ref[pb+'__real'][h-1].astype(np.float64)/255
        if method=='raw_RGB_copy':g=hyp=ref['past__real'][i,-1].astype(np.float64)/255
        elif method=='same_code_copy':g=hyp=ref['past__decoded'][i,-1].astype(np.float64)
        elif method=='true_code_reconstruction_reference':g=ref[pa+'__decoded'][h-1].astype(np.float64);hyp=ref[pb+'__decoded'][h-1].astype(np.float64)
        else:g=predictions[method,(rid,parent,a)]['frames'][0,h-1].astype(np.float64);hyp=predictions[method,(rid,parent,b)]['frames'][0,h-1].astype(np.float64)
        mean=lambda z:float(z[:,mask].sum()/(3*mask.sum()))
        matched=(mean(np.abs(g-x))+mean(np.abs(hyp-y)))/2;swapped=(mean(np.abs(g-y))+mean(np.abs(hyp-x)))/2
        signed=mean(np.abs(g-hyp-x+y));true=mean(np.abs(x-y));generated=mean(np.abs(g-hyp))
        for key,value in dict(matched_MAE=matched,swapped_MAE=swapped,assignment_gain=swapped-matched,signed_effect_residual=signed,
                              signed_effect_improvement=true-signed,generated_contrast=generated,true_contrast=true).items():close(value,r[key])
        if r['source_kind']=='PURE_NO_BALL_EFFECT':require(r['false_effect']==float(generated>p['null_threshold']),'Fixed original TRAIN-calibrated null threshold')
    # Native likelihood and heads are recomputed from saved logits, never a model.
    teacher_results={}
    batches=data.batch(index['rows'],registry['teacher_indices']);valid=np.array([data.window(index['rows'][i])['valid'] for i in registry['teacher_indices']],bool)
    for label in ('initial','final'):
        record=manifest['teacher'][label];a=c.load_members(c.STUDY/record['file'],record['output'],['logits','reward_logits','end_logits'],meter,'teacher')
        token=ce(a['logits'],batches['tokens'][:,1:]);reward=ce(a['reward_logits'],np.sign(batches['rewards']).astype(np.int64)+1);end=ce(a['end_logits'],batches['terminated'].astype(np.int64))
        nn=16*int(valid.sum());nt=int(valid.sum());forecast=16*int(valid[:,4:].sum())
        values=dict(token_NLL=float((token*valid[:,:,None]).sum()/nn),reward_CE=float((reward*valid).sum()/nt),termination_CE=float((end*valid).sum()/nt),
            forecast_token_NLL=float((token[:,4:]*valid[:,4:,None]).sum()/forecast),token_accuracy=float(((a['logits'].argmax(-1)==batches['tokens'][:,1:])&valid[:,:,None]).sum()/nn),
            reward_accuracy=float(((a['reward_logits'].argmax(-1)==np.sign(batches['rewards']).astype(int)+1)&valid).sum()/nt),
            termination_accuracy=float(((a['end_logits'].argmax(-1)==batches['terminated'])&valid).sum()/nt))
        for key,value in values.items():close(value,record[key],1e-5)
        require(nn==record['valid_tokens'] and nt==record['valid_transitions'] and forecast==record['forecast_tokens'],'Actual native/forecast likelihood denominators');teacher_results[label]=values
    result=c.read(c.STUDY/'C0_RESULT.json')
    for table,rows in ((result['video_tables'],ordinary),(result['action_tables'],paired)):
        for r in table:
            xs=[x for x in rows if x['method']==r['method'] and (x['h']==r['h'] and x['source_valid'] and (r['source_score_regime']=='ALL_SOURCE_VALID' or x['source_score_regime']==r['source_score_regime']) if 'h' in r else x['source_kind']==('POSITIVE_SOURCE_ANCHOR' if r['cohort']=='positive' else 'PURE_NO_BALL_EFFECT'))]
            close(reduce_rows(xs,r['metric']),r['value'])
    nllgain=1-teacher_results['final']['token_NLL']/teacher_results['initial']['token_NLL'];close(nllgain,result['token_NLL_relative_gain'],1e-5)
    # Primary decision is evaluated again from independently reduced saved rows.
    margin=p['margins'];h=p['primary_horizon']
    vm=lambda method,k:reduce_rows([r for r in ordinary if r['method']==method and r['h']==h and r['source_valid'] and r['source_score_regime']==p['primary_score_regime']],k)
    am=lambda method,k,cohort='POSITIVE_SOURCE_ANCHOR':reduce_rows([r for r in paired if r['method']==method and r['source_kind']==cohort],k)
    numeric=lambda *xs:all(x is not None for x in xs)
    primary=[r for r in ordinary if r['method']=='final' and r['h']==h and r['source_valid'] and r['source_score_regime']==p['primary_score_regime'] and r['ball'] is not None]
    enough_video=len({r['family_id'] for r in primary})>=2 and len({(r['root_id'],r['parent']) for r in primary})>=4
    pos=[r for r in paired if r['method']=='final' and r['source_kind']=='POSITIVE_SOURCE_ANCHOR' and r.get('matched_MAE') is not None]
    neg=[r for r in paired if r['method']=='final' and r['source_kind']=='PURE_NO_BALL_EFFECT' and r.get('matched_MAE') is not None]
    enough=len({r['family_id'] for r in pos})>=2 and len({(r['root_id'],r['parent']) for r in pos})>=4 and len({r['family_id'] for r in neg})>=2
    ball=all(numeric(vm('final','ball'),vm(m,'ball')) and vm(m,'ball')-vm('final','ball')>=margin['object'] for m in ('raw_RGB_copy','same_code_copy','initial'))
    guard=all(numeric(vm('final',k),vm(m,k)) and vm('final',k)<=vm(m,k)+margin[k] for m in ('raw_RGB_copy','same_code_copy') for k in ('background','whole_image'))
    predictive=bool(enough_video and ball and guard)
    g=am('final','assignment_gain');ig=am('initial','assignment_gain');sf=am('final','signed_effect_improvement');nf=am('final','false_effect','PURE_NO_BALL_EFFECT')
    absolute=all(numeric(am('final','matched_MAE'),am(m,'matched_MAE')) and am(m,'matched_MAE')-am('final','matched_MAE')>=margin['object'] for m in ('raw_RGB_copy','same_code_copy'))
    action=bool(enough and numeric(g,ig,sf,nf) and g>=margin['assignment'] and sf>=margin['signed_effect'] and absolute and nf<=p['no_effect_family_max'] and g-ig>=margin['assignment'])
    require(result['predictive_pass']==predictive and result['controlled_ROI_action_pass']==action,'Independent primary science criteria; no result-based threshold change')
    trigger=bool(p['C1_scientific_choice']=='RETAIN_CONDITIONAL' and nllgain>=.01 and enough_video and enough and not(predictive and action))
    require(trigger==result['C1_trigger'],'Preregistered C1 trigger only; no C1 execution permission')
    from PIL import Image
    figures=c.read(c.STUDY/'FIGURE_INDEX.json')
    require(len(figures['figures'])==39 and [r['case_key'] for r in figures['gifs']]==p['gif_case_keys'],'All fixed visual cases, no selected demo')
    for r in figures['figures']:
        meter.reserve('visual_header_reads')
        with Image.open(c.STUDY/r['file']) as image:require(image.size==(528,1712) and image.format=='PNG','Complete full-frame comparison panel')
    for r in figures['gifs']:
        meter.reserve('visual_header_reads')
        with Image.open(c.STUDY/r['file']) as image:
            require(image.n_frames==r['encoded_frames'] and r['source_timepoints']==32,'GIF encoding versus scientific timeline')
            duration=0
            for frame in range(image.n_frames):image.seek(frame);duration+=image.info.get('duration',0)
        require(duration==r['total_duration_ms']==32*70,'No shortened scientific timeline from GIF coalescence')
    c.output(c.STUDY/'INDEPENDENT_C0_VERIFICATION.json',dict(status='PASS_SAVED_UPDATES_EXACT_RESTORE_LOGITS_EXPOSURES_AND_PIXEL_REDUCTIONS',
        actual_retained_updates=p['target_updates'],actual_event_tokens=event_total,native_valid_tokens=valid_total,counts=dict(meter.counts),peak_memory=meter.peak,
        neural_forwards=0,optimizer_calls=0,raw_original_source_reopens=0,private_reserved_DEV_FINAL_access=0))
    c.output(c.STUDY/'C0_DECISION.json',dict(status=result['status'],technical_execution_complete=True,C0_updates=p['target_updates'],C1_trigger=trigger,C1_authorized=False,
        predictive_pass=predictive,controlled_ROI_action_pass=action,cohort=p['cohort'],historical_gates_unchanged=True,
        next='Exact separately approved EX-D only if retained C1 trigger is met; otherwise final research closure'))

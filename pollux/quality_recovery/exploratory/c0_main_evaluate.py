"""One initialization/final evaluation; same55 trajectories and fixed teacher set."""
from collections import defaultdict
import time

from . import c0_main_common as c
from .c0_contracts import require,digest
from .c0_profile import token_rollout,torch_batch
from .c0_main_metrics import ordinary,paired,summarize


def source_valid(arm,h):
    return not bool((arm['terminated'][:h-1]|arm['truncated'][:h-1]).any())


def teacher(model,data,rows,ids,p,meter):
    import numpy as np
    import torch
    from pollux.phase3 import losses
    arrays=defaultdict(list);totals=defaultdict(float);valid_tokens=valid_transitions=forecast_tokens=0
    captured={}
    reward_hook=model.transformer.reward_head.register_forward_hook(lambda module,args,out:captured.__setitem__('reward',out.detach()))
    end_hook=model.transformer.termination_head.register_forward_hook(lambda module,args,out:captured.__setitem__('end',out.detach()))
    try:
        with torch.inference_mode():
            for at in range(0,len(ids),p['batch_size']):
                meter.check();batch=torch_batch(data,rows,ids[at:at+p['batch_size']]);meter.reserve('full_transformer_forwards')
                loss,parts=losses(model,batch,{})
                require(torch.isfinite(loss),'Finite matched native teacher evaluation')
                valid=parts['valid'];n=int(parts['valid_tokens']);nt=int(parts['valid_transitions'])
                totals['token_NLL_sum']+=float(parts['token_NLL_sum']);totals['reward_CE_sum']+=float(parts['reward_CE'])*nt;totals['termination_CE_sum']+=float(parts['termination_CE'])*nt
                totals['correct_tokens']+=int(parts['correct_tokens']);valid_tokens+=n;valid_transitions+=nt
                totals['forecast_NLL_sum']+=float((parts['token_CE'][:,4:]*valid[:,4:,None]).sum());forecast_tokens+=16*int(valid[:,4:].sum())
                totals['reward_correct']+=int(((captured['reward'].argmax(-1)==(batch['rewards'].sign().long()+1))&valid).sum())
                totals['termination_correct']+=int(((captured['end'].argmax(-1)==batch['terminated'].long())&valid).sum())
                for key,value in (('logits',parts['logits']),('reward_logits',captured['reward']),('end_logits',captured['end'])):arrays[key].append(value.cpu().numpy().copy())
    finally:reward_hook.remove();end_hook.remove()
    result=dict(token_NLL=totals['token_NLL_sum']/valid_tokens,reward_CE=totals['reward_CE_sum']/valid_transitions,
        termination_CE=totals['termination_CE_sum']/valid_transitions,token_accuracy=totals['correct_tokens']/valid_tokens,
        forecast_token_NLL=totals['forecast_NLL_sum']/forecast_tokens,reward_accuracy=totals['reward_correct']/valid_transitions,
        termination_accuracy=totals['termination_correct']/valid_transitions,valid_tokens=valid_tokens,valid_transitions=valid_transitions,
        forecast_tokens=forecast_tokens,not_same_prefix_action_causal_evidence=True)
    return result,{name:np.concatenate(xs) for name,xs in arrays.items()}


def score_one(method,arm,frames,data,ref,p):
    import numpy as np
    rid,parent,label=arm['root_id'],arm['parent'],arm['arm'];prefix=data.branch[rid,parent,label];source=data.arm(rid,parent,label)
    first_score=next((i+1 for i,r in enumerate(source['rewards']) if r!=0),None);rows=[]
    for h in (4,8,16,32):
        masks={k:ref[prefix+'__mask_'+k][h-1] for k in ('ball','player','opponent','background')}
        valid=source_valid(source,h)
        values=ordinary(ref[prefix+'__real'][h-1],frames[h-1],masks) if valid and frames is not None and (method!='true_code_reconstruction_reference' or h<=16) else {k:None for k in ('ball','player','opponent','background','whole_image')}
        rows.append(dict(root_id=rid,parent=parent,arm=label,family_id=data.spec[rid]['family_id'],h=h,method=method,source_valid=valid,
            source_ball_pixels=int(masks['ball'].sum()),source_score_regime='AT_OR_AFTER_SCORE' if first_score is not None and h>=first_score else 'PRE_SCORE',
            target_reference_not_an_AR_bound=method=='true_code_reconstruction_reference',**values))
    return rows


def all_scores(data,ref,p,registry,predictions):
    """Pure reductions of existing generated/reference arrays, reusable in tests."""
    import numpy as np
    ordinary_rows=[];pair_rows=[];controls={}
    for arm in p['evaluation_arms']:
        rid,parent,label=arm['root_id'],arm['parent'],arm['arm'];prefix=data.branch[rid,parent,label];i=data.parents[rid,parent]['cache_row'];key=(rid,parent,label)
        controls[key]={'raw_RGB_copy':np.repeat(ref['past__real'][i,-1][None],32,0),
            'same_code_copy':np.repeat(ref['past__decoded'][i,-1][None],32,0),
            'true_code_reconstruction_reference':ref[prefix+'__decoded']}
        for method,frames in {**controls[key],**{m:predictions[m,key]['frames'][0] for m in ('initial','final')}}.items():
            ordinary_rows.extend(score_one(method,arm,frames,data,ref,p))
    for r in registry['cases']:
        rid,parent,pair,h=r['root_id'],r['parent'],r['pair'],r['h'];a,b=pair.split('_vs_');pa=data.branch[rid,parent,a];pb=data.branch[rid,parent,b]
        mask=np.zeros(4096,bool);mask[r['source_ball_indices']]=True;mask=mask.reshape(64,64)
        valid=source_valid(data.arm(rid,parent,a),h) and source_valid(data.arm(rid,parent,b),h) and (r['score_boundary'] is None or h<r['score_boundary'])
        source_kind=('POSITIVE_SOURCE_ANCHOR' if r['clean_source_effect_qualified'] else 'REGISTERED_ANCHOR_CLEAN_BALL_UNEVALUABLE') if r['anchor'] else ('PURE_NO_BALL_EFFECT' if r['clean_source_ball_contrast']==0 else 'REGISTERED_NEGATIVE_CLEAN_BALL_UNEVALUABLE')
        for method in ('raw_RGB_copy','same_code_copy','true_code_reconstruction_reference','initial','final'):
            ga=controls[rid,parent,a][method][h-1] if method in controls[rid,parent,a] else predictions[method,(rid,parent,a)]['frames'][0,h-1]
            gb=controls[rid,parent,b][method][h-1] if method in controls[rid,parent,b] else predictions[method,(rid,parent,b)]['frames'][0,h-1]
            value=paired(ref[pa+'__real'][h-1],ref[pb+'__real'][h-1],ga,gb,mask) if valid else dict(status='SOURCE_CENSORED_UNKNOWN',roi_pixels=int(mask.sum()))
            false=(float(value['generated_contrast']>p['null_threshold']) if source_kind=='PURE_NO_BALL_EFFECT' and value.get('matched_MAE') is not None else None)
            pair_rows.append({**r,**value,'method':method,'source_kind':source_kind,'source_valid':valid,'false_effect':false})
    return ordinary_rows,pair_rows


def evaluate(p,started):
    c.setup('evaluate');c.configure_torch()
    import numpy as np
    import torch
    from pollux.phase3 import codec_hash
    from pollux.continuous import state_hash
    meter=c.Meter(p,'evaluate',started);data=c.load_tokens(p,meter);ref=c.load_reference(p,meter)
    registry=c.read(c.STUDY/'FROZEN_EVALUATION_REGISTRY.json');index=c.read_input(p['index_path'],p,meter)
    initial=(c.ROOT/p['initial_path'],p['initial_identity']);final=(c.STUDY/'C0_FINAL.pt',c.read(c.STUDY/'C0_FINAL_RECEIPT.json')['identity'])
    manifest={};teacher_results={};predictions={}
    for label,(path,identity) in [('initial',initial),('final',final)]:
        saved=c.read_checkpoint(path,identity,meter);model=c.build_model(p,saved);model.eval().requires_grad_(False);before=state_hash(model.state_dict())
        result,arrays=teacher(model,data,index['rows'],registry['teacher_indices'],p,meter)
        teacher_path=c.STUDY/f'TEACHER_{label}.npz';file_id=c.save_arrays(teacher_path,arrays,meter)
        teacher_results[label]={**result,'output':file_id,'file':teacher_path.name}
        for number,arm in enumerate(p['evaluation_arms']):
            meter.check();rid,parent,action=arm['root_id'],arm['parent'],arm['arm'];row=data.parents[rid,parent]
            history=torch.from_numpy(data.arrays['past__codes'][row['cache_row']].copy()).long()[None]
            past=torch.tensor(row['past4_actions'],dtype=torch.long)[None];future=data.arm(rid,parent,action)['actions']
            require(len(future)==32,'Registered future external action tape only, no future observations')
            tick=time.perf_counter();partial={};at=[0]
            def available(module,args,out):
                at[0]+=1
                if at[0] in (4,8,16,32):partial[str(at[0])]=time.perf_counter()-tick
            hook=model.transformer.termination_head.register_forward_hook(available)
            try:out=token_rollout(model,history,past,torch.from_numpy(future.copy()).long()[None],meter)
            finally:hook.remove()
            seconds=time.perf_counter()-tick;require(at[0]==32,'All frames returned despite predicted end')
            name=f'generated/{label}_{rid}_p{parent}_{action}.npz';target=c.STUDY/name;target.parent.mkdir(exist_ok=True)
            arrays={key:out[key] for key in ('tokens','frames','reward_logits','end_logits')};identity=c.save_arrays(target,arrays,meter)
            manifest[name]=dict(identity=identity,checkpoint=label,root_id=rid,parent=parent,arm=action,seconds=seconds,
                streaming_horizon_seconds=partial,generated_frames=32,generated_tokens=512,reprime_count=out['reprime_count'],cache_primes=out['cache_primes'],
                timing_scope='Cached source tokens through decoder/reward/end heads; file save excluded; streaming milestones, not separate requests',
                request_index=number,first_request_after_load=number==0,encoder_forwards=0,sample=False,temperature=1.)
            predictions[label,(rid,parent,action)]=arrays
        require(state_hash(model.state_dict())==before and codec_hash(model)==p['D1_codec_sha'],'No inference-time model or frozen codec mutation')
        del model,saved
    ordinary_rows,pair_rows=all_scores(data,ref,p,registry,predictions);result=summarize(ordinary_rows,pair_rows,teacher_results,p)
    c.output(c.STUDY/'GENERATED_MANIFEST.json',dict(files=manifest,teacher=teacher_results,frames=32*len(manifest),no_best_of_N=True,same_registered_arms=True))
    c.output(c.STUDY/'ORDINARY_METRICS.json',dict(rows=ordinary_rows));c.output(c.STUDY/'PAIRED_METRICS.json',dict(rows=pair_rows));c.output(c.STUDY/'C0_RESULT.json',result)
    from .c0_main_visuals import make_visuals
    make_visuals(data,ref,p,registry,predictions,pair_rows,meter)
    c.output(c.STUDY/'EVALUATION_RECEIPT.json',dict(status='MATCHED_INITIAL_FINAL_EVALUATION_COMPLETE',counts=dict(meter.counts),peak_memory=meter.peak,
        actual_generated_frames=32*len(manifest),native_teacher_forwards=meter.counts['full_transformer_forwards'],no_encoder_forwards=True,optimizer_calls=0))

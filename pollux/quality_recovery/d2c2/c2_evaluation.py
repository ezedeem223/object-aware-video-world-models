"""Callable downstream C2 teacher/rollout producer and fixed RGB scorer.

No model is constructed or run on import. The setup grant cannot enter these
functions. Actual retained outputs, quality and device timings remain future
artifacts until their separately authorized stage.
"""
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from . import runtime as c
from .dynamics import rollout
from .generation import GenerationMeter
from .training import stack_windows,state_digest
from .production import arm_ids
from .evaluation import ordinary,paired_case,summarize_rows,c2_decision


def teacher_terms(outputs,window):
    """Sanitize ignored labels before CE, not after an out-of-range lookup."""
    z,r,e=outputs;valid=window['valid'].bool()
    targets=torch.where(valid[...,None],window['tokens'][:,1:],torch.zeros_like(window['tokens'][:,1:]))
    reward=torch.where(valid,window['reward_labels'],torch.zeros_like(window['reward_labels']))
    end=torch.where(valid,window['terminated'],torch.zeros_like(window['terminated']))
    ce=F.cross_entropy(z.reshape(-1,512),targets.reshape(-1),reduction='none').reshape_as(targets)
    rc=F.cross_entropy(r.reshape(-1,3),reward.reshape(-1),reduction='none').reshape_as(valid)
    ec=F.cross_entropy(e.reshape(-1,2),end.reshape(-1),reduction='none').reshape_as(valid)
    return targets,ce,rc,ec


@torch.no_grad()
def produce_checkpoint(model,codec,cache,rows,registry,out,meter,label):
    if not getattr(meter,'allow_c2_evaluation',False) or not getattr(meter,'allow_scientific_inference',False):raise PermissionError('Separate full C2 evaluation grant required')
    c.require(label in ('initial','final') and len(registry['evaluation_arms'])==55 and len(registry['teacher_indices'])==80,'Exact init/final/55arms/80teacher registry')
    model.eval();codec.eval();data=cache.data;device=next(model.parameters()).device
    before=state_digest(model);codec_before=state_digest(codec)
    c.require(codec_before==cache.manifest['codec_state_sha'],'Same frozen GO D2 for init/final')
    out=Path(out);out.mkdir();(out/'generated').mkdir()
    logits_store=np.lib.format.open_memmap(out/'TEACHER_TOKEN_LOGITS.npy',mode='w+',dtype=np.float32,shape=(80,20,64,512))
    r_store=np.lib.format.open_memmap(out/'TEACHER_REWARD_LOGITS.npy',mode='w+',dtype=np.float32,shape=(80,20,3))
    e_store=np.lib.format.open_memmap(out/'TEACHER_END_LOGITS.npy',mode='w+',dtype=np.float32,shape=(80,20,2))
    totals=dict(native_NLL=0.,weighted_NLL=0.,forecast_NLL=0.,reward_CE=0.,end_CE=0.,correct=0,reward_correct=0,end_correct=0,native_tokens=0,forecast_tokens=0,transitions=0)
    from .losses import token_weights
    for at in range(0,80,4):
        w=stack_windows([cache.window(rows[i]) for i in registry['teacher_indices'][at:at+4]]);w={k:v.to(device) for k,v in w.items()}
        z,r,e=model(w['tokens'],w['actions'],w['valid']);valid=w['valid']
        c.require(all(torch.isfinite(x).all() for x in (z,r,e)),'Finite native teacher outputs')
        targets,ce,rc,ec=teacher_terms((z,r,e),w)
        totals['native_NLL']+=float((ce*valid[...,None]).sum());totals['weighted_NLL']+=float((ce*token_weights(w['cell_mask'],valid)).sum())
        totals['forecast_NLL']+=float((ce[:,4:]*valid[:,4:,None]).sum());totals['reward_CE']+=float((rc*valid).sum());totals['end_CE']+=float((ec*valid).sum())
        totals['correct']+=int(((z.argmax(-1)==targets)&valid[...,None]).sum());totals['reward_correct']+=int(((r.argmax(-1)==w['reward_labels'])&valid).sum());totals['end_correct']+=int(((e.argmax(-1)==w['terminated'])&valid).sum())
        totals['native_tokens']+=64*int(valid.sum());totals['forecast_tokens']+=64*int(valid[:,4:].sum());totals['transitions']+=int(valid.sum())
        logits_store[at:at+len(valid)]=z.cpu().numpy();r_store[at:at+len(valid)]=r.cpu().numpy();e_store[at:at+len(valid)]=e.cpu().numpy();meter.check()
    for store in (logits_store,r_store,e_store):store.flush()
    del logits_store,r_store,e_store
    teacher=dict(token_NLL=totals['native_NLL']/totals['native_tokens'],weighted_token_NLL=totals['weighted_NLL']/totals['native_tokens'],forecast_token_NLL=totals['forecast_NLL']/totals['forecast_tokens'],
                 token_accuracy=totals['correct']/totals['native_tokens'],reward_CE=totals['reward_CE']/totals['transitions'],end_CE=totals['end_CE']/totals['transitions'],
                 reward_accuracy=totals['reward_correct']/totals['transitions'],end_accuracy=totals['end_correct']/totals['transitions'],denominators=totals,complete_logit_storage=True,cross_vocabulary_ranking_allowed=False)
    generated=[]
    for arm in registry['evaluation_arms']:
        rid,parent,a=arm['root_id'],arm['parent'],arm['arm'];past,future,stream=arm_ids(data,rid,parent,a)
        initial=torch.as_tensor(np.array(cache.tokens[past],dtype=np.int64),device=device)[None]
        actions=torch.tensor(data.parents[rid,parent]['past4_actions']+stream['labels']['actions'],dtype=torch.int64,device=device)[None]
        c.require(actions.shape==(1,36),'Actual registered4historical/32future action tape')
        frames=[];reward=[];end=[];milestones={};tick=time.perf_counter();old=model.meter;model.meter=GenerationMeter(meter,'scientific')
        def completed(module,args,kwargs,value):
            if args[0].shape[1]!=1:return
            z=value[0][:,-1].argmax(-1);rgb=codec.decode(z);frames.append(rgb.cpu().numpy());reward.append(value[1][:,-1].cpu().numpy());end.append(value[2][:,-1].cpu().numpy())
            if rgb.is_cuda:torch.cuda.synchronize(rgb.device)
            if len(frames) in (4,8,16,32):milestones[str(len(frames))]=time.perf_counter()-tick
        hook=model.register_forward_hook(completed,with_kwargs=True)
        try:tokens,_,trace=rollout(model,initial,actions,32,cached=True)
        finally:hook.remove();model.meter=old
        c.require(len(frames)==32,'All32 real neural outputs regardless of predicted end')
        name=f"generated/{rid}_p{parent}_{a}.npz"
        np.savez(out/name,tokens=tokens.cpu().numpy().astype(np.uint16),frames=np.stack(frames,axis=1),reward_logits=np.stack(reward,axis=1),end_logits=np.stack(end,axis=1))
        generated.append(dict(**arm,path=name,identity=c.fp(out/name),milestone_seconds=milestones,total_seconds=time.perf_counter()-tick,trace=trace,generated_frames=32,generated_IDs=2048,encoder_forwards=0))
    c.require(state_digest(model)==before and state_digest(codec)==codec_before,'No inference or frozen-codec mutation')
    manifest=dict(label=label,model_state_sha=before,codec_state_sha=codec_before,cache_manifest=cache.manifest,teacher=teacher,generated=generated,scope='TRAIN_FEASIBILITY_ONLY')
    c.output(out/'CHECKPOINT_EVALUATION.json',manifest);return manifest


def score_saved(data,registry,units,initial_dir,final_dir,d2_reference_dir,c0_reference,out):
    """Saved-output reductions only; exact same source masks and enrolled arms."""
    out=Path(out);out.mkdir();directories=dict(initial=Path(initial_dir),final=Path(final_dir))
    manifests={k:c.read(v/'CHECKPOINT_EVALUATION.json') for k,v in directories.items()}
    c.require(manifests['initial']['codec_state_sha']==manifests['final']['codec_state_sha'],'Matched init/final same D2')
    with np.load(Path(d2_reference_dir)/'D2_SOURCE_RECONSTRUCTIONS.npz',allow_pickle=False) as archive:
        d2images={int(i):x for i,x in zip(archive['owner_indices'],archive['frames'])}
    predictions={}
    for label,directory in directories.items():
        expected={(r['root_id'],r['parent'],r['arm']) for r in registry['evaluation_arms']}
        actual={(r['root_id'],r['parent'],r['arm']) for r in manifests[label]['generated']}
        c.require(expected==actual and len(actual)==55,'No favorable output/cohort substitution')
        for spec in manifests[label]['generated']:
            path=directory/spec['path'];c.require(c.fp(path)==spec['identity'],'Saved generated identity')
            with np.load(path,allow_pickle=False) as archive:predictions[label,spec['root_id'],spec['parent'],spec['arm']]=archive['frames'][0].copy()
    ordinary_rows=[];pair_rows=[]
    for arm in registry['evaluation_arms']:
        rid,parent,a=arm['root_id'],arm['parent'],arm['arm'];past,future,stream=arm_ids(data,rid,parent,a)
        raw=data.frames([past[-1]])['rgb'][0];same=d2images[past[-1]];first=next((j+1 for j,r in enumerate(stream['labels']['rewards']) if r),None)
        for h in (4,8,16,32):
            i=future[h-1];source=data.frames([i])['rgb'][0];m=data.eval_masks(i);masks={k:m[k] for k in ('ball','player','opponent','background')};valid=stream['valid'][h-1]
            methods=dict(raw_RGB_copy=raw,same_code_copy=same,initial=predictions['initial',rid,parent,a][h-1],final=predictions['final',rid,parent,a][h-1])
            methods['D2_true_code']=d2images.get(i) if h==8 else None
            for method,image in methods.items():
                values=ordinary(source,image,masks) if valid and image is not None else {k:None for k in (*masks,'whole_image')}
                ordinary_rows.append(dict(**arm,family_id=data.records[i]['family_id'],method=method,h=h,source_valid=valid,source_score_regime='AT_OR_AFTER_SCORE' if first is not None and h>=first else 'PRE_SCORE',**values))
    for unit in units:
        case=unit['case'];rid,parent,h=case['root_id'],case['parent'],case['h'];a,b=case['pair'].split('_vs_');pa,fa,sa=arm_ids(data,rid,parent,a);pb,fb,sb=arm_ids(data,rid,parent,b);ia,ib=fa[h-1],fb[h-1]
        source_a,source_b=data.frames([ia,ib])['rgb'];mask=np.zeros(4096,bool);mask[unit['evaluation_source_ball_indices']]=True;mask=mask.reshape(64,64)
        methods=dict(raw_RGB_copy=(data.frames([pa[-1]])['rgb'][0],data.frames([pb[-1]])['rgb'][0]),same_code_copy=(d2images[pa[-1]],d2images[pb[-1]]),D2_true_code=(d2images[ia],d2images[ib]))
        methods.update({label:(predictions[label,rid,parent,a][h-1],predictions[label,rid,parent,b][h-1]) for label in directories})
        valid=sa['valid'][h-1] and sb['valid'][h-1] and (case['score_boundary'] is None or h<case['score_boundary'])
        for method,(ga,gb) in methods.items():pair_rows.append(dict(**paired_case(source_a,source_b,ga,gb,case,mask,valid),method=method))
    summary={k:summarize_rows(ordinary_rows,pair_rows,k) for k in ('raw_RGB_copy','same_code_copy','D2_true_code','initial','final')}
    decision=c2_decision(summary['final'],summary['initial'],summary['raw_RGB_copy'],summary['same_code_copy'],c0_reference,membership_verified=True,technical_complete=True)
    c.output(out/'ORDINARY_METRICS.json',dict(rows=ordinary_rows));c.output(out/'PAIRED_METRICS.json',dict(rows=pair_rows));c.output(out/'SUMMARY.json',summary);c.output(out/'C2_DECISION.json',decision)
    return decision

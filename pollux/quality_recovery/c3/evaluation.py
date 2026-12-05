"""Fixed C3 neural-output production and unchanged saved-output A8 scoring.

Generator, teacher and scorer interfaces are separate. All110 registered
requests run toH32 regardless of predicted end. The one live-path demo is a
distinct precommitted111th request, not a favorable second evaluation.
"""
from pathlib import Path
import time
from .contract import absolute, read, write, fp


def teacher_reduce(logits, reward, end, window):
    import torch
    from ..d2c2.c2_evaluation import teacher_terms
    from ..d2c2.losses import token_weights
    targets, ce, rc, ec = teacher_terms((logits,reward,end),window)
    valid=window['valid'].bool();marked=window['cell_mask'].bool() & valid[...,None]
    change=(targets != window['tokens'][:,:-1]) & valid[...,None]
    correct=logits.argmax(-1)==targets
    weight=token_weights(window['cell_mask'],valid)
    result={}
    for scope,begin in [('native20',0),('forecast16',4)]:
        vv=valid[:,begin:];cc=ce[:,begin:];mm=marked[:,begin:];ss=change[:,begin:]
        mask=vv[...,None].expand_as(cc);hit=correct[:,begin:]
        values=dict(token_NLL_sum=float((cc*mask).sum()),
            weighted_NLL_sum=float((cc*weight[:,begin:]).sum()),
            correct=int((hit&mask).sum()),tokens=int(mask.sum()),
            reward_CE_sum=float((rc[:,begin:]*vv).sum()),end_CE_sum=float((ec[:,begin:]*vv).sum()),
            reward_correct=int(((reward[:,begin:].argmax(-1)==window['reward_labels'][:,begin:])&vv).sum()),
            end_correct=int(((end[:,begin:].argmax(-1)==window['terminated'][:,begin:])&vv).sum()),
            transitions=int(vv.sum()),marked_weight_mass=float((weight[:,begin:]*mm).sum()))
        for name,sub in [('marked',mm),('unmarked',mask&~mm),('source_changed',ss),('source_persistent',mask&~ss)]:
            values[name+'_tokens']=int(sub.sum())
            values[name+'_correct']=int((hit&sub).sum())
            values[name+'_NLL_sum']=float((cc*sub).sum())
        result[scope]=values
    return result


def produce(resources,model,codec,bridge,meter,output,label):
    import numpy as np
    import torch
    from ..d2c2.training import state_digest,stack_windows
    from .generation import Session
    if label not in ('initial','final'):raise ValueError('Only zero-update and fixed8192 endpoint')
    output=Path(output);output.mkdir();(output/'generated').mkdir()
    model.eval();codec.eval();before=state_digest(model);r4_before=state_digest(codec)
    device=next(model.parameters()).device
    generated=[]
    with torch.no_grad():
        for index,arm in enumerate(bridge.registry['evaluation_arms']):
            meter.reserve('scientific_H32_requests')
            observed=bridge.observed(arm)
            ids=torch.as_tensor(observed['ids'],dtype=torch.int64,device=device)[None]
            historical=torch.tensor([observed['historical_actions']],dtype=torch.int64,device=device)
            driver_actions=bridge.action_driver(arm)
            tick=time.perf_counter()
            session=Session(model,codec,ids,historical,meter=meter,
                reference_steps=(1,4,8,16,17,22,32) if index==0 else ())
            frames=[];tokens=[];reward=[];end=[]
            for action in driver_actions:
                step_tick=time.perf_counter()
                result=session.step(int(action))
                frames.append(result['frame'].cpu().numpy())
                tokens.append(result['tokens'].cpu().numpy().astype(np.uint16))
                reward.append(result['reward_logits'].cpu().numpy())
                end.append(result['end_logits'].cpu().numpy())
                result['trace']['model_plus_host_transfer_seconds']=time.perf_counter()-step_tick
            if session.reprime_count!=12 or session.step_index!=32:
                raise ValueError('ActualH17/H22–H32 generated-only policy')
            name=f"generated/{arm['root_id']}_p{arm['parent']}_{arm['arm']}.npz"
            np.savez(output/name,tokens=np.stack(tokens,axis=1),frames=np.stack(frames,axis=1),
                reward_logits=np.stack(reward,axis=1),end_logits=np.stack(end,axis=1),
                supplied_actions=np.asarray(driver_actions,np.int64))
            generated.append(dict(**arm,path=name,identity=fp(output/name),
                observed_context=observed['observed_owner_indices'],
                observed_prefix_sha=session.prefix_sha,trace=session.trace,
                total_seconds=time.perf_counter()-tick,new_frames=32,new_IDs=2048,
                forecast_R4_encoder_calls=0,source_future_feedback=False))
        # Full native logits are precommitted, not removed after seeing quality.
        zstore=np.lib.format.open_memmap(output/'TEACHER_TOKEN_LOGITS.npy',mode='w+',
            dtype=np.float32,shape=(80,20,64,512))
        rstore=np.lib.format.open_memmap(output/'TEACHER_REWARD_LOGITS.npy',mode='w+',
            dtype=np.float32,shape=(80,20,3))
        estore=np.lib.format.open_memmap(output/'TEACHER_END_LOGITS.npy',mode='w+',
            dtype=np.float32,shape=(80,20,2))
        totals={'native20':{},'forecast16':{}}
        for begin in range(0,80,4):
            meter.reserve('teacher_window_forwards',4)
            batch=stack_windows([bridge.window(i) for i in bridge.registry['teacher_indices'][begin:begin+4]])
            batch={k:x.to(device) for k,x in batch.items()}
            z,r,e=model(batch['tokens'],batch['actions'],batch['valid'])
            if not all(bool(torch.isfinite(x).all()) for x in (z,r,e)):
                raise FloatingPointError('Finite complete teacher outputs')
            reduced=teacher_reduce(z,r,e,batch)
            for scope,values in reduced.items():
                for key,value in values.items():totals[scope][key]=totals[scope].get(key,0)+value
            zstore[begin:begin+4]=z.cpu().numpy();rstore[begin:begin+4]=r.cpu().numpy();estore[begin:begin+4]=e.cpu().numpy()
            meter.check()
        for store in (zstore,rstore,estore):store.flush()
        del zstore,rstore,estore
    if state_digest(model)!=before or state_digest(codec)!=r4_before:
        raise ValueError('No model or frozen R4 mutation during inference')
    manifest=dict(label=label,model_state_sha=before,codec_state_sha=r4_before,
        cache_manifest_identity=fp(absolute(resources['cache_manifest_path'])),
        generated=generated,teacher=dict(totals=totals,complete_logit_storage=True,
            windows=80,native20_and_forecast16_separate=True),
        fixed_membership=dict(arms=55,positive=31,null=8),scope='TRAIN_FEASIBILITY_ONLY')
    write(output/'CHECKPOINT_EVALUATION.json',manifest)
    return manifest


def score(resources,bridge,initial_dir,final_dir,output,*,initial_only=False):
    """No model call. All forecasts have already been sealed as native arrays."""
    import numpy as np
    from ..d2c2.evaluation import ordinary,paired_case,summarize_rows,c2_decision
    output=Path(output);output.mkdir()
    directories={'initial':Path(initial_dir)}
    if not initial_only:directories['final']=Path(final_dir)
    manifests={k:read(v/'CHECKPOINT_EVALUATION.json') for k,v in directories.items()}
    if not initial_only and manifests['initial']['codec_state_sha']!=manifests['final']['codec_state_sha']:
        raise ValueError('Exact same frozen R4 for initial/final forecasts')
    with np.load(absolute(resources['R4_source_reconstructions_path']),allow_pickle=False) as source:
        true_images={int(i):x for i,x in zip(source['owner_indices'],source['frames'])}
    predictions={};generated_ids={};traces={}
    expected={(a['root_id'],a['parent'],a['arm']) for a in bridge.registry['evaluation_arms']}
    for label,directory in directories.items():
        generated=manifests[label]['generated']
        if {(a['root_id'],a['parent'],a['arm']) for a in generated}!=expected or len(generated)!=55:
            raise ValueError('All55 exact source-defined arms, no favorable replacement')
        for arm in generated:
            path=directory/arm['path']
            if fp(path)!=arm['identity']:raise ValueError('Exact saved native forecast bytes')
            with np.load(path,allow_pickle=False) as saved:
                key=(label,arm['root_id'],arm['parent'],arm['arm'])
                predictions[key]=saved['frames'][0].copy();generated_ids[key]=saved['tokens'][0].copy()
                if predictions[key].shape!=(32,3,64,64) or generated_ids[key].shape!=(32,64):
                    raise ValueError('All32 frames/64 IDs, no predicted-end censoring')
            traces[key]=arm
    ordinary_rows=[];paired_rows=[];change_rows=[];seam_rows=[]
    for arm in bridge.registry['evaluation_arms']:
        rid,parent,a=arm['root_id'],arm['parent'],arm['arm']
        observed=bridge.observed(arm);past=observed['observed_owner_indices'];future=bridge.source_owners(arm)
        stream=bridge.data.streams['|'.join(map(str,(rid,'BRANCH',parent,a)))]
        raw=bridge.data.frames([past[-1]])['rgb'][0];same=true_images[past[-1]]
        boundary=next((j+1 for j,x in enumerate(stream['labels']['rewards']) if x),None)
        for h in (4,8,16,17,22,32):
            i=future[h-1];target=bridge.data.frames([i])['rgb'][0]
            masks=bridge.data.eval_masks(i)
            masks={k:masks[k] for k in ('ball','player','opponent','background')}
            valid=bool(stream['valid'][h-1])
            methods={'raw_RGB_copy':raw,'same_code_copy':same}
            methods.update({label:predictions[label,rid,parent,a][h-1] for label in directories})
            if h==8:methods['R4_true_code']=true_images.get(i)
            for method,image in methods.items():
                value=ordinary(target,image,masks) if valid and image is not None else {k:None for k in (*masks,'whole_image')}
                row=dict(**arm,family_id=bridge.data.records[i]['family_id'],method=method,h=h,
                    source_valid=valid,source_score_regime='AT_OR_AFTER_SCORE' if boundary is not None and h>=boundary else 'PRE_SCORE',**value)
                (seam_rows if h in (17,22) else ordinary_rows).append(row)
        source=np.asarray(bridge.tokens[future],dtype=np.int64)
        prior_source=np.concatenate([np.asarray(bridge.tokens[[past[-1]]],dtype=np.int64),source[:-1]])
        for label in directories:
            predicted=generated_ids[label,rid,parent,a].astype(np.int64)
            prior_generated=np.concatenate([np.asarray(bridge.tokens[[past[-1]]],dtype=np.int64),predicted[:-1]])
            for h in range(1,33):
                valid=bool(stream['valid'][h-1]) and (h==1 or bool(stream['valid'][h-2]))
                s=source[h-1]!=prior_source[h-1];g=predicted[h-1]!=prior_generated[h-1]
                correct=predicted[h-1]==source[h-1]
                change_rows.append(dict(**arm,family_id=bridge.data.records[future[h-1]]['family_id'],method=label,h=h,source_valid=valid,
                    source_score_regime='AT_OR_AFTER_SCORE' if boundary is not None and h>=boundary else 'PRE_SCORE',
                    comparable_cells=64 if valid else 0,correct=int(correct.sum()) if valid else None,
                    source_changed=int(s.sum()) if valid else None,
                    changed_correct=int((correct&s).sum()) if valid else None,
                    persistent_correct=int((correct&~s).sum()) if valid else None,
                    generated_changed=int(g.sum()) if valid else None,
                    change_TP=int((g&s).sum()) if valid else None,
                    change_FP=int((g&~s).sum()) if valid else None,
                    change_FN=int((~g&s).sum()) if valid else None,
                    change_TN=int((~g&~s).sum()) if valid else None,
                    exact_grid_repeat=bool(np.array_equal(predicted[h-1],prior_generated[h-1])),
                    hamming=int((predicted[h-1]!=source[h-1]).sum()) if valid else None))
    prefix_rows=[]
    for unit in bridge.units:
        case=unit['case'];rid,parent,h=case['root_id'],case['parent'],case['h'];a,b=case['pair'].split('_vs_')
        arms=[dict(root_id=rid,parent=parent,arm=x) for x in (a,b)]
        observed=[bridge.observed(x) for x in arms];future=[bridge.source_owners(x) for x in arms]
        source_a,source_b=bridge.data.frames([future[0][h-1],future[1][h-1]])['rgb']
        mask=np.zeros(4096,bool);mask[unit['evaluation_source_ball_indices']]=True;mask=mask.reshape(64,64)
        streams=[bridge.data.streams['|'.join(map(str,(rid,'BRANCH',parent,x)))] for x in (a,b)]
        valid=bool(streams[0]['valid'][h-1] and streams[1]['valid'][h-1] and
            (case['score_boundary'] is None or h<case['score_boundary']))
        methods={'raw_RGB_copy':tuple(bridge.data.frames([x['observed_owner_indices'][-1]])['rgb'][0] for x in observed),
            'same_code_copy':tuple(true_images[x['observed_owner_indices'][-1]] for x in observed),
            'R4_true_code':(true_images[future[0][h-1]],true_images[future[1][h-1]])}
        methods.update({label:(predictions[label,rid,parent,a][h-1],predictions[label,rid,parent,b][h-1]) for label in directories})
        for method,(ga,gb) in methods.items():
            row=dict(**paired_case(source_a,source_b,ga,gb,case,mask,valid),method=method)
            if row.get('true_contrast'):
                row['generated_to_source_magnitude_ratio']=row['generated_contrast']/row['true_contrast']
            else:row['generated_to_source_magnitude_ratio']=None
            paired_rows.append(row)
        action_tapes=[bridge.action_driver(x) for x in arms]
        divergence=next((j+1 for j,(x,y) in enumerate(zip(*action_tapes)) if x!=y),None)
        same_history=observed[0]['observed_owner_indices']==observed[1]['observed_owner_indices'] and observed[0]['historical_actions']==observed[1]['historical_actions']
        for label in directories:
            count=32 if divergence is None else divergence-1
            exact_ids=np.array_equal(generated_ids[label,rid,parent,a][:count],generated_ids[label,rid,parent,b][:count])
            exact_pixels=np.array_equal(predictions[label,rid,parent,a][:count],predictions[label,rid,parent,b][:count])
            prefix_rows.append(dict(**case,method=label,same_observed_history=same_history,
                first_differing_supplied_action_h=divergence,prefix_compared_frames=count,
                exact_generated_prefix_IDs=bool(exact_ids),exact_decoded_prefix_RGB=bool(exact_pixels),
                registered_event_h=h,native_target_observation=h+4,native_action_index=h+3,
                no_learned_controllability_claim=True))
            if same_history and count and (not exact_ids or not exact_pixels):
                raise ValueError('Deterministic common-action prefix mismatch')
    summaries={k:summarize_rows(ordinary_rows,paired_rows,k) for k in
        ['raw_RGB_copy','same_code_copy','R4_true_code']+list(directories)}
    full_membership=True
    for label in directories:
        ordinary_primary=[x for x in ordinary_rows if x['method']==label and x['h']==8 and
            x['source_valid'] and x['source_score_regime']=='PRE_SCORE' and x['ball'] is not None]
        positive=[x for x in paired_rows if x['method']==label and x['source_kind']=='POSITIVE_SOURCE_ANCHOR' and x.get('matched_MAE') is not None]
        null=[x for x in paired_rows if x['method']==label and x['source_kind']=='PURE_NO_BALL_EFFECT' and x.get('false_effect') is not None]
        full_membership=full_membership and len(ordinary_primary)==55 and len(positive)==31 and len(null)==8
    if initial_only and not full_membership:
        raise ValueError('Original55/31/8 source support unavailable before fit')
    core=read(absolute(resources['core_path']))
    # Verify same raw/R4 control scalars against their pre-fit native source
    # measurements; never move a bound to a favorable rounded report value.
    original=read(absolute(resources['R4_summaries_path']))
    for method,key in [('raw_RGB_copy','raw_RGB_copy'),('same_code_copy','same_code_copy')]:
        for field in ('ball','player','opponent','background','whole_image','matched_MAE'):
            if summaries[method][field]!=original[key][field]:
                raise ValueError('Exact native control identity/precision discrepancy: '+field)
    m=1/255
    frozen_bounds=dict(ball=min(.1706700980259,summaries['raw_RGB_copy']['ball']-m,
        summaries['same_code_copy']['ball']-m,summaries['initial']['ball']-m),
        player=core['references']['final']['player']+m,opponent=core['references']['final']['opponent']+m,
        background=min(summaries[x]['background'] for x in ('raw_RGB_copy','same_code_copy'))+m,
        whole_image=min(summaries[x]['whole_image'] for x in ('raw_RGB_copy','same_code_copy'))+m,
        matched_MAE=min(core['references']['final']['matched_MAE'],summaries['raw_RGB_copy']['matched_MAE'],
            summaries['same_code_copy']['matched_MAE'])-m,
        assignment_gain=max(m,summaries['initial']['assignment_gain']+m),
        signed_effect_improvement=m,null_false_effect=.10)
    if initial_only:
        gate=dict(status='INITIAL_NATIVE_CONTROLS_AND_A8_BOUNDS_FROZEN_BEFORE_FIT',
            bounds=frozen_bounds,init_model_state_sha=manifests['initial']['model_state_sha'],
            source_support=summaries['initial']['support'],no_scientific_final_result=True)
    else:
        gate=c2_decision(summaries['final'],summaries['initial'],summaries['raw_RGB_copy'],
            summaries['same_code_copy'],core['references']['final'],membership_verified=full_membership,technical_complete=True)
        expected=read(Path(initial_dir).parent/'C3_initial_scored/C3_INITIAL_BOUNDS.json')
        if frozen_bounds!=expected['bounds']:
            raise ValueError('No post-fit change to actual zero-update dependent bounds')
        gate.update(candidate='C3',codec='R4',codec_state_sha=manifests['final']['codec_state_sha'],
            default_presentation_model='C3' if gate['tier']=='BOTH_PASS' else 'C0',
            predictive_and_action_are_separate=True,new_study_authorized=False,bounds=frozen_bounds)
    for name,value in [('ORDINARY_METRICS',dict(rows=ordinary_rows)),('PAIRED_METRICS',dict(rows=paired_rows)),
            ('SOURCE_CHANGE_DIAGNOSTICS',dict(rows=change_rows)),('REPRIME_SEAM_METRICS',dict(rows=seam_rows)),
            ('COMMON_PREFIX_AND_ACTION_CLOCK',dict(rows=prefix_rows)),('SUMMARY',summaries),
            ('C3_INITIAL_BOUNDS' if initial_only else 'C3_DECISION',gate)]:
        write(output/(name+'.json'),value)
    return gate

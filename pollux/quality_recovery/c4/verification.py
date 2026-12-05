"""Independent streamed saved-array verification; no Torch or neural calls.

The pixel/paired arithmetic below is independent of the producer adapters.
Teacher logits are recomputed in float64 on the full two saved sets with the
inherited FP32 comparison tolerance, never claimed bitwise equal to GPU CE.
"""
from collections import defaultdict
from pathlib import Path
import math
from ..c3.contract import read,write,fp,absolute


def image(x):
    import numpy as np
    x=np.asarray(x)
    value=x.astype(np.float64)/(255 if x.dtype==np.uint8 else 1)
    if value.shape!=(3,64,64) or not np.isfinite(value).all() or value.min()<0 or value.max()>1:
        raise ValueError('Complete finite native RGB01')
    return value


def region(x,y,mask):
    import numpy as np
    if not mask.any():return None
    return float(np.abs(x-y)[:,mask].mean())


def pixels(source,predicted,masks):
    import numpy as np
    x,y=image(source),image(predicted)
    return dict(**{k:region(x,y,m) for k,m in masks.items()},whole_image=float(np.abs(x-y).mean()))


def pair(source_a,source_b,generated_a,generated_b,mask,anchor):
    import numpy as np
    if not mask.any():return {}
    x,y,g,h=map(image,(source_a,source_b,generated_a,generated_b))
    aa,bb=region(g,x,mask),region(h,y,mask)
    ab,ba=region(g,y,mask),region(h,x,mask)
    source=float(np.abs(x-y)[:,mask].mean())
    predicted=float(np.abs(g-h)[:,mask].mean())
    residual=float(np.abs((g-h)-(x-y))[:,mask].mean())
    return dict(matched_MAE=(aa+bb)/2,swapped_MAE=(ab+ba)/2,
        assignment_gain=(ab+ba-aa-bb)/2,signed_effect_residual=residual,
        zero_effect_residual=source,signed_effect_improvement=source-residual,
        generated_contrast=predicted,true_contrast=source,absolute_A=aa,absolute_B=bb,
        false_effect=float(predicted>.10008446155115958) if not anchor else None)


def macro(rows,field):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows:
        if r.get(field) is not None:
            groups[r['family_id']][(r['root_id'],r['parent'])][r.get('pair',r.get('arm'))].append(float(r[field]))
    families=[]
    for family,parents in sorted(groups.items()):
        pp=[]
        for key,units in sorted(parents.items()):
            values=[sum(v)/len(v) for v in units.values()]
            pp.append(sum(values)/len(values))
        families.append(sum(pp)/len(pp))
    return sum(families)/len(families) if families else None


def verify(resources,meter,bridge,root,output):
    import numpy as np
    root,output=Path(root),Path(output)
    scored=root/'C4_scored'
    ordinary=read(scored/'ORDINARY_METRICS.json')['rows']
    paired=read(scored/'PAIRED_METRICS.json')['rows']
    summaries=read(scored/'SUMMARY.json')
    decision=read(scored/'C4_SCIENTIFIC_QUALIFICATION.json')
    comparisons=0;max_pixel_delta=0.;teacher_max_normalized_delta=0.
    def equal(a,b,label):
        nonlocal comparisons,max_pixel_delta
        comparisons+=1
        if a is None or b is None:
            if a is not None or b is not None:raise ValueError('Missingness mismatch: '+label)
            return
        delta=abs(float(a)-float(b));max_pixel_delta=max(max_pixel_delta,delta)
        if delta!=0:raise ValueError('Native unrounded pixel/scalar mismatch: '+label)
    arrays={};meta={};ID_arrays={}
    for label in ('initial','final'):
        directory=absolute(resources['C3_baseline_evaluation_path']) if label=='initial' else root/'C4_final_evaluation'
        manifest=read(directory/'CHECKPOINT_EVALUATION.json');meta[label]=manifest
        expected={(a['root_id'],a['parent'],a['arm']) for a in bridge.registry['evaluation_arms']}
        if len(manifest['generated'])!=55 or {(a['root_id'],a['parent'],a['arm']) for a in manifest['generated']}!=expected:
            raise ValueError('Independent complete55-arm membership')
        for spec in manifest['generated']:
            path=directory/spec['path']
            if fp(path)!=spec['identity']:raise ValueError('Native generated file identity')
            with np.load(path,allow_pickle=False) as saved:
                arrays[label,spec['root_id'],spec['parent'],spec['arm']]=saved['frames'][0].copy()
                ids=saved['tokens']
                if ids.shape!=(1,32,64) or ids.dtype!=np.uint16 or ids.min()<0 or ids.max()>511:
                    raise ValueError('All generated IDs,ordinary uint16 range')
                ID_arrays[label,spec['root_id'],spec['parent'],spec['arm']]=ids[0].copy()
                tape=bridge.action_driver(spec)
                if not np.array_equal(saved['supplied_actions'],tape):raise ValueError('Actual action tape identity')
            if [x['h'] for x in spec['trace'] if x['reprime']]!=[17]+list(range(22,33)):
                raise ValueError('Actual generated-only12 re-prime events')
            for h,row in enumerate(spec['trace'],1):
                if (row['native_action_index']!=h+3 or row['generated_observation_index']!=h+4 or
                        row['action']!=tape[h-1] or row['source_future_used']):
                    raise ValueError('Actual saved owner/action clock and access scope')
    with np.load(absolute(resources['R4_source_reconstructions_path']),allow_pickle=False) as saved:
        recon={int(i):x for i,x in zip(saved['owner_indices'],saved['frames'])}
    measured=[];expected_keys=set()
    rowmap={(r['method'],r['root_id'],r['parent'],r['arm'],r['h']):r for r in ordinary}
    for arm in bridge.registry['evaluation_arms']:
        rid,p,a=arm['root_id'],arm['parent'],arm['arm'];observed=bridge.observed(arm)
        past=observed['observed_owner_indices'][-1];future=bridge.source_owners(arm)
        stream=bridge.data.streams['|'.join(map(str,(rid,'BRANCH',p,a)))]
        boundary=next((j+1 for j,x in enumerate(stream['labels']['rewards']) if x),None)
        for h in (4,8,16,32):
            owner=future[h-1];source=bridge.data.frames([owner])['rgb'][0]
            source_masks=bridge.data.eval_masks(owner)
            masks={k:source_masks[k] for k in ('ball','player','opponent','background')}
            methods={'raw_RGB_copy':bridge.data.frames([past])['rgb'][0],
                'same_code_copy':recon[past],
                'initial':arrays['initial',rid,p,a][h-1],
                'final':arrays['final',rid,p,a][h-1]}
            if h==8:methods['R4_true_code']=recon[owner]
            for method,predicted in methods.items():
                key=(method,rid,p,a,h);expected_keys.add(key)
                stored=rowmap[key];valid=bool(stream['valid'][h-1])
                regime='AT_OR_AFTER_SCORE' if boundary is not None and h>=boundary else 'PRE_SCORE'
                if stored['source_valid']!=valid or stored['source_score_regime']!=regime:
                    raise ValueError('Source censor/stratum,never predicted-end censor')
                actual=pixels(source,predicted,masks) if valid else {k:None for k in (*masks,'whole_image')}
                for k,v in actual.items():equal(v,stored[k],'ordinary/'+k)
                measured.append(dict(stored,**actual))
    if set(rowmap)!=expected_keys or len(ordinary)!=len(expected_keys):
        raise ValueError('Independent full ordinary row membership,no duplicate or omitted key')
    pairmap={(r['method'],r['root_id'],r['parent'],r['pair'],r['h']):r for r in paired}
    measured_pairs=[];expected_pair_keys=set()
    for unit in bridge.units:
        case=unit['case'];rid,p,h=case['root_id'],case['parent'],case['h'];a,b=case['pair'].split('_vs_')
        arms=[dict(root_id=rid,parent=p,arm=x) for x in (a,b)]
        obs=[bridge.observed(x) for x in arms];future=[bridge.source_owners(x) for x in arms]
        sa,sb=bridge.data.frames([future[0][h-1],future[1][h-1]])['rgb']
        mask=np.zeros(4096,bool);mask[unit['evaluation_source_ball_indices']]=True;mask=mask.reshape(64,64)
        methods={'raw_RGB_copy':tuple(bridge.data.frames([x['observed_owner_indices'][-1]])['rgb'][0] for x in obs),
            'same_code_copy':tuple(recon[x['observed_owner_indices'][-1]] for x in obs),
            'R4_true_code':tuple(recon[x[h-1]] for x in future)}
        methods.update({label:(arrays[label,rid,p,a][h-1],arrays[label,rid,p,b][h-1]) for label in ('initial','final')})
        for method,(ga,gb) in methods.items():
            key=(method,rid,p,case['pair'],h);expected_pair_keys.add(key);stored=pairmap[key]
            value=pair(sa,sb,ga,gb,mask,case['anchor'])
            if not stored['source_valid'] or not value:raise ValueError('Original fixed paired source support')
            for k,v in value.items():equal(v,stored.get(k),'paired/'+k)
            measured_pairs.append(dict(stored,**value))
    if set(pairmap)!=expected_pair_keys or len(paired)!=len(expected_pair_keys):raise ValueError('Complete31positive/8null keyed rows')
    for method,summary in summaries.items():
        video=[r for r in measured if r['method']==method and r['h']==8 and r['source_valid'] and r['source_score_regime']=='PRE_SCORE']
        positive=[r for r in measured_pairs if r['method']==method and r['source_kind']=='POSITIVE_SOURCE_ANCHOR']
        null=[r for r in measured_pairs if r['method']==method and r['source_kind']=='PURE_NO_BALL_EFFECT']
        for field in ('ball','player','opponent','background','whole_image'):equal(macro(video,field),summary[field],'macro/'+field)
        for field in ('matched_MAE','assignment_gain','signed_effect_improvement'):equal(macro(positive,field),summary[field],'positive/'+field)
        equal(macro(null,'false_effect'),summary['null_false_effect'],'null_macro')
    # An independent direct conjunction, not the producer's decision function.
    final=summaries['final'];bounds=decision['original_A8_bounds'];support=len([r for r in measured if r['method']=='final' and r['h']==8 and r['source_valid'] and r['source_score_regime']=='PRE_SCORE'])==55
    initial=read(absolute(resources['C3_original_summary_path']))['initial'];raw=summaries['raw_RGB_copy'];same=summaries['same_code_copy']
    c0=read(absolute(resources['core_path']))['references']['final'];margin=1/255
    expected_bounds=dict(ball=min(.1706700980259,raw['ball']-margin,same['ball']-margin,initial['ball']-margin),
        player=c0['player']+margin,opponent=c0['opponent']+margin,
        background=min(raw['background'],same['background'])+margin,
        whole_image=min(raw['whole_image'],same['whole_image'])+margin,
        matched_MAE=min(c0['matched_MAE'],raw['matched_MAE'],same['matched_MAE'])-margin,
        assignment_gain=max(margin,initial['assignment_gain']+margin),
        signed_effect_improvement=margin,null_false_effect=.10)
    if expected_bounds!=bounds:raise ValueError('Independent actual init-dependent and native control bounds')
    prediction=all(final[k] is not None and final[k]<=bounds[k] for k in ('ball','player','opponent','background','whole_image')) and support
    action=(final['matched_MAE']<=bounds['matched_MAE'] and final['assignment_gain']>=bounds['assignment_gain'] and
        final['signed_effect_improvement']>=bounds['signed_effect_improvement'] and final['null_false_effect']<=.10 and support)
    if prediction!=decision['original_predictive_pass'] or action!=decision['original_action_pass']:
        raise ValueError('Independent full A8 conjunction')
    secondary=any(c0[k]-final[k]>=margin for k in ('player','opponent'))
    tier='BOTH_PASS' if prediction and action else 'PREDICTIVE_ONLY' if prediction else 'ACTION_ONLY' if action else 'PARTIAL_SECONDARY_GAIN' if secondary else 'NO_UPGRADE'
    if tier!=decision['original_A8_tier']:raise ValueError('Independent frozen scientific tier')
    teacher_checks=[]
    for label in ('initial','final'):
        directory=absolute(resources['C3_baseline_evaluation_path']) if label=='initial' else root/'C4_final_evaluation'
        z=np.load(directory/'TEACHER_TOKEN_LOGITS.npy',mmap_mode='r',allow_pickle=False)
        r=np.load(directory/'TEACHER_REWARD_LOGITS.npy',mmap_mode='r',allow_pickle=False)
        e=np.load(directory/'TEACHER_END_LOGITS.npy',mmap_mode='r',allow_pickle=False)
        totals={'native20':defaultdict(float),'forecast16':defaultdict(float)}
        if z.shape!=(80,20,64,512) or z.dtype!=np.float32:raise ValueError('Full native teacher logits')
        for i,row_index in enumerate(bridge.registry['teacher_indices']):
            w=bridge.window(row_index,tensor=False);valid=w['valid'].astype(bool)
            targets=np.where(valid[:,None],w['tokens'][1:],0)
            rewards=np.where(valid,np.sign(w['rewards'])+1,0).astype(np.int64)
            ends=np.where(valid,w['terminated'],0).astype(np.int64)
            zz=np.asarray(z[i],dtype=np.float64);rr=np.asarray(r[i],dtype=np.float64);ee=np.asarray(e[i],dtype=np.float64)
            if not all(np.isfinite(x).all() for x in (zz,rr,ee)):raise ValueError('Finite full teacher arrays')
            ce=np.logaddexp.reduce(zz,axis=-1)-np.take_along_axis(zz,targets[...,None],axis=-1)[...,0]
            rc=np.logaddexp.reduce(rr,axis=-1)-np.take_along_axis(rr,rewards[:,None],axis=-1)[:,0]
            ec=np.logaddexp.reduce(ee,axis=-1)-np.take_along_axis(ee,ends[:,None],axis=-1)[:,0]
            marked=w['cell_mask'].astype(bool)&valid[:,None]
            weight=(1+marked.astype(np.float64))*64/(64+marked.sum(-1,keepdims=True))
            change=(targets!=w['tokens'][:-1])&valid[:,None];correct=zz.argmax(-1)==targets
            for scope,begin in [('native20',0),('forecast16',4)]:
                v=valid[begin:];mask=np.broadcast_to(v[:,None],(20-begin,64));cc=ce[begin:];hit=correct[begin:]
                t=totals[scope];t['token_NLL_sum']+=float((cc*mask).sum());t['weighted_NLL_sum']+=float((cc*weight[begin:]*mask).sum())
                t['correct']+=int((hit&mask).sum());t['tokens']+=int(mask.sum());t['transitions']+=int(v.sum())
                t['reward_CE_sum']+=float((rc[begin:]*v).sum());t['end_CE_sum']+=float((ec[begin:]*v).sum())
                t['reward_correct']+=int(((rr[begin:].argmax(-1)==rewards[begin:])&v).sum())
                t['end_correct']+=int(((ee[begin:].argmax(-1)==ends[begin:])&v).sum())
                t['marked_weight_mass']+=float((weight[begin:]*marked[begin:]).sum())
                for name,sub in [('marked',marked[begin:]),('unmarked',mask&~marked[begin:]),
                        ('source_changed',change[begin:]),('source_persistent',mask&~change[begin:])]:
                    t[name+'_tokens']+=int(sub.sum());t[name+'_correct']+=int((hit&sub).sum());t[name+'_NLL_sum']+=float((cc*sub).sum())
            if i%4==0:meter.check()
        expected=meta[label]['teacher']['totals']
        for scope,values in expected.items():
            for key,want in values.items():
                got=totals[scope][key];comparisons+=1
                if 'sum' not in key and 'mass' not in key:
                    if got!=want:raise ValueError('Exact teacher count/accuracy: '+key)
                elif not math.isclose(got,want,abs_tol=1e-5,rel_tol=1e-4):
                    raise ValueError('Original FP32 teacher comparison tolerance: '+key)
        normalized=abs(totals['native20']['token_NLL_sum']/totals['native20']['tokens']-
            expected['native20']['token_NLL_sum']/expected['native20']['tokens'])
        teacher_max_normalized_delta=max(teacher_max_normalized_delta,normalized)
        teacher_checks.append(dict(label=label,windows=80,all_logits_recomputed=True,
            normalized_NLL_abs_delta=normalized,atol=1e-5,rtol=1e-4))
    change_rows=read(scored/'SOURCE_CHANGE_DIAGNOSTICS.json')['rows']
    changed_keys=set();change_map={(r['method'],r['root_id'],r['parent'],r['arm'],r['h']):r for r in change_rows}
    for arm in bridge.registry['evaluation_arms']:
        rid,p,a=arm['root_id'],arm['parent'],arm['arm'];future=bridge.source_owners(arm)
        observed=bridge.observed(arm);last=observed['observed_owner_indices'][-1]
        source=np.asarray(bridge.tokens[future],np.int64)
        prior=np.concatenate([np.asarray(bridge.tokens[[last]],np.int64),source[:-1]])
        stream=bridge.data.streams['|'.join(map(str,(rid,'BRANCH',p,a)))]
        for label in ('initial','final'):
            generated=ID_arrays[label,rid,p,a].astype(np.int64)
            previous=np.concatenate([np.asarray(bridge.tokens[[last]],np.int64),generated[:-1]])
            for j in range(32):
                key=(label,rid,p,a,j+1);changed_keys.add(key);row=change_map[key]
                valid=bool(stream['valid'][j]) and (j==0 or bool(stream['valid'][j-1]))
                if row['source_valid']!=valid:raise ValueError('Comparable same-episode source-change validity')
                s=source[j]!=prior[j];g=generated[j]!=previous[j];correct=generated[j]==source[j]
                values=dict(comparable_cells=64 if valid else 0,exact_grid_repeat=bool(np.array_equal(generated[j],previous[j])))
                for name,value in [('correct',correct.sum()),('source_changed',s.sum()),('changed_correct',(correct&s).sum()),
                        ('persistent_correct',(correct&~s).sum()),('generated_changed',g.sum()),('change_TP',(g&s).sum()),
                        ('change_FP',(g&~s).sum()),('change_FN',(~g&s).sum()),('change_TN',(~g&~s).sum()),
                        ('hamming',(generated[j]!=source[j]).sum())]:values[name]=int(value) if valid else None
                for name,value in values.items():
                    comparisons+=1
                    if row[name]!=value:raise ValueError('Independent saved temporal change: '+name)
    if set(change_map)!=changed_keys or len(change_rows)!=3520:raise ValueError('Complete initial/final32-step change membership')
    prefix_rows=read(scored/'COMMON_PREFIX_AND_ACTION_CLOCK.json')['rows']
    prefix_map={(r['method'],r['root_id'],r['parent'],r['pair'],r['h']):r for r in prefix_rows}
    prefix_keys=set()
    for unit in bridge.units:
        c=unit['case'];rid,p,h=c['root_id'],c['parent'],c['h'];a,b=c['pair'].split('_vs_')
        arms=[dict(root_id=rid,parent=p,arm=x) for x in (a,b)]
        obs=[bridge.observed(x) for x in arms];tapes=[bridge.action_driver(x) for x in arms]
        diverge=next((j+1 for j,(x,y) in enumerate(zip(*tapes)) if x!=y),None)
        count=32 if diverge is None else diverge-1
        same=obs[0]['observed_owner_indices']==obs[1]['observed_owner_indices'] and obs[0]['historical_actions']==obs[1]['historical_actions']
        for label in ('initial','final'):
            key=(label,rid,p,c['pair'],h);prefix_keys.add(key);row=prefix_map[key]
            values=dict(same_observed_history=same,first_differing_supplied_action_h=diverge,prefix_compared_frames=count,
                exact_generated_prefix_IDs=bool(np.array_equal(ID_arrays[label,rid,p,a][:count],ID_arrays[label,rid,p,b][:count])),
                exact_decoded_prefix_RGB=bool(np.array_equal(arrays[label,rid,p,a][:count],arrays[label,rid,p,b][:count])),
                native_target_observation=h+4,native_action_index=h+3)
            for name,value in values.items():
                comparisons+=1
                if row[name]!=value:raise ValueError('Independent actual prefix/action clock: '+name)
            if same and count and not (values['exact_generated_prefix_IDs'] and values['exact_decoded_prefix_RGB']):
                raise ValueError('Actual common-action deterministic prefix failure')
    if set(prefix_map)!=prefix_keys or len(prefix_rows)!=78:raise ValueError('Complete actual39-pair two-endpoint prefix receipts')
    # Exact retained schedule/counters are independent from scalar quality.
    import json
    paired_h_total=0
    for role,begin in (('fit_head',0),('fit_tail',16384)):
        for rank in (0,1):
            directory=root/'workers'/f'{role}_rank{rank}'
            counters=read(directory/'COUNTERS.json')['counts']
            events=bridge.paired_schedule['events'][begin//64:begin//64+256]
            hs=sum(e['rank_pairs'][rank]['horizon'] for e in events)
            paired_h_total+=hs
            required=dict(C4_forwards=8192,ordinary_outer_forwards=8192,
                backwards=8192,backward_successes=8192,optimizer_attempts=4096,
                optimizer_physical_successes=4096,committed_global_steps=4096,
                clips=4096,source_denominator_all_reduces=4096,
                control_all_reduces=28672,metric_all_reduces=4096,
                paired_source_pairs=256,paired_transformer_forwards=hs+256,
                paired_attention_calls=4*(hs+256),paired_decoder_forwards=hs,
                paired_arm_generated_frames=2*hs,paired_target_frame_reads=2*hs,
                R4_decoder_forwards=hs,R4_decoder_successes=hs,
                R4_decoded_frame_occurrences=2*hs)
            if any(counters.get(k,0)!=v for k,v in required.items()):
                raise ValueError('Complete actual C4 retained physical counters: '+role+'/'+str(rank))
            rows=[json.loads(x) for x in (directory/'TRAINING_CURVE.log').read_text('utf-8').splitlines()]
            if len(rows)!=4096:raise ValueError('Every successful retained update has an actual curve row')
            for j,row in enumerate(rows):
                cursor=begin+4*(j+1);update=cursor//4
                if (row['global_cursor']!=cursor or row['logical_global_update']!=update
                        or row['physical_rank_optimizer_successes']!=1
                        or row['committed_global_successes']!=1
                        or row['local_row_indices']!=bridge.schedule[cursor-4+2*rank:cursor-2+2*rank]
                        or row['paired']!=(update%16==0)):
                    raise ValueError('Exact ordinary cursor, source ownership and auxiliary cadence')
                if update%16==0:
                    pair=bridge.paired_schedule['events'][update//16-1]['rank_pairs'][rank]
                    if row['source_pair_id']!=pair['pair_id'] or row['actual_registered_h']!=pair['horizon']:
                        raise ValueError('No source-pair schedule substitution')
            restored=read(directory/'RESTORATION.json')
            if (restored['cursor']!=begin or restored['pair_event_cursor']!=begin//64
                    or not restored['optimizer_exact']['equal'] or not restored['RNG_exact']['equal']):
                raise ValueError('Actual exact zero/midpoint model, moments and rank RNG continuation')
    if paired_h_total*2!=16804:raise ValueError('All actual auxiliary arms and full horizons retained')
    dropout_calls=0
    for directory in (root/'workers').iterdir():
        counter=directory/'COUNTERS.json'
        if not counter.is_file():continue
        counts=read(counter)['counts']
        expected=4*(counts.get('C4_forwards',0)+counts.get('paired_transformer_forwards',0))
        calls=0
        for audit in directory.glob('ACTUAL_C4_SDPA_ARGUMENTS_*.json'):
            for item in read(audit)['observations']:
                if (item['dropout_p']!=(.1 if item['training'] else 0.)
                        or item['is_causal'] or not item['boolean_True_means_allowed']):
                    raise ValueError('Actual native .1 / paired zero dropout and causal masks')
                calls+=item['calls']
        if calls!=expected:raise ValueError('Every actual native and graph-cached attention call observed')
        dropout_calls+=calls
    numerical=read(root/'workers/diagnostic_single_rank0/RESULT.json')
    if (numerical['status']!='C4_ISOLATED_HARD_PATH_AND_SOLO_REFERENCE_PASS'
            or numerical['isolated_VJP_calls']!=5 or not numerical['all512_FSQ_exact']
            or not numerical['hard_forward_exact_IDs'] or not numerical['target_perturbation_invariant']):
        raise ValueError('Actual hard path, fixed FSQ, source isolation and isolated credit fixtures')
    for rank in (0,1):
        replay=read(root/'workers'/f'diagnostic_dual_rank{rank}/RESULT.json')
        if (replay['status']!='C4_TWO_RANK_NUMERICAL_REPLAY_AND_TIMING_PASS'
                or not replay['replicas_exact'] or replay['physical_optimizer_successes_this_rank']!=6):
            raise ValueError('Actual reference and six production/disposable events per rank')
        for row in replay['exact_production_replay']:
            if not all(v['equal'] for v in row['checks'].values()):raise ValueError('Actual exact checkpoint replay')
    demo=read(root/'C4_ACTION_TAPE_DEMO.json')
    if (demo['status']!='ACTUAL_SCRIPTED_LIVE_STEP_RESET_PATH_COMPLETE' or demo['requests']!=1
            or demo['new_frames']!=32 or demo['source_future_feedback'] or demo['human_play_test']):
        raise ValueError('Exactly one actual scripted live path, no human-play claim')
    # Independently recompute the additional warm/static guards, never
    # substitute the warm initial assignment for the old original bound.
    warm=summaries['initial'];margin=1/255
    guards=dict(ball=min(bounds['ball'],warm['ball']-margin),
        assignment_gain=max(bounds['assignment_gain'],warm['assignment_gain']+margin),
        background=min(bounds['background'],1.10*warm['background']),
        whole_image=min(bounds['whole_image'],1.10*warm['whole_image']))
    guard_checks={k:final[k]>=v if k=='assignment_gain' else final[k]<=v for k,v in guards.items()}
    if guards!=decision['prospective_guard_bounds'] or guard_checks!=decision['prospective_guard_results']:
        raise ValueError('Independent original/warm/static preservation formulas')
    result=dict(status='C4_INDEPENDENT_FULL_SAVED_OUTPUT_VERIFICATION_PASS',
        comparisons=comparisons,exact_pixel_scalar_max_abs_delta=max_pixel_delta,
        teacher_checks=teacher_checks,teacher_max_normalized_NLL_abs_delta=teacher_max_normalized_delta,
        complete_teacher_logits=True,ordinary_rows=len(ordinary),paired_rows=len(paired),
        original_membership=dict(arms=55,positive=31,null=8),global_updates=8192,draws=32768,
        paired_events=512,pair_occurrences=1024,auxiliary_arm_frame_occurrences=16804,
        primary_prediction=prediction,primary_action=action,native_A8_tier=decision['original_A8_tier'],
        prospective_guards=guard_checks,actual_attention_calls_verified=dropout_calls,
        original_counter_and_ordered_schedule_checks=True,checkpoint_tensor_deserializations=0,
        saved_change_rows_verified=3520,saved_common_prefix_rows_verified=78,
        Torch_imported=False,new_model_calls=0,new_optimizer_updates=0,
        source_scope='TRAIN_FEASIBILITY_ONLY',independent_experimental_replication=False,
        remaining_actual_visual_review='PENDING')
    write(output/'INDEPENDENT_SAVED_VERIFICATION.json',result)
    from .handoff import descriptions
    result['saved_handoff']=descriptions(resources,bridge,root,root/'saved_handoff',meter)
    return result

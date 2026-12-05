"""CAL-only readout and one disposable exact decoder-cost pilot after grant."""
from collections import defaultdict
from fractions import Fraction
import copy
import hashlib
import math
import tempfile
import time

from .stage1_preflight_common import ROOT,STUDY,read,fp,output,Meter
from .contracts import require,digest
from .representation_repair import FIT_FAMILIES,hierarchical_unit_weights,configure_decoder_only,assert_decoder_optimizer,assert_frozen_state,decoder_repair_loss


def load_fit(p,meter):
    import numpy as np
    support=read(STUDY/'FIT_SUPPORT.json');path=STUDY/'FIT_DATA.npz'
    meter.reserve('fit_cache_opens');meter.reserve('fit_cache_hash_passes');require(fp(path)==support['fit_cache'],'Clean FIT cache before')
    with np.load(path,allow_pickle=False) as z:
        result={}
        for k in ('native','real','codes','old_decoded','old_decoded_index','masks','centers'):
            meter.reserve('fit_cache_members');result[k]=z[k].copy();meter.reserve('fit_cache_bytes',result[k].nbytes)
    meter.reserve('fit_cache_hash_passes');require(fp(path)==support['fit_cache'],'Clean FIT cache after')
    owners=read(STUDY/'FIT_OWNERS.json')
    require(owners['no_DIAG_targets_or_labels'] is True,'Only sanitized FIT reaches trainer')
    require(len(result['real'])==len(owners['frames'])<=3396,'Sanitized canonical FIT extent')
    require(all(o['family_id'] in FIT_FAMILIES for r in owners['frames'] for o in r['owners']),'No DIAG owner enters trainer')
    return result,owners,support


def one_hot(codes):
    import numpy as np
    require(codes.ndim==2 and codes.shape[1]==16,'Framewise spatial16 probe input')
    return np.eye(64,dtype=np.float64)[codes].reshape(len(codes),1024)


def ridge_fit(x,y,w,alpha):
    import numpy as np
    mu=(x*w[:,None]).sum(0);center=(y*w[:,None]).sum(0)
    a=(x-mu)*np.sqrt(w[:,None]*len(x));b=(y-center)*np.sqrt(w[:,None]*len(x))
    coefficients=a.T@np.linalg.solve(a@a.T+alpha*np.eye(len(x)),b)
    return mu,center,coefficients


def readout(data,owners,p,meter):
    import numpy as np
    held=set(p['readout_holdout_parents']);train=[];test=[]
    held_pixels={r['frame_sha256'] for r in owners['frames'] if any(o['parent_id'] in held for o in r['owners'])}
    for r in owners['frames']:
        if not r['probe_position_valid']:continue
        # Full natural targets improve the repair fit, but do not invalidate
        # the probe's parent-held-out design through adjacent episode frames.
        if not any(o['stream'] in ('PAST_NATURAL','BRANCH') for o in r['owners']):continue
        (test if r['frame_sha256'] in held_pixels else train).append(r['index'])
    families={o['family_id'] for i in train for o in owners['frames'][i]['owners']}
    if len(train)<8 or len(test)<2 or families!=set(FIT_FAMILIES):
        return dict(status='READOUT_UNDERPOWERED',train_frames=len(train),held_frames=len(test),
                    reason='No new split or probe retry;weak/unavailable probe is not information-absence proof',fits=0)
    require(not set(train).intersection(test),'Parent-heldout readout')
    weight_rows=[dict(family_id=o['family_id'],parent_id=o['parent_id'],unit_id=str(i),target_id=owners['frames'][i]['frame_sha256']) for i in train for o in owners['frames'][i]['owners'] if o['stream'] in ('PAST_NATURAL','BRANCH')]
    weights=hierarchical_unit_weights(weight_rows)['unit_weights'];w=np.array([float(Fraction(weights[str(i)])) for i in train])
    x=one_hot(data['codes'][train]);y=data['centers'][train];xt=one_hot(data['codes'][test]);yt=data['centers'][test]
    meter.reserve('ridge_primary_fits');mu,center,coef=ridge_fit(x,y,w,p['readout_alpha']);prediction=(xt-mu)@coef+center
    perm=np.random.default_rng(p['seed']+1).permutation(len(train))
    meter.reserve('ridge_permuted_fits');pm,pc,pcoef=ridge_fit(x,y[perm],w,p['readout_alpha']);shuffled=(xt-pm)@pcoef+pc
    meter.reserve('no_input_prior_fits');prior=(y*w[:,None]).sum(0);prior_prediction=np.broadcast_to(prior,yt.shape)
    pixel_counts=defaultdict(int)
    for i in test:pixel_counts[owners['frames'][i]['frame_sha256']]+=1
    metric_weights=np.asarray([1/(len(pixel_counts)*pixel_counts[owners['frames'][i]['frame_sha256']]) for i in test])
    rows=[]
    for j,i in enumerate(test):
        rows.append(dict(index=i,frame_sha256=owners['frames'][i]['frame_sha256'],target=yt[j].tolist(),prediction=prediction[j].tolist(),
            permuted_prediction=shuffled[j].tolist(),prior_prediction=prior.tolist(),
            summary_weight=float(metric_weights[j]),error=float(np.linalg.norm(prediction[j]-yt[j])),permuted_error=float(np.linalg.norm(shuffled[j]-yt[j])),
            prior_error=float(np.linalg.norm(prior-yt[j]))))
    owner_index={o['owner_id']:r['index'] for r in owners['frames'] for o in r['owners']}
    history=[]
    for parent in sorted(held):
        rid,number=parent.rsplit(':p',1);ids=[owner_index.get(f'{rid}:p{number}:PAST_NATURAL:HISTORY:{h}') for h in range(-4,1)]
        if any(i is None or not owners['frames'][i]['probe_position_valid'] for i in ids):
            history.append(dict(parent_id=parent,status='HISTORY_UNEVALUABLE_AFTER_OWNERSHIP_AUDIT'));continue
        z=(one_hot(data['codes'][ids])-mu)@coef+center;truth=data['centers'][ids]
        velocity=z[-1]-z[-2];true_v=truth[-1]-truth[-2]
        sign=lambda a:np.where(a>.125,1,np.where(a<-.125,-1,0))
        history.append(dict(parent_id=parent,status='MEASURED_FRAMEWISE_READOUT_COMPOSED_OVER_PAST5',positions=z.tolist(),true_positions=truth.tolist(),
            position_error=float(np.linalg.norm(z[-1]-truth[-1])),velocity=velocity.tolist(),true_velocity=true_v.tolist(),
            velocity_error=float(np.linalg.norm(velocity-true_v)),direction_agreement=bool(np.array_equal(sign(velocity),sign(true_v))),
            four_prior_actions_used_as_features=False,not_a_trained_history_or_dynamics_model=True))
    positive_rows=[]
    test_set=set(test)
    for pair in owners['pairs']['positive']:
        a,b=pair['left'],pair['right']
        if a not in test_set or b not in test_set:continue
        pred=(one_hot(data['codes'][[a,b]])-mu)@coef+center;truth=data['centers'][[a,b]]
        positive_rows.append(dict(unit_id=pair['unit_id'],source_difference=(truth[0]-truth[1]).tolist(),
                                 predicted_difference=(pred[0]-pred[1]).tolist(),
                                 difference_error=float(np.linalg.norm((pred[0]-pred[1])-(truth[0]-truth[1])))))
    return dict(status='ONE_CAL_FRAME_READOUT_WITH_CONTROLS_COMPLETE',train_frames=len(train),held_frames=len(test),
        held_parent_ids=sorted(held),alpha=p['readout_alpha'],seed=p['seed'],fits=2,input='16spatial one-hot codes only;no label,ROI,family,parent,future or action as feature',
        rows=rows,held_past5_motion=history,held_positive_contrasts=positive_rows,
        summary_weights='Equal held RGB targets;code/native variants split each target mass;not a qualification macro',held_unique_RGB_targets=len(pixel_counts),
        no_input_prior='Identical training-weight mean under squared-error fitting',
        mean_error=float(np.dot(metric_weights,np.linalg.norm(prediction-yt,axis=1))),
        permuted_mean_error=float(np.dot(metric_weights,np.linalg.norm(shuffled-yt,axis=1))),prior_mean_error=float(np.dot(metric_weights,np.linalg.norm(prior_prediction-yt,axis=1))),
        token_ball_recoverability_not_proved_absent_by_weak_probe=True,DIAG_scoring=False)


def natural_baseline_indices(owners):
    """At most16 unique RGB targets per CAL family, fixed from source metadata."""
    import numpy as np
    result=[]
    for family in sorted(FIT_FAMILIES):
        choices=[];seen=set()
        rows=[r for r in owners['frames'] if any(o['family_id']==family and o['stream']=='NATURAL_EPISODE' for o in r['owners'])]
        for r in sorted(rows,key=lambda x:min((str(o['root_id']),o['step'],x['index']) for o in x['owners'] if o['family_id']==family and o['stream']=='NATURAL_EPISODE')):
            if r['frame_sha256'] in seen:continue
            if not any(o['family_id']==family and o['stream']=='NATURAL_EPISODE' for o in r['owners']):continue
            choices.append(r['index']);seen.add(r['frame_sha256'])
        require(choices,'A nonempty clean natural CAL baseline per family')
        result.extend(choices[int(i)] for i in np.linspace(0,len(choices)-1,min(16,len(choices)),dtype=int))
    require(0<len(result)<=32,'Bounded source-selected natural baseline')
    return result


def make_batch(data,owners,rng):
    """Fixed representative16-target maximum:8 reconstruction plus matched pairs.

    Each family supplies three natural and one branch reconstruction unit;
    source eligibility is fixed before candidate
    output. Paired terms draw one parent/unit per supported family. Canonical
    shared frames are rendered once and their declared incidence masses merged.
    """
    import numpy as np
    per_family=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
    complete=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
    for r in owners['frames']:
        i=r['index']
        for o in r['owners']:
            stream='NATURAL' if o['stream'] in ('NATURAL_EPISODE','PAST_NATURAL') else 'BRANCH'
            parent=(o['parent_id'].split(':p')[0]+':NATURAL_EPISODE') if stream=='NATURAL' else o['parent_id']
            per_family[o['family_id']][stream][parent].add(i)
            if all(data['masks'][i,k].any() for k in range(4)):complete[o['family_id']][stream][parent].add(i)
    rec=[]
    for family in sorted(FIT_FAMILIES):
        selected=set()
        for j,stream in enumerate(('NATURAL','NATURAL','NATURAL','BRANCH')):
            pool=complete[family][stream] if j in (0,3) else per_family[family][stream]
            choices=[parent for parent in sorted(pool) if any(owners['frames'][i]['frame_sha256'] not in selected for i in pool[parent])]
            require(choices,'No adaptive replacement of depleted reconstruction stratum')
            parent=choices[int(rng.integers(len(choices)))];targets=defaultdict(list)
            for i in sorted(pool[parent]):
                pixel=owners['frames'][i]['frame_sha256']
                if pixel not in selected:targets[pixel].append(i)
            pixels=sorted(targets);pixel=pixels[int(rng.integers(len(pixels)))];variants=targets[pixel]
            i=variants[int(rng.integers(len(variants)))];selected.add(pixel)
            rec.append(dict(family_id=family,parent_id=parent,unit_id=str(i),target_id=owners['frames'][i]['frame_sha256'],stream=stream))
    chosen={}
    for kind in ('positive','negative'):
        picked={}
        for family in sorted(FIT_FAMILIES):
            parents=defaultdict(list)
            for pair in owners['pairs'][kind]:
                for o in pair['owners']:
                    if o['family_id']==family:parents[o['parent_id']].append(pair)
            require(parents,'No missing paired family stratum')
            parent=sorted(parents)[int(rng.integers(len(parents)))];unique={r['unit_id']:r for r in parents[parent]};targets=defaultdict(list)
            for unit,pair in sorted(unique.items()):targets[pair.get('target_id',unit)].append(pair)
            target_ids=sorted(targets);variants=targets[target_ids[int(rng.integers(len(target_ids)))]]
            pair=variants[int(rng.integers(len(variants)))]
            q=picked.setdefault(pair['unit_id'],dict(pair=pair,owners=[]));q['owners'].append(dict(family_id=family,parent_id=parent,unit_id=pair['unit_id'],target_id=pair.get('target_id',pair['unit_id'])))
        chosen[kind]=picked
    indices=sorted({int(r['unit_id']) for r in rec}|{q['pair'][side] for picked in chosen.values() for q in picked.values() for side in ('left','right')})
    require(0<len(indices)<=16,'Fixed maximum16 representative targets')
    local={i:k for k,i in enumerate(indices)};weights={}
    for k,name in enumerate(('ball','player','opponent','background')):
        w=np.zeros(len(indices),np.float64)
        for stream,scale in (('NATURAL',.75),('BRANCH',.25)):
            valid=[r for r in rec if r['stream']==stream and data['masks'][int(r['unit_id']),k].any()]
            mass=hierarchical_unit_weights(valid)['unit_weights']
            for unit,value in mass.items():w[local[int(unit)]]+=scale*float(Fraction(value))
        weights[name]=w
    paired={}
    for kind,picked in chosen.items():
        units=sorted(picked);mass=hierarchical_unit_weights([o for u in units for o in picked[u]['owners']])['unit_weights']
        masks=np.zeros((len(units),4096),bool)
        for i,u in enumerate(units):masks[i,picked[u]['pair']['mask_flat']]=True
        paired[kind]=dict(left=[local[picked[u]['pair']['left']] for u in units],right=[local[picked[u]['pair']['right']] for u in units],
                          mask=masks.reshape(-1,64,64),weights=[float(Fraction(mass[u])) for u in units],unit_ids=units)
    families=[sorted({o['family_id'] for o in owners['frames'][i]['owners']}) for i in indices]
    # Shared targets across FIT families have merged loss mass. A source pair
    # never crosses families, even if a canonical image has several owners.
    return dict(indices=indices,reconstruction_rows=rec,reconstruction_weights=weights,paired=paired,family_ids=families,
                identity=digest(dict(indices=indices,rec=rec,positive=paired['positive']['unit_ids'],negative=paired['negative']['unit_ids'])))


def fitpilot(p,started):
    import numpy as np
    # Keep any lazily generated library helper inside this authorized job,
    # before Torch/optimizer imports; no global user cache is modified.
    temporary=STUDY/'runtime_tmp';temporary.mkdir(exist_ok=False);tempfile.tempdir=str(temporary)
    meter=Meter(p,'fitpilot',started)
    support=read(STUDY/'FIT_SUPPORT.json')
    if support['status']!='FIT_ROUTE_DEFENSIBLE_WITH_EXPLICIT_UNCERTAINTY':
        output(STUDY/'READOUT_RESULT.json',dict(status='NOT_RUN_SOURCE_OR_FIT_INSUFFICIENT'))
        output(STUDY/'PILOT_RESULT.json',dict(status='NOT_RUN_SOURCE_OR_FIT_INSUFFICIENT',actual_optimizer_calls=0,retained_codec_updates=0,counts=dict(meter.counts)))
        return
    data,owners,support=load_fit(p,meter)
    result=readout(data,owners,p,meter);output(STUDY/'READOUT_RESULT.json',result)
    import torch
    from pollux.phase3 import load_config,load_model,codec_hash
    from pollux.continuous import rng_state,restore_rng,state_hash
    from pollux.checkpoint import cpu_tree,assert_equal
    import random
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_available() and not torch.cuda.is_initialized(),'No GPU context')
    random.seed(p['seed']);np.random.seed(p['seed']);torch.manual_seed(p['seed'])
    meter.reserve('D1_checkpoint_loads');meter.reserve('D1_hash_passes')
    model=load_model(ROOT/p['D1_path'],load_config(ROOT/'configs/phase3_main_tf.json'),device='cpu')
    require(codec_hash(model)==p['D1_codec_state_sha'],'Original D1 codec state')
    original=cpu_tree(model.state_dict());initial_random=cpu_tree(rng_state())
    ownership=configure_decoder_only(model);params=[v for n,v in model.named_parameters() if n.startswith('decoder.')]
    opt=torch.optim.Adam(params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
    assert_decoder_optimizer(model,opt);require(not opt.state,'Fresh disposable optimizer')
    rng=np.random.default_rng(p['seed']);initial_sampler=copy.deepcopy(rng.bit_generator.state)
    exposure=[];timings=[];actual=[0]
    opt.register_step_post_hook(lambda *unused:actual.__setitem__(0,actual[0]+1))
    def decode(indices,grad):
        meter.reserve('decoder_forward_calls');meter.reserve('decode_frames',len(indices));tokens=torch.from_numpy(data['codes'][indices].copy()).long()
        if grad:return model.decode(tokens)
        with torch.no_grad():return model.decode(tokens)
    parity_indices=np.flatnonzero(data['old_decoded_index']>=0)[:16].tolist();require(parity_indices,'Known cached D1 parity observations')
    a=decode(parity_indices,False);reference=torch.from_numpy(data['old_decoded'][data['old_decoded_index'][parity_indices]].copy())
    torch.testing.assert_close(a,reference,rtol=1e-5,atol=2e-6)
    parity=float((a-reference).abs().max());assert_frozen_state(original,model.state_dict())
    def step(logical,component_gradients=False):
        meter.check();t=time.perf_counter();batch=make_batch(data,owners,rng);ids=batch['indices'];opt.zero_grad(set_to_none=True)
        prediction=decode(ids,True);target=torch.from_numpy(data['real'][ids].copy()).float()/255
        masks={name:torch.from_numpy(data['masks'][ids,i].copy()) for i,name in enumerate(('ball','player','opponent','background'))}
        paired={}
        for name,q in batch['paired'].items():paired[name]={**q,'mask':torch.from_numpy(q['mask'].copy())}
        loss,parts=decoder_repair_loss(prediction,target,masks,batch['reconstruction_weights'],paired['positive'],paired['negative'],family_ids=batch['family_ids'])
        contributions={}
        if component_gradients:
            for name,coefficient in (('Lrec',.5),('Lpos',.25),('Lneg',.25)):
                meter.reserve('extra_component_backward_calls')
                grads=torch.autograd.grad(coefficient*parts[name],params,retain_graph=True,allow_unused=True)
                contributions[name]=float(torch.sqrt(sum((g.detach().square().sum() for g in grads if g is not None),prediction.new_zeros(()))))
        meter.reserve('loss_backward_calls');loss.backward()
        require(all(v.grad is None or torch.isfinite(v.grad).all() for v in params),'Finite decoder gradients')
        norm=float(torch.nn.utils.clip_grad_norm_(params,10.));require(math.isfinite(norm) and norm>0,'Actual nonzero decoder gradient')
        assert_decoder_optimizer(model,opt);meter.reserve('disposable_optimizer_calls');opt.step();assert_frozen_state(original,model.state_dict())
        seconds=time.perf_counter()-t
        row=dict(actual_call=actual[0],logical_step=logical,batch_identity=batch['identity'],frame_indices=ids,
            reconstruction_ownership=batch['reconstruction_rows'],positive_units=batch['paired']['positive']['unit_ids'],negative_units=batch['paired']['negative']['unit_ids'],
            losses={k:float(v.detach()) for k,v in parts.items()},gradient_norm_before_clip=norm,component_gradient_norms=contributions,seconds=seconds)
        exposure.append(row);timings.append(seconds);return row
    for logical in range(1,7):step(logical,component_gradients=logical==3)
    snapshot=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(opt.state_dict()),random=cpu_tree(rng_state()),sampler=copy.deepcopy(rng.bit_generator.state))
    # The actual checkpoint is transient/delete-on-close, never a retained
    # codec candidate. Actual8 optimizer calls include the replay of step7.
    with tempfile.TemporaryFile(dir=STUDY,prefix='pilot_restore_',suffix='.tmp') as f:
        t=time.perf_counter();torch.save(snapshot,f);checkpoint_bytes=f.tell();save_seconds=time.perf_counter()-t
        seven=step(7);expected=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(opt.state_dict()),random=cpu_tree(rng_state()),sampler=copy.deepcopy(rng.bit_generator.state))
        f.seek(0);meter.reserve('temporary_checkpoint_restores');t=time.perf_counter();saved=torch.load(f,map_location='cpu',weights_only=True);load_seconds=time.perf_counter()-t
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);restore_rng(saved['random']);rng.bit_generator.state=saved['sampler']
        replay=step(7)
        require(seven['batch_identity']==replay['batch_identity'],'Exact resumed sampler order')
        assert_equal(cpu_tree(model.state_dict()),expected['model']);assert_equal(cpu_tree(opt.state_dict()),expected['optimizer']);assert_equal(cpu_tree(rng_state()),expected['random'])
        require(rng.bit_generator.state==expected['sampler'],'Sampler restored/replayed exactly')
    require(actual[0]==p['pilot_optimizer_calls']==8,'Actual disposable call count includes replay')
    after_pilot=state_hash({n:v for n,v in model.state_dict().items() if n.startswith('decoder.')})
    require(after_pilot!=state_hash({n:v for n,v in original.items() if n.startswith('decoder.')}),'Pilot made real disposable decoder weight changes')
    # Reset everything to accepted D1 and a genuinely empty optimizer. Nothing
    # from this disposable path is accepted as a retained repair initialization.
    model.load_state_dict(original);model.eval();opt.state.clear();opt.zero_grad(set_to_none=True);restore_rng(initial_random);rng.bit_generator.state=initial_sampler
    assert_equal(cpu_tree(model.state_dict()),original);assert_equal(cpu_tree(rng_state()),initial_random);require(not opt.state,'Optimizer moments fully discarded')
    require(codec_hash(model)==p['D1_codec_state_sha'] and rng.bit_generator.state==initial_sampler,'Original codec and data order reset')
    # These two cost/guard batches use ORIGINAL D1 after reset. Their targets
    # were selected by source chronology, never from disposable output quality.
    baseline_ids=natural_baseline_indices(owners);evaluation=[];baseline=[]
    for start in range(0,len(baseline_ids),16):
        ids=baseline_ids[start:start+16];t=time.perf_counter();decoded=decode(ids,False)
        baseline.append(decoded.detach().cpu().numpy().copy());evaluation.append(dict(frames=len(ids),seconds=time.perf_counter()-t))
    baseline=np.concatenate(baseline)
    from .stage1_audit import quality_baseline
    baseline_payload={k:data[k][baseline_ids] for k in ('native','real','masks')}
    baseline_payload.update(old_decoded=baseline,old_decoded_index=np.arange(len(baseline_ids)))
    natural_guards=quality_baseline([owners['frames'][i] for i in baseline_ids],baseline_payload)
    with (STUDY/'CAL_NATURAL_BASELINE32.npz').open('xb') as f:np.savez_compressed(f,indices=np.asarray(baseline_ids,np.int64),decoded=baseline)
    output(STUDY/'CAL_NATURAL_GUARDS.json',dict(status='ORIGINAL_D1_SOURCE_SELECTED_NATURAL_CAL_GUARDS',
        frame_indices=baseline_ids,selection='Up to16 unique RGB per family,chronologically uniform,source metadata only',
        margins=natural_guards,baseline=fp(STUDY/'CAL_NATURAL_BASELINE32.npz'),candidate_used=False))
    assert_equal(cpu_tree(model.state_dict()),original);assert_equal(cpu_tree(rng_state()),initial_random)
    meter.reserve('D1_hash_passes');require(fp(ROOT/p['D1_path'])['sha256']==p['D1_sha256'],'Original checkpoint unchanged')
    require(not torch.cuda.is_initialized(),'GPU never initialized')
    output(STUDY/'PILOT_RESULT.json',dict(status='GENUINE_DISPOSABLE_PILOT_AND_EXACT_RESET_COMPLETE',
        actual_optimizer_calls=actual[0],logical_disposable_endpoint=7,replayed_updates=1,retained_codec_updates=0,
        decoder_ownership=ownership,step0_decode_parity_max_difference=parity,exposures=exposure,
        steady_update_seconds=timings[2:6],median_steady_seconds=float(np.median(timings[2:6])),
        checkpoint_bytes=checkpoint_bytes,checkpoint_save_seconds=save_seconds,checkpoint_restore_seconds=load_seconds,
        decoder_evaluation_batches=evaluation,evaluation_weights='ORIGINAL_D1_AFTER_FULL_RESET',natural_CAL_guard_frames=len(baseline_ids),pilot_decoder_state_sha=after_pilot,
        reset_codec_state_sha=codec_hash(model),full_model_reset=True,optimizer_empty=True,RNG_and_sampler_reset=True,
        temporary_pilot_checkpoint_retained=False,counts=dict(meter.counts),peak_memory=meter.peak,
        TF_encoder_GPU_reserved_DEV_FINAL_calls=0))

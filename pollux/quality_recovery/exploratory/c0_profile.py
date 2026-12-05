"""Exactly five disposable Transformer updates and fixed inference cost requests."""
import time

from . import c0_common as c
from .c0_contracts import ExactSampler,require,digest,reprime_history
from .c0_data import load_prepared


def parameter_count(config):
    d=config['transformer_embed_dim'];layers=config['transformer_layers'];v=config['vocab_size'];a=6
    return (v+a+850)*d+layers*(12*d*d+13*d)+2*d+(d+1)*(v+3+2)


def make_model(p,meter):
    import torch
    from pollux.phase3 import Phase3Model,codec_hash
    from pollux.checkpoint import assert_equal,cpu_tree
    meter.reserve('D1_hash_passes');require(c.fp(c.ROOT/p['D1_path'])==p['input_identities'][p['D1_path']],'Original D1 before load')
    meter.reserve('D1_loads');saved=torch.load(c.ROOT/p['D1_path'],map_location='cpu',weights_only=True)
    require(saved['progress']=={'discrete_ae':768,'prior_continuous_ae':768,'transformer':0},'Original D1/768 only')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(p['seed']);model=Phase3Model(p['model'])
    old={name:value for name,value in saved['model'].items() if not name.startswith('transformer.')}
    current=model.state_dict();require(set(old)=={name for name in current if not name.startswith('transformer.')},'Same original codec schema')
    current.update(old);model.load_state_dict(current,strict=True)
    assert_equal(cpu_tree({name:value for name,value in model.state_dict().items() if not name.startswith('transformer.')}),old)
    require(codec_hash(model)==p['D1_codec_sha'],'Exact original frozen codec; failed repaired decoder never loaded')
    require(sum(x.numel() for x in model.transformer.parameters())==parameter_count(p['model'])==p['transformer_parameters'],'Costed single architecture')
    model.assert_frozen_mode();return model


def torch_batch(data,rows,ids):
    import torch
    a=data.batch(rows,ids)
    return {k:torch.from_numpy(v.copy()).long() if k in ('tokens','actions') else torch.from_numpy(v.copy()) for k,v in a.items()}


def normalized_event_weights(mask,valid,lam=1.):
    """Inherited per-frame mass-preserving GT-CER weights, not additive CE."""
    import torch
    require(lam in (0.,1.),'Only inherited lambda1 or identity parity lambda0')
    valid=valid[:,:,None].expand_as(mask).bool();r=1.+lam*mask.detach().to(torch.float32)
    k=valid.sum(-1,keepdim=True);den=(r*valid).sum(-1,keepdim=True).clamp_min(1.)
    return torch.where(valid,k*r/den,torch.zeros_like(r))


def causal_checks(model,batch,meter):
    import torch
    model.eval()
    def forward(z,a):meter.reserve('full_transformer_forwards');return model.transformer(z,a)
    with torch.no_grad():
        base=forward(batch['tokens'],batch['actions']);z=batch['tokens'].clone();z[:,1,0]=(z[:,1,0]+1)%64
        target_change=forward(z,batch['actions']);a=batch['actions'].clone();a[:,-1]=(a[:,-1]+1)%6
        late_action=forward(batch['tokens'],a);a=batch['actions'].clone();a[:,0]=(a[:,0]+1)%6;current_action=forward(batch['tokens'],a)
    for got in (target_change,late_action):
        for original,new in zip(base,got):require(torch.allclose(original[:,0,0] if original.ndim==4 else original[:,0],new[:,0,0] if new.ndim==4 else new[:,0],atol=2e-6,rtol=0),'No target/later-action leakage into first target or reward/end head')
    change=float((base[0][:,0,0]-current_action[0][:,0,0]).abs().max())
    require(change>1e-8,'Current action visible before first target')
    return dict(target_token_cannot_change_own_first_logit=True,later_action_cannot_change_earlier_logits=True,
                current_action_logit_difference=change,reward_and_end_heads_checked=True,
                full_native_twenty_transition_supervision_unchanged=True)


def token_rollout(model,history,past_actions,future_actions,meter):
    """Cached original-D1 token input, no encoding/true-future or label input."""
    import torch
    require(history.shape==(1,5,16) and past_actions.shape==(1,4) and future_actions.shape[0]==1,'Five genuine cached observations/four history actions')
    horizon=future_actions.shape[1];require(horizon in (4,8,16,32),'Frozen profile horizons')
    require(history.dtype==past_actions.dtype==future_actions.dtype==torch.long,'Native integer token/action inputs')
    meter.reserve('generation_requests');cache=model.transformer.init_cache(1,model.device,max_len=356)
    generated=[];actions=list(past_actions.unbind(1));images=[];traces=[];primes=[];end_predictions=[];rewards=[]
    original=model.transformer._forward_positions
    def positions(*a,**kw):meter.reserve('transformer_position_forwards');return original(*a,**kw)
    model.transformer._forward_positions=positions
    try:
        with torch.inference_mode():
            meter.reserve('cache_primes');pos=model.transformer.prime_cache(history,past_actions,cache,start_pos=0)
            require(pos==84,'Initial action at84,target85..100');primes.append(dict(h=1,frames=5,origin='OBSERVED_PAST_ONLY',position=pos))
            for h in range(1,horizon+1):
                meter.check()
                if pos+17>356:
                    grids,prior=reprime_history(list(history.unbind(1)),generated,actions)
                    cache.reset();meter.reserve('cache_primes')
                    pos=model.transformer.prime_cache(torch.stack(grids,1),torch.stack(prior,1) if prior else None,cache,start_pos=0)
                    first=h-len(grids);require(first>=1,'No originally observed or true future frame in re-prime')
                    primes.append(dict(h=h,frames=len(grids),relative_frame_ids=list(range(first,h)),origin='GENERATED_ONLY',position=pos))
                before=pos;action=future_actions[:,h-1]
                logits,grid,hidden,pos=model.transformer.generate_frame_cached(action,cache,start_pos=pos,sample=False,temperature=1.)
                require(pos==before+17 and pos<=356,'Native cache cursor and trained capacity')
                meter.reserve('generated_frames');meter.reserve('decoder_forwards');image=model.decode(grid)
                generated.append(grid);actions.append(action);images.append(image.cpu());rewards.append(model.transformer.reward_head(hidden).cpu())
                end_predictions.append(model.transformer.termination_head(hidden).cpu())
                traces.append(dict(h=h,position_before=before,position_after=pos,target_code_access=False,
                                   predicted_end_does_not_delete_frames=True))
    finally:model.transformer._forward_positions=original
    return dict(tokens=torch.stack(generated,1).cpu().numpy(),frames=torch.stack(images,1).numpy(),
                reward_logits=torch.stack(rewards,1).numpy(),end_logits=torch.stack(end_predictions,1).numpy(),
                cache_primes=primes,trace=traces,reprime_count=len(primes)-1,encoder_forwards=0,
                timing_scope='Cached-input Transformer plus original-D1 pixels;raw RGB tokenization excluded')


def fitpilot(p,started):
    import tempfile
    tmp=c.STUDY/'pilot_tmp';tmp.mkdir();tempfile.tempdir=str(tmp)
    import torch
    from pollux.phase3 import new_optimizer,losses,codec_hash,tf_hash
    from pollux.checkpoint import cpu_tree,assert_equal
    from pollux.continuous import rng_state,restore_rng,state_hash
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_available() and not torch.cuda.is_initialized(),'CPU-only actual pilot')
    meter=c.Meter(p,'fitpilot',started);support=c.read(c.STUDY/'EXPOSURE_RESULT.json')
    if support['status']!='NONZERO_SOURCE_OWNED_ACTION_SUPERVISION_FEASIBLE':
        c.output(c.STUDY/'PROFILE_RESULT.json',dict(status='NOT_RUN_ACTION_SUPPORT_INSUFFICIENT',actual_optimizer_calls=0,retained_updates=0,counts=dict(meter.counts)));return
    data=load_prepared(p,meter);index=c.read_input(p['index_path'],p,meter);rows=index['rows'];sampler=ExactSampler(rows,p['seed'])
    model=make_model(p,meter);cfg=dict(optimizer=p['optimizer']);opt=new_optimizer(model,cfg)
    torch.manual_seed(p['seed']);initial=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(opt.state_dict()),rng=cpu_tree(rng_state()),sampler=sampler.state())
    initial_hash=state_hash(model.state_dict());initial_tf=tf_hash(model);initial_codec=codec_hash(model)
    meter.reserve('checkpoint_saves');save_start=time.perf_counter();torch.save(dict(**initial,model_config=p['model'],updates=0,protocol_sha=p['protocol_sha']),c.STUDY/'C0_INITIAL.pt');save_seconds=time.perf_counter()-save_start
    meter.reserve('checkpoint_hash_passes');initial_file=c.fp(c.STUDY/'C0_INITIAL.pt')
    first_ids=support['pilot_signal_batch'];require(len(first_ids)==p['batch_size'],'Fixed source-owned signal pilot batch')
    first=torch_batch(data,rows,first_ids);causal=causal_checks(model,first,meter)
    # Causal inspection is eval-only; reset stochastic state before the pilot.
    restore_rng(initial['rng']);records=[];actual=[0]
    opt.register_step_post_hook(lambda *unused:actual.__setitem__(0,actual[0]+1))
    params=list(model.transformer.parameters())
    for step in range(1,6):
        meter.check();at=time.perf_counter();ids=first_ids if step==1 else sampler.draw(p['batch_size'])
        if step>1:meter.reserve('sampler_draws',len(ids))
        batch=torch_batch(data,rows,ids);model.train();model.assert_frozen_mode();opt.zero_grad(set_to_none=True)
        meter.reserve('full_transformer_forwards');loss,parts=losses(model,batch,cfg)
        require(torch.isfinite(loss),'Finite native objective')
        event=torch.zeros_like(parts['valid'][:,:,None].expand(-1,-1,16))
        for bi,wi in enumerate(ids):
            for t,k in support['direct_event_targets_by_window'].get(str(wi),[]):event[bi,t,k]=True
        event &=parts['valid'][:,:,None];event_count=int(event.sum());event_norm=None;factor_norm=None
        contribution=(parts['token_CE']*event).sum()/parts['valid_tokens']
        if step==1:
            require(event_count>0,'Actual native CE has event-owned targets in the permitted signal batch')
            meter.reserve('event_component_backwards')
            gradients=torch.autograd.grad(contribution,params,retain_graph=True,allow_unused=True)
            event_norm=float(torch.sqrt(sum((g.square().sum() for g in gradients if g is not None),loss.new_zeros(()))))
            require(event_norm>0 and math_isfinite(event_norm),'Nonzero finite source-event contribution;not causal ball evidence')
            weights=normalized_event_weights(event,parts['valid'],1.)
            weighted_token=(parts['token_CE']*weights).sum()/parts['valid_tokens']
            meter.reserve('factor_component_backwards')
            gradients=torch.autograd.grad(weighted_token-parts['token_NLL'],params,retain_graph=True,allow_unused=True)
            factor_norm=float(torch.sqrt(sum((g.square().sum() for g in gradients if g is not None),loss.new_zeros(()))))
            require(math_isfinite(factor_norm),'Finite actual inherited-factor gradient difference; no weighted update')
        meter.reserve('loss_backwards');loss.backward()
        require(all(x.grad is not None and torch.isfinite(x.grad).all() for x in params),'Finite actual Transformer gradients')
        norm=float(torch.nn.utils.clip_grad_norm_(params,10,error_if_nonfinite=True));require(norm>0,'Real native gradient')
        meter.reserve('disposable_optimizer_calls');opt.step();model.assert_frozen_mode()
        require(codec_hash(model)==initial_codec,'No frozen codec parameter or buffer change')
        records.append(dict(actual_call=actual[0],update=step,seconds=time.perf_counter()-at,window_ids=ids,
            loss=float(loss.detach()),token_NLL=float(parts['token_NLL'].detach()),reward_CE=float(parts['reward_CE'].detach()),
            termination_CE=float(parts['termination_CE'].detach()),native_valid_tokens=int(parts['valid_tokens']),
            native_valid_transitions=int(parts['valid_transitions']),event_valid_tokens=event_count,
            event_native_CE_contribution=float(contribution.detach()),event_gradient_norm=event_norm,
            optional_factor_gradient_delta_norm=factor_norm,gradient_norm=norm,
            fixed_signal_batch_only=step==1))
    require(actual[0]==5 and all(int(s['step'].item())==5 for s in opt.state.values()),'Exactly five actual disposable AdamW calls')
    changed_tf=tf_hash(model);require(changed_tf!=initial_tf,'Actual temporary Transformer weights changed')
    meter.reserve('checkpoint_loads');load_start=time.perf_counter();saved=torch.load(c.STUDY/'C0_INITIAL.pt',map_location='cpu',weights_only=True);load_seconds=time.perf_counter()-load_start
    model.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);sampler.restore(saved['sampler']);opt.zero_grad(set_to_none=True)
    assert_equal(cpu_tree(model.state_dict()),initial['model']);assert_equal(cpu_tree(opt.state_dict()),initial['optimizer']);assert_equal(cpu_tree(rng_state()),initial['rng'])
    require(sampler.state()==initial['sampler'] and not opt.state and tf_hash(model)==initial_tf and codec_hash(model)==initial_codec,'Exact original/scratch model optimizer RNG and sampler rollback')
    meter.reserve('checkpoint_saves');torch.save(dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(opt.state_dict()),rng=cpu_tree(rng_state()),sampler=sampler.state()),c.STUDY/'POST_RESET_STATE.pt')
    meter.reserve('checkpoint_hash_passes');reset_file=c.fp(c.STUDY/'POST_RESET_STATE.pt')
    check_draws=sampler.draw(8);meter.reserve('sampler_draws',8)
    expected=c.read(c.STUDY/'FROZEN_SAMPLER_SCHEDULE.json')['indices'][:8];require(check_draws==expected,'Same precommitted next retained draws after reset');sampler.restore(initial['sampler'])
    model.eval().requires_grad_(False);timings=[]
    context=p['parents'][0];rid=context['root_id'];parent=context['parent'];history=torch.from_numpy(data.arrays['past__codes'][context['cache_row']].copy()).long()[None]
    actions=torch.tensor(context['past4_actions'],dtype=torch.long)[None];future=data.arm(rid,parent,'UP')['actions']
    require(len(future)>=32,'One fixed cache has all H32 external actions')
    for n,h in enumerate((8,4,8,16,32)):
        at=time.perf_counter();result=token_rollout(model,history,actions,torch.from_numpy(future[:h].copy()).long()[None],meter);seconds=time.perf_counter()-at
        file=c.STUDY/f'cost_request_{n}_h{h}.npz';identity=c.save_arrays(file,{k:result[k] for k in ('tokens','frames','reward_logits','end_logits')},meter)
        timings.append(dict(h=h,warmup=n==0,seconds=seconds,output=identity,cache_primes=result['cache_primes'],reprime_count=result['reprime_count'],
                            timing_scope=result['timing_scope'],generated_frames=h,generated_tokens=16*h))
    require(state_hash(model.state_dict())==initial_hash,'No pilot-trained initialization or inference-time mutation retained')
    meter.reserve('checkpoint_hash_passes');require(c.fp(c.STUDY/'C0_INITIAL.pt')==initial_file,'Fixed initialization checkpoint unchanged')
    meter.reserve('D1_hash_passes');require(c.fp(c.ROOT/p['D1_path'])==p['input_identities'][p['D1_path']],'Original D1 file unchanged')
    c.output(c.STUDY/'PROFILE_RESULT.json',dict(status='FIVE_GENUINE_DISPOSABLE_UPDATES_EXACT_RESET_AND_INFERENCE_COST_COMPLETE',
        actual_optimizer_calls=actual[0],retained_updates=0,initial_checkpoint=initial_file,initial_full_state_sha=initial_hash,
        post_reset_state=reset_file,
        initial_Transformer_sha=initial_tf,discarded_temporary_Transformer_sha=changed_tf,original_codec_sha=initial_codec,
        checkpoint_save_seconds=save_seconds,checkpoint_load_seconds=load_seconds,optimizer_empty_after_reset=not opt.state,
        model_optimizer_RNG_sampler_restored=True,causal_checks=causal,updates=records,steady_update_seconds=[r['seconds'] for r in records[2:]],
        inference_requests=timings,counts=dict(meter.counts),peak_memory=meter.peak,private_source_reads=0,DEV_FINAL_GPU_or_encoder_forwards=0))


def math_isfinite(value):
    import math
    return math.isfinite(value)

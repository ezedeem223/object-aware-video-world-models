"""Native-CE C0, successful-step trace and one prospectively scheduled restore."""
from collections import Counter
import csv
import json
import os
import time

from . import c0_main_common as c
from .c0_contracts import ExactSampler,require,digest
from .c0_profile import torch_batch


def run(p,started,stage):
    c.setup(stage);c.configure_torch()
    import torch
    from pollux.phase3 import new_optimizer,losses,codec_hash,tf_hash
    from pollux.checkpoint import cpu_tree,assert_equal
    from pollux.continuous import rng_state,restore_rng,state_hash
    meter=c.Meter(p,stage,started);data=c.load_tokens(p,meter)
    index=c.read_input(p['index_path'],p,meter);rows=index['rows']
    schedule=c.read_input(p['schedule_path'],p,meter)['indices'];require(digest(schedule)==p['schedule_sha'],'Exact precommitted draw order')
    sampler=ExactSampler(rows,p['seed']);cfg=dict(optimizer=p['optimizer'])
    if stage=='train_first':
        require(c.read(c.STUDY/'REFERENCE_READY.json')['status']=='SOURCE_REFERENCES_FROZEN_BEFORE_C0','Source-only evaluation registry before any update')
        saved=c.read_checkpoint(c.ROOT/p['initial_path'],p['initial_identity'],meter)
        require(saved['updates']==0 and not saved['optimizer']['state'],'Original fully reset initialization, no pilot trajectory')
        first=1;last=p['checkpoint_update'];source=0
        cumulative=dict(successful_draws=0,native_valid_tokens=0,direct_event_token_occurrences=0,units={},windows={})
    else:
        prior=c.read(c.STUDY/'C0_HALF_RECEIPT.json');saved=c.read_checkpoint(c.STUDY/'C0_HALF.pt',prior['identity'],meter)
        require(saved['updates']==p['checkpoint_update'] and saved['protocol_sha']==p['protocol_sha'],'Only scheduled exact half restore')
        first=p['checkpoint_update']+1;last=p['target_updates'];source=p['checkpoint_update'];cumulative=saved['exposure']
    model=c.build_model(p,saved);opt=new_optimizer(model,cfg);opt.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng']);sampler.restore(saved['sampler'])
    assert_equal(cpu_tree(model.state_dict()),saved['model']);assert_equal(cpu_tree(opt.state_dict()),saved['optimizer'])
    assert_equal(cpu_tree(rng_state()),saved['rng']);require(sampler.state()==saved['sampler'],'Actual optimizer/RNG/sampler exact restore')
    if source:require(all(int(s['step'].item())==source for s in opt.state.values()),'Adam counters restored at half')
    else:require(not opt.state,'Zero-step Adam before first retained update')
    restore_identity=None
    if source:
        meter.reserve('checkpoint_saves');path=c.STUDY/'C0_RESTORED_STATE.pt'
        torch.save(dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(opt.state_dict()),rng=cpu_tree(rng_state()),sampler=sampler.state(),updates=source),path)
        meter.reserve('checkpoint_hash_passes');restore_identity=c.fp(path)
    c.output(c.STUDY/(stage+'_START_PROOF.json'),dict(status='EXACT_MODEL_OPTIMIZER_RNG_SAMPLER_READY',update=source,model_sha=state_hash(model.state_dict()),
        optimizer_empty=not opt.state,initial_checkpoint=p['initial_identity'],actual_restore_snapshot=restore_identity,C0_native_CE_unchanged=True))
    codec=codec_hash(model);params=list(model.transformer.parameters());actual=[0]
    opt.register_step_post_hook(lambda *unused:actual.__setitem__(0,actual[0]+1))
    units=Counter(cumulative['units']);windows=Counter({int(k):v for k,v in cumulative['windows'].items()})
    by_window={int(k):v for k,v in p['direct_event_targets_by_window'].items()}
    memberships={int(k):v for k,v in p['event_units_by_window'].items()}
    trace=c.STUDY/(stage+'_TRACE.csv');start=time.perf_counter()
    fields=['update','actual_stage_optimizer_calls','seconds','window_ids','native_valid_tokens','native_valid_transitions','direct_event_tokens',
            'loss','token_NLL','reward_CE','termination_CE','gradient_norm','codec_unchanged']
    with trace.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();f.flush()
        for step in range(first,last+1):
            meter.check();tick=time.perf_counter();ids=sampler.draw(p['batch_size']);meter.reserve('sampler_draws',len(ids))
            require(ids==schedule[(step-1)*p['batch_size']:step*p['batch_size']],'No skipped draw, oversampling or seed substitution')
            batch=torch_batch(data,rows,ids);model.train();model.assert_frozen_mode();opt.zero_grad(set_to_none=True)
            meter.reserve('full_transformer_forwards');loss,parts=losses(model,batch,cfg)
            require(torch.isfinite(loss),'Nonfinite C0 loss aborts; no free skip or retry')
            event_count=0
            for bi,wi in enumerate(ids):
                event_count+=sum(bool(parts['valid'][bi,t]) for t,k in by_window.get(wi,()))
            meter.reserve('loss_backwards');loss.backward()
            require(all(x.grad is not None and torch.isfinite(x.grad).all() for x in params),'Finite native Transformer-only gradients')
            norm=float(torch.nn.utils.clip_grad_norm_(params,10,error_if_nonfinite=True));require(norm>0,'Nonzero actual native gradient')
            meter.reserve('retained_optimizer_calls');opt.step();model.assert_frozen_mode()
            require(all(torch.isfinite(x).all() for x in params),'Finite retained weights')
            require(codec_hash(model)==codec,'Frozen encoder/dictionary/decoder/buffers unchanged')
            require(actual[0]==step-source,'Actual successful optimizer counter')
            tokens=int(parts['valid_tokens']);transitions=int(parts['valid_transitions'])
            require(tokens==16*transitions,'Native CE denominator and first four transitions')
            cumulative['successful_draws']+=len(ids);cumulative['native_valid_tokens']+=tokens;cumulative['direct_event_token_occurrences']+=event_count
            windows.update(ids)
            for wi in ids:units.update(memberships.get(wi,()))
            writer.writerow(dict(update=step,actual_stage_optimizer_calls=actual[0],seconds=time.perf_counter()-tick,window_ids=json.dumps(ids,separators=(',',':')),
                native_valid_tokens=tokens,native_valid_transitions=transitions,direct_event_tokens=event_count,
                loss=float(loss.detach()),token_NLL=float(parts['token_NLL'].detach()),reward_CE=float(parts['reward_CE'].detach()),
                termination_CE=float(parts['termination_CE'].detach()),gradient_norm=norm,codec_unchanged=True));f.flush()
            if step%128==0:os.fsync(f.fileno())
        os.fsync(f.fileno())
    require(actual[0]==last-source and all(int(s['step'].item())==last for s in opt.state.values()),'Every parameter at exact successful endpoint')
    cumulative['units']=dict(units);cumulative['windows']={str(k):v for k,v in sorted(windows.items())}
    name='C0_HALF' if stage=='train_first' else 'C0_FINAL';path=c.STUDY/(name+'.pt')
    saved=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(opt.state_dict()),rng=cpu_tree(rng_state()),sampler=sampler.state(),
        exposure=cumulative,updates=last,protocol_sha=p['protocol_sha'],model_config=p['model'],D1_codec_sha=codec,
        C0_native_CE_unchanged=True,C1_optimizer_calls=0)
    meter.reserve('checkpoint_saves');torch.save(saved,path);meter.reserve('checkpoint_hash_passes');identity=c.fp(path)
    require(tf_hash(model)!=p['initial_Transformer_sha'],'Retained Transformer genuinely changed')
    c.output(c.STUDY/(name+'_RECEIPT.json'),dict(identity=identity,updates=last,actual_stage_optimizer_calls=actual[0],
        successful_draws=cumulative['successful_draws'],native_valid_tokens=cumulative['native_valid_tokens'],direct_event_token_occurrences=cumulative['direct_event_token_occurrences'],
        model_sha=state_hash(model.state_dict()),Transformer_sha=tf_hash(model),codec_sha=codec,stage_seconds=time.perf_counter()-start,
        counts=dict(meter.counts),peak_memory=meter.peak,scheduled_restore_only=True,first_update=first,last_update=last))

"""One bounded affected-contract reference; never a retained quality probe.

All calls require the fresh main authority in the external worker. The h16
source pair is chosen by source shape before execution and duplicated on the
two diagnostic ranks only. The 512-event retained schedule is not modified.
Five isolated VJPs, two solo optimizer operations and twelve physical DDP
optimizer operations are explicit, not uncounted scalar checks.
"""
import copy
import json
import time
from pathlib import Path

from ..c3.contract import absolute,fp,read,write


def fixture_batch(resources, bridge, device, rank=None):
    from ..d2c2.training import stack_windows
    rows = resources['affected_fixture']['ordinary_row_indices']
    if len(rows) != 4 or rows != bridge.schedule[:4]:
        raise ValueError('Exactly the first original four ordinary draws')
    if rank is not None:
        rows = rows[2*rank:2*rank+2]
    value = stack_windows([bridge.window(i) for i in rows])
    return {k: v.to(device) for k, v in value.items()}


def fixture_pair(resources, bridge, device):
    f = resources['affected_fixture']
    pair = bridge.pair(f['full16_global_update'], f['full16_source_rank'], device=device)
    if pair['h'] != 16 or pair['pair_id'] != f['full16_pair_id']:
        raise ValueError('Frozen existing maximal source pair, no candidate selection')
    return pair


def _counts(batch, pair):
    from .learning import local_pair_denominators
    from .objectives import AUXILIARY_DENOMINATORS
    native = int(batch['valid'].sum())
    objects = tuple(int((batch['object_eligible'][:, :, i] & batch['valid']).sum()) for i in range(3))
    pairs = local_pair_denominators(pair['source']) if pair else {k: 0 for k in AUXILIARY_DENOMINATORS}
    return native, objects, {k: 2*v for k,v in pairs.items()}


def _state(model, opt, rng):
    return dict(model=copy.deepcopy(model.state_dict()),
                optimizer=copy.deepcopy(opt.state_dict()), rng=rng())


def _capture_restore(path, identity, model, opt, restore_rng, rng, meter):
    import torch
    from ..d2c2.state_compare import compare_exact
    if fp(path) != identity:
        raise ValueError('Disposable checkpoint exact immutable byte identity')
    meter.reserve('disposable_checkpoint_loads')
    saved = torch.load(path, weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng'])
    checks = {k: compare_exact(saved[k], v) for k,v in _state(model,opt,rng).items()}
    if not all(v['equal'] for v in checks.values()):
        raise ValueError('Actual serialized state, optimizer placement and RNG restore')
    return checks


def _native_pair(model, codec, pair, meter):
    """One native hard B2 prime + H16; no training session or STE."""
    import torch
    model.eval()
    with torch.no_grad():
        cache = model.new_cache(2)
        observed, actions = pair['observed_ids'], pair['action_driver']
        model(observed[:, :4], pair['historical_actions'], cache=cache)
        current = observed[:, 4:5]
        ids, logits, images = [], [], []
        for j in range(16):
            out = model(current, actions[:, j:j+1], cache=cache)
            value = out[0][:, -1]
            current = value.argmax(-1)[:, None]
            ids.append(current[:, 0]); logits.append(value)
            images.append(codec.decode(current[:, 0]))
        return dict(ids=torch.stack(ids,1),logits=torch.stack(logits,1),rgb=torch.stack(images,1))


def _isolated_credit(model, codec, pair, meter, lookup, *, structural):
    """Warm: four VJPs on one graph. Scratch: one late-only VJP.

    The warm fixture is descriptive even if gradients vanish. A separate
    ordinary random initialized full-capacity fixture tests connectivity;
    it never supplies retained initialization, coefficients or quality gates.
    """
    import torch
    from torch.nn import functional as F
    from .differentiable import run_pair
    activations = []
    hook = model.action.register_forward_hook(lambda module, args, result: activations.append(result))
    try:
        generated = run_pair(model,codec,pair['observed_ids'],pair['historical_actions'],
            pair['action_driver'],meter=meter,lookup=lookup)
    finally:
        hook.remove()
    diverged = (pair['action_driver'][0] != pair['action_driver'][1]).nonzero().flatten()
    if not len(diverged):
        raise ValueError('The fixed integrity fixture has distinct actual source actions')
    first = int(diverged[0])
    early = generated['intermediate_logits'][0]
    action = activations[first+1]  # action call zero is the four-block prime
    parameters = tuple(model.parameters())
    inputs = (early, action, *parameters)
    target = pair['source']['target_ids'][:, -1]
    if structural:
        target = torch.arange(64,device=target.device,dtype=torch.int64)[None].expand(2,-1)
    late = F.cross_entropy(generated['logits'][:, -1].reshape(-1,512),target.reshape(-1))
    meter.reserve('isolated_VJP_calls')
    gradients = torch.autograd.grad(late,inputs,allow_unused=True,retain_graph=not structural)
    def norm(g):
        return 0. if g is None else float(g.detach().double().square().sum().sqrt())
    def combined(values):
        return sum(norm(v)**2 for v in values)**.5
    finite = all(g is None or bool(torch.isfinite(g).all()) for g in gradients)
    connected = gradients[0] is not None and gradients[1] is not None
    record = dict(late_only_no_local_step_loss=True,finite=finite,
        early_logits_connected=gradients[0] is not None,early_logits_gradient_norm=norm(gradients[0]),
        distinct_action_activation_connected=gradients[1] is not None,
        distinct_action_activation_gradient_norm=norm(gradients[1]),
        shared_parameters_gradient_norm=combined(gradients[2:]),
        first_divergent_action_h=first+1,structural_random_fixture=structural,
        warm_start_nonzero_quality_threshold=False)
    if not finite or not connected or (structural and (norm(gradients[0]) == 0
            or norm(gradients[1]) == 0 or combined(gradients[2:]) == 0)):
        raise ValueError('Actual late-only full-feedback/action graph connectivity defect')
    if structural:
        return record, None
    # Two real branch contributions for the same signed source residual.
    # Other branch is held constant solely for the isolated credit analysis.
    a,b = generated['intermediate_RGB'][-1].unbind(0)
    sa,sb = pair['source']['rgb'][:, -1]
    region = pair['source']['anchor_ball_pixels'].bool()
    error_a = ((a-b.detach())-(sa-sb)).abs()[:,region].mean()
    error_b = ((a.detach()-b)-(sa-sb)).abs()[:,region].mean()
    contributions=[]
    for loss in (error_a,error_b):
        meter.reserve('isolated_VJP_calls')
        contributions.append(torch.autograd.grad(loss,parameters,allow_unused=True,retain_graph=True))
    total = [None if x is None and y is None else
        (torch.zeros_like(y) if x is None else x)+(torch.zeros_like(x) if y is None else y)
        for x,y in zip(*contributions)]
    denom = combined(contributions[0])+combined(contributions[1])
    from .learning import local_pair_denominators
    from .objectives import auxiliary_objective
    counts = {k: 2*v for k,v in local_pair_denominators(pair['source']).items()}
    ranked = auxiliary_objective(generated,pair['source'],global_pairs=counts)['terms']['pairID']
    meter.reserve('isolated_VJP_calls')
    ranking_grads = torch.autograd.grad(ranked,(early,*parameters),allow_unused=True)
    if not all(g is None or bool(torch.isfinite(g).all()) for g in (*total,*ranking_grads)):
        raise FloatingPointError('Finite actual shared-parameter and branch credit')
    record.update(signed_branch_gradient_norms=[combined(x) for x in contributions],
        signed_sum_shared_gradient_norm=combined(total),
        signed_cancellation_ratio=combined(total)/denom if denom else None,
        cancellation_interpretation='Descriptive; zero may mean cancellation, exact match or saturation',
        pairID_shared_gradient_norm=combined(ranking_grads[1:]),
        actual_VJP_calls=4)
    # Only detached already-computed outputs survive the consumed graph.
    detached={k:generated[k].detach() for k in ('ids','logits','rgb','argmax_gaps')}
    return record,detached


def single(resources,meter,bridge,device,output):
    import torch
    from ..d2c2.training import state_digest
    from ..c3.generation import Session
    from .runtime import build_dynamics,load_codec,assert_partition
    from .differentiable import inverse_table,run_pair
    from .envelope import build_envelope
    from .learning import optimizer
    output=Path(output)
    model=build_dynamics(resources,meter,device)
    warm=copy.deepcopy(model.state_dict())
    codec=load_codec(resources,meter,device);assert_partition(model,codec)
    table=inverse_table(codec)
    # Actual all512 lattice values, including all ID endpoints, not numeric
    # ID interpolation. This is arithmetic, not a decoder or encoder call.
    all_ids=torch.arange(512,device=device,dtype=torch.int64)[:,None].expand(-1,64)
    expected=codec.fsq.inverse(all_ids)[:,:,0,0]
    if not torch.equal(table,expected):
        raise ValueError('All512 fixed FSQ inverse values exactly agree')
    meter.reserve('all512_FSQ_contracts')
    pair=fixture_pair(resources,bridge,device)
    credit,original=_isolated_credit(model,codec,pair,meter,table,structural=False)
    native=_native_pair(model,codec,pair,meter)
    if not torch.equal(native['ids'],original['ids']) or not all(
            torch.allclose(native[k],original[k],atol=1e-5,rtol=1e-4) for k in ('logits','rgb')):
        raise ValueError('Exact hard STE trajectory must match actual native cached B2')
    max_single_rgb=0.
    with torch.no_grad():
        for arm in (0,1):
            session=Session(model.eval(),codec,pair['observed_ids'][arm:arm+1],
                pair['historical_actions'][arm:arm+1],meter=meter)
            for j in range(16):
                value=session.step(int(pair['action_driver'][arm,j]))
                if not torch.equal(value['tokens'][0],native['ids'][arm,j]):
                    raise ValueError('Batched vs separate native production hard IDs')
                error=float((value['frame'][0]-native['rgb'][arm,j]).abs().max())
                max_single_rgb=max(max_single_rgb,error)
                if not torch.allclose(value['frame'][0],native['rgb'][arm,j],atol=1e-5,rtol=1e-4):
                    raise ValueError('Batched vs separate native decoded RGB tolerance')
    # Baseline reuse is a real affected runtime check, not just a filename
    # identity. Compare both fixed source arms against the sealed C3 output.
    import numpy as np
    baseline=absolute(resources['C3_baseline_evaluation_path'])
    old=read(baseline/'CHECKPOINT_EVALUATION.json')
    source=bridge.pairs[pair['pair_id']]
    for arm,name in enumerate(source['arm_names']):
        entry=next(x for x in old['generated'] if x['root_id']==source['case']['root_id']
            and x['parent']==source['case']['parent'] and x['arm']==name)
        path=baseline/entry['path']
        if fp(path)!=entry['identity']:raise ValueError('Exact historical baseline arm bytes')
        with np.load(path,allow_pickle=False) as saved:
            if (not np.array_equal(saved['tokens'][0,:16],native['ids'][arm].cpu().numpy())
                    or not np.allclose(saved['frames'][0,:16],native['rgb'][arm].cpu().numpy(),atol=1e-5,rtol=1e-4)):
                raise ValueError('Actual warm production parity with sealed C3 comparator; no new baseline permitted')
    # One explicitly priced repeat, with changed future target constants
    # kept only by the diagnostic driver. The Session API receives none.
    changed=copy.deepcopy(pair['source'])
    changed['target_ids']=(changed['target_ids']+1)%512
    changed['rgb']=1.-changed['rgb']
    repeated=run_pair(model,codec,pair['observed_ids'],pair['historical_actions'],
        pair['action_driver'],meter=meter,lookup=table)
    if not all(torch.equal(repeated[k].detach(),original[k]) for k in ('ids','logits','rgb')):
        raise ValueError('Changed driver-only target labels must not alter generation')
    del repeated,changed,native
    # Five unchanged native causal/sanitation forwards; no source future
    # is introduced into the recurrent training graph.
    batch=fixture_batch(resources,bridge,device)
    one={k:v[:1] for k,v in batch.items()}
    with torch.no_grad():
        model.eval()
        outputs=model(one['tokens'],one['actions'],one['valid'])
        last=one['tokens'].clone();last[:,-1]=(last[:,-1]+1)%512
        last_out=model(last,one['actions'],one['valid'])
        if not all(torch.equal(a,b) for a,b in zip(outputs,last_out)):
            raise ValueError('Target-only final grid leaked into ordinary input')
        future=one['tokens'].clone();future[:,9:]=(future[:,9:]+17)%512
        future_out=model(future,one['actions'],one['valid'])
        if not all(torch.allclose(a[:,:8],b[:,:8],atol=1e-5,rtol=1e-4) for a,b in zip(outputs,future_out)):
            raise ValueError('Causal ordinary future-input isolation')
        actions=one['actions'].clone();actions[:,4]=(actions[:,4]+1)%6
        action_out=model(one['tokens'],actions,one['valid'])
        if not all(torch.allclose(a[:,:4],b[:,:4],atol=1e-5,rtol=1e-4) for a,b in zip(outputs,action_out)):
            raise ValueError('Future action leaked to earlier blocks')
        invalid=torch.zeros_like(one['valid'])
        empty=model(torch.full_like(one['tokens'],-999),torch.full_like(one['actions'],999),invalid)
        if not all(bool(torch.isfinite(x).all()) for x in empty):
            raise ValueError('Native invalid token/action/query sanitation')
    # One nondegenerate full-capacity scratch connectivity graph, no step.
    torch.manual_seed(resources['seed']+7001)
    scratch=build_dynamics(resources,meter,device,warm_start=False)
    structural,_=_isolated_credit(scratch,codec,pair,meter,table,structural=True)
    del scratch
    references={}
    native_count,objects,counts=_counts(batch,pair)
    for kind in ('ordinary_only','paired_full'):
        model.load_state_dict(warm,strict=True)
        opt=optimizer(model)
        envelope=build_envelope(model,codec,meter=meter,lookup=table,deterministic_reference=True).train()
        opt.zero_grad(set_to_none=True)
        for micro in range(4):
            part={k:v[micro:micro+1] for k,v in batch.items()}
            active=dict(pair,global_pairs=counts) if kind=='paired_full' and micro%2 else None
            value=envelope(part,object_cells=part['object_cells'],object_eligible=part['object_eligible'],
                native_frames=native_count,object_frames=objects,paired=active)
            meter.reserve('backwards')
            (value['loss']/2).backward()
            meter.reserve('backward_successes')
            del value
        gradients={k:p.grad.detach().cpu().clone() for k,p in model.named_parameters()}
        if not all(bool(torch.isfinite(x).all()) for x in gradients.values()):
            raise FloatingPointError('Complete solo reference gradients')
        meter.reserve('clips')
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        meter.reserve('optimizer_attempts');opt.step();meter.reserve('optimizer_physical_successes')
        path=output/(kind+'_REFERENCE.pt')
        meter.reserve('disposable_checkpoint_saves')
        torch.save(dict(initial_state_sha=resources['C3_warm_state_sha256'],
            preclip_gradients=gradients,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            preclip_norm=float(norm)),path)
        references[kind]=dict(path=path.name,identity=fp(path))
    assert_partition(model,codec)
    if state_digest(codec)!=resources['codec_state_sha']:
        raise ValueError('All integrity backwards leave the complete R4 exactly unchanged')
    result=dict(status='C4_ISOLATED_HARD_PATH_AND_SOLO_REFERENCE_PASS',references=references,
        warm_start_credit=credit,structural_credit=structural,all512_FSQ_exact=True,
        hard_forward_exact_IDs=True,native_B2_vs_two_B1_exact_IDs=True,
        max_native_B1_B2_RGB_abs=max_single_rgb,minimum_warm_argmax_gap=float(original['argmax_gaps'].min()),
        target_perturbation_invariant=True,isolated_VJP_calls=5,
        actual_sealed_C3_baseline_two_arm_H16_parity=True,
        physical_optimizer_successes=2,backwards=8,retained_updates=0,
        fixture_source_id=pair['pair_id'],h=16,
        repeated_fixture_not_retained_schedule=True,default_model='C0')
    write(output/'RESULT.json',result)
    return result


def dual(resources,meter,bridge,device,rank,root,output):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from torch.nn.parallel import DistributedDataParallel as DDP
    from ..d2c2.training import state_digest
    from ..d2c2.dual_native import make_rank_rng
    from ..d2c2.state_compare import compare_exact
    from .runtime import build_dynamics,load_codec,assert_partition
    from .envelope import build_envelope
    from .differentiable import inverse_table
    from .learning import optimizer,make_step
    root,output=Path(root),Path(output)
    dist.init_process_group('nccl',init_method=(root/'diagnostic_FILESTORE').as_uri(),
        rank=rank,world_size=2,timeout=timedelta(seconds=30),device_id=device)
    try:
        model=build_dynamics(resources,meter,device)
        warm=copy.deepcopy(model.state_dict())
        codec=load_codec(resources,meter,device);table=inverse_table(codec)
        gradients={}
        def before_clip(module):
            gradients.clear()
            gradients.update({k:p.grad.detach().cpu().clone() for k,p in module.named_parameters()})
        step=make_step(meter,device,before_clip=before_clip)
        results=[];timings=[]
        env=build_envelope(model,codec,meter=meter,lookup=table,deterministic_reference=True).train()
        ddp=DDP(env,device_ids=[rank],broadcast_buffers=False,
            static_graph=False,find_unused_parameters=False,gradient_as_bucket_view=False)
        for kind in ('ordinary_only','paired_full'):
            # Keep one live reducer. Reset the same actual bare parameters
            # and optimizer, never stack new reducers on shared parameters.
            model.load_state_dict(warm,strict=True)
            opt=optimizer(model)
            torch.cuda.synchronize(device);tick=time.perf_counter()
            batch=fixture_batch(resources,bridge,device,rank)
            pair=fixture_pair(resources,bridge,device) if kind=='paired_full' else None
            value=step(ddp,opt,batch,global_update=16 if pair else 1,paired=pair)
            write(output/(kind+'_NUMERICAL_LOG.json'),value)
            meter.check();torch.cuda.synchronize(device)
            timings.append(_timing(kind,rank,'reference_'+kind,time.perf_counter()-tick))
            path=root/'workers/diagnostic_single_rank0'/(kind+'_REFERENCE.pt')
            meter.reserve('disposable_checkpoint_loads')
            reference=torch.load(path,map_location='cpu',weights_only=False)
            if reference['initial_state_sha']!=resources['C3_warm_state_sha256']:
                raise ValueError('Same exact C3 warm state in both numerical routes')
            grad_ok=all(torch.allclose(gradients[k],v,atol=3e-6,rtol=1e-3)
                for k,v in reference['preclip_gradients'].items())
            param_ok=all(torch.allclose(v.detach().cpu(),reference['model'][k],atol=3e-5,rtol=1e-3)
                for k,v in model.state_dict().items())
            if not grad_ok or not param_ok:
                raise ValueError('Unchanged complete aggregate gradient/parameter tolerances')
            results.append(dict(kind=kind,gradient_atol=3e-6,parameter_atol=3e-5,rtol=1e-3,
                max_gradient_abs=max(float((gradients[k]-v).abs().max()) for k,v in reference['preclip_gradients'].items()),
                max_parameter_abs=max(float((v.detach().cpu()-reference['model'][k]).abs().max()) for k,v in model.state_dict().items()),
                numerical_reference_pass=True))
            del reference
            meter.reserve('barriers');dist.barrier()
        # Production replay has ordinary .1 dropout and scoped paired zero
        # dropout. Both ordinary and paired serialized restores are tested.
        model.load_state_dict(warm,strict=True);opt=optimizer(model)
        env.deterministic_reference=False
        env.train()
        torch.manual_seed(resources['seed']+1009*rank)
        rng,restore_rng=make_rank_rng(rank)
        production=make_step(meter,device)
        replay=[]
        for kind in ('ordinary_only','paired_full'):
            path=output/(kind+'_DISPOSABLE_BEFORE.pt')
            meter.reserve('disposable_checkpoint_saves');torch.save(_state(model,opt,rng),path)
            identity=fp(path);expected=None;checks=None
            for occurrence in (0,1):
                if occurrence:
                    _capture_restore(path,identity,model,opt,restore_rng,rng,meter)
                torch.cuda.synchronize(device);tick=time.perf_counter()
                batch=fixture_batch(resources,bridge,device,rank)
                pair=fixture_pair(resources,bridge,device) if kind=='paired_full' else None
                value=production(ddp,opt,batch,global_update=16 if pair else 1,paired=pair)
                write(output/(kind+f'_PRODUCTION_{occurrence}_LOG.json'),value)
                meter.check();torch.cuda.synchronize(device)
                timings.append(_timing(kind,rank,f'production_{kind}_{occurrence}',time.perf_counter()-tick))
                state=_state(model,opt,rng)
                if expected is None:expected=state
                else:
                    checks={k:compare_exact(expected[k],state[k]) for k in state}
                    if not all(v['equal'] for v in checks.values()):
                        raise ValueError('Exact actual production replay including per-rank dropout RNG')
            replay.append(dict(kind=kind,checks=checks,serialized_identity=identity))
        states=[None,None];meter.reserve('state_gathers')
        dist.all_gather_object(states,state_digest(model))
        if states[0]!=states[1]:raise ValueError('Exact actual disposable replica identity')
        assert_partition(model,codec)
        if state_digest(codec)!=resources['codec_state_sha']:raise ValueError('R4 unchanged after all DDP backwards')
        result=dict(status='C4_TWO_RANK_NUMERICAL_REPLAY_AND_TIMING_PASS',rank=rank,
            reference=results,exact_production_replay=replay,timing_rows=timings,
            complete_global_events=6,rank_observations=12,physical_optimizer_successes_this_rank=6,
            source_loader_in_timing=True,cold_outlier_discarded=False,
            actual_fixture_h_both_ranks=16,retained_updates=0,replicas_exact=True)
        write(output/'RESULT.json',result)
        return result
    finally:
        if dist.is_initialized():dist.destroy_process_group()


def _timing(kind,rank,event,seconds):
    return dict(kind=kind,rank=rank,event_id=event,seconds=seconds,
        complete_global_effective_update=True,global_batch=4,ordinary_microsteps_per_rank=2,
        precision='FP32',full_autograd_and_all_losses=True,horizon=16 if kind=='paired_full' else None)

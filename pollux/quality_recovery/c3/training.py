"""Collective-safe C3 steps and exact scheduled continuation; unchanged CE."""
from contextlib import nullcontext
from .contract import write, fp


def build_model(meter, device):
    import torch
    from ..d2c2.dynamics import C2
    from .contract import ModelMeter
    meter.reserve('C3_model_initializations')
    # Exact inherited CUDA factory stream, while the control default and lazy
    # AdamW step tensors remain CPU. This is not CPU-random initialization.
    with torch.device(device):
        model = C2(ModelMeter(meter))
    model = model.to(device)
    if sum(p.numel() for p in model.parameters()) != 937221:
        raise ValueError('Original937221-parameter block-causal model')
    from .attention import Arguments
    meter.attention_audits.append(Arguments(model,meter))
    model.register_forward_hook(lambda module,args,result:meter.reserve('C3_forward_successes'))
    meter.reserve('C3_model_initialization_successes')
    return model


def assert_partition(model, codec=None):
    import torch
    parameters = list(model.parameters())
    if sum(p.numel() for p in parameters) != 937221 or not all(p.requires_grad for p in parameters):
        raise ValueError('Full C3 trainable architecture')
    if not all(p.dtype == torch.float32 for p in parameters):
        raise ValueError('FP32 unchanged')
    if codec is not None:
        if codec.training or any(p.requires_grad or p.grad is not None for p in codec.parameters()):
            raise ValueError('Entire qualified R4 frozen/eval, including decoder')
        a={p.untyped_storage().data_ptr() for p in parameters}
        b={p.untyped_storage().data_ptr() for p in codec.parameters()}
        if a & b:raise ValueError('No writable C3/R4 alias')


def make_step(meter, device, *, before_clip=None):
    import torch
    import torch.distributed as dist
    from ..d2c2.losses import c2_loss, token_weights
    from ..d2c2.c2_evaluation import teacher_terms
    world = dist.get_world_size()
    if world != 2:raise ValueError('Exactly two admitted ranks')
    flag = torch.ones((), dtype=torch.int32, device=device)
    def agree(ok, label):
        flag.fill_(int(bool(ok)))
        meter.reserve('control_all_reduces')
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if not int(flag):raise FloatingPointError('Shared C3 stop: '+label)
    def step(ddp, optimizer, batch):
        valid = False
        try:
            z,a,v=batch['tokens'],batch['actions'],batch['valid']
            valid=(z.shape==(2,21,64) and a.shape==(2,20) and v.shape==(2,20)
                and z.dtype==a.dtype==torch.int64 and v.dtype==torch.bool
                and batch['cell_mask'].shape==(2,20,64) and
                bool(((torch.where(v[...,None],z[:,:-1],0)>=0)&
                      (torch.where(v[...,None],z[:,:-1],0)<=511)).all()))
            assert_partition(ddp.module)
            meter.check()
        except Exception:valid=False
        agree(valid,'source shape,labels,mode and resources')
        denominator = batch['valid'].sum().to(torch.int64)
        meter.reserve('control_all_reduces');dist.all_reduce(denominator)
        count=int(denominator)
        agree(count>0,'global valid native transitions')
        optimizer.zero_grad(set_to_none=True)
        sums=torch.zeros(12,dtype=torch.float64,device=device)
        for i in range(2):
            part={k:x[i:i+1] for k,x in batch.items()}
            with ddp.no_sync() if i==0 else nullcontext():
                outputs=ddp(part['tokens'],part['actions'],part['valid'])
                okay=True
                try:
                    loss=world*c2_loss(outputs,part['tokens'][:,1:],part['reward_labels'],
                        part['terminated'],part['valid'],part['cell_mask'],denominators=count)
                    okay=bool(torch.isfinite(loss))
                except Exception:okay=False
                agree(okay,'finite source-aligned token/reward/end CE')
                meter.reserve('backwards');loss.backward();meter.reserve('backward_successes')
                # Exact reductions reuse this counted production forward.
                with torch.no_grad():
                    targets,ce,rc,ec=teacher_terms(outputs,part)
                    v,m=part['valid'],part['cell_mask']
                    w=token_weights(m,v)
                    values=[(ce*v[...,None]).sum(),(ce*w).sum(),
                        (ce[:,4:]*v[:,4:,None]).sum(),(rc*v).sum(),(ec*v).sum(),
                        64*v.sum(),64*v[:,4:].sum(),(m&v[...,None]).sum(),
                        (w*m).sum(),v.sum(),v[:,4:].sum(),(m.any(-1)&v).sum()]
                    sums+=torch.stack([torch.as_tensor(x,device=device).double() for x in values])
        params=list(ddp.module.parameters())
        agree(all(p.grad is not None and bool(torch.isfinite(p).all()&torch.isfinite(p.grad).all())
            for p in params),'finite synchronized trainable gradients')
        if before_clip is not None:before_clip(ddp.module)
        meter.reserve('clips')
        norm=torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=False)
        agree(bool(torch.isfinite(norm)),'finite clipping norm')
        success=False
        try:
            meter.reserve('optimizer_attempts');optimizer.step()
            meter.reserve('optimizer_physical_successes');success=True
        except Exception:pass
        agree(success,'physical optimizer completion on both ranks')
        meter.reserve('metric_all_reduces');dist.all_reduce(sums)
        meter.reserve('committed_global_steps')
        values=dict(zip(['native_NLL_sum','weighted_NLL_sum','forecast_NLL_sum',
            'reward_CE_sum','end_CE_sum','native_tokens','forecast_tokens','marked_cells',
            'marked_weight_mass','valid_transitions','forecast_transitions','marked_frames'],
            sums.cpu().tolist()))
        values.update(loss=values['weighted_NLL_sum']/values['native_tokens']+
            values['reward_CE_sum']/count+values['end_CE_sum']/count,
            gradient_norm=float(norm),global_valid_transitions=count,
            clip=10.,control_all_reduces_this_step=8,metric_all_reduces_this_step=1)
        return values
    return step


def optimizer(model):
    # Reuse the exact native matrix/embedding grouping and AdamW placement.
    from ..d2c2.training import optimizer as native
    return native(model)


def save_ranked(path, model, opt, cursor, rank_states, extra,*,meter=None):
    import torch
    import copy
    from pathlib import Path
    from ..d2c2.training import state_digest
    if Path(path).exists() or cursor not in (0,16384,32768):
        raise ValueError('Only registered initial/midpoint/final checkpoints')
    if [r['rank'] for r in rank_states] != [0,1]:raise ValueError('Both actual rank-owned RNG streams')
    value=dict(schema='C3_FULL_HEAD_TAIL_V1',kind='C3',config=model.config,
        model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),
        rank_rng_states=rank_states,cursor=cursor,successful_global_updates=cursor//4,
        model_training=model.training,precision='FP32',scaler=None,extra=extra)
    if meter:meter.reserve('C3_full_checkpoint_saves')
    torch.save(value,path)
    write(Path(path).with_suffix('.receipt.json'),dict(identity=fp(path),
        state_sha=state_digest(model),cursor=cursor,successful_global_updates=cursor//4,
        actual_rank_rng_streams=[0,1],extra=extra))


def restore_ranked(path, model, opt, rank, restore_rng,*,meter=None):
    import torch
    import copy
    from ..d2c2.training import state_digest
    from ..d2c2.state_compare import compare_exact
    from ..d2c2.dual_native import make_rank_rng
    if meter:meter.reserve('C3_full_checkpoint_loads')
    value=torch.load(path,map_location='cpu',weights_only=False)
    expected=__import__('pathlib').Path(path).with_suffix('.receipt.json')
    from .contract import read
    receipt=read(expected)
    if fp(path)!=receipt['identity'] or value['kind']!='C3' or value['schema']!='C3_FULL_HEAD_TAIL_V1':
        raise ValueError('Exact trusted C3 full-state checkpoint')
    if value['config']!=model.config or value['precision']!='FP32' or value['scaler'] is not None:
        raise ValueError('Unchanged native architecture and precision')
    model.load_state_dict(value['model'],strict=True)
    opt.load_state_dict(value['optimizer']);model.train(value['model_training'])
    expected_opt=copy.deepcopy(value['optimizer'])
    device=next(model.parameters()).device
    for state in expected_opt['state'].values():
        for key,x in state.items():
            if torch.is_tensor(x) and key!='step':state[key]=x.to(device)
    comparison=compare_exact(expected_opt,opt.state_dict())
    restore_rng(value['rank_rng_states'][rank])
    actual_rng,_=make_rank_rng(rank)
    rng_match=compare_exact(value['rank_rng_states'][rank],actual_rng())
    if not comparison['equal'] or not rng_match['equal'] or state_digest(model)!=receipt['state_sha']:
        raise ValueError('Exact model/optimizer/RNG restoration including placement')
    return value,dict(optimizer_exact=comparison,RNG_exact=rng_match,
        model_state_sha=receipt['state_sha'],cursor=value['cursor'],no_extra_retained_update=True)

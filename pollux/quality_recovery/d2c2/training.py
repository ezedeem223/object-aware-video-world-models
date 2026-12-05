"""Production effective-batch steps and full-state save/restore interfaces."""
from pathlib import Path
import copy
import hashlib
import random
import numpy as np
import torch
from .losses import d2_loss,c2_loss

OPTIMIZER=dict(name='AdamW',lr=1e-4,betas=[.9,.999],eps=1e-8,matrix_weight_decay=.01,other_weight_decay=0.,gradient_clip=10.,schedule='constant')


def optimizer(model):
    named=sorted(model.named_parameters())
    decay=set()
    for module in model.modules():
        if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.ConvTranspose2d)):
            for name,value in module.named_parameters(recurse=False):
                if not name.endswith('bias'):decay.add(id(value))
    groups=[dict(params=[v for k,v in named if id(v) in decay],weight_decay=.01),dict(params=[v for k,v in named if id(v) not in decay],weight_decay=0.)]
    return torch.optim.AdamW(groups,lr=1e-4,betas=(.9,.999),eps=1e-8,foreach=False)


def state_digest(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        x=value.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()


def rng_state():return dict(torch=torch.get_rng_state().clone(),numpy=np.random.get_state(),python=random.getstate(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
def restore_rng(state):
    torch.set_rng_state(state['torch']);np.random.set_state(state['numpy']);random.setstate(state['python'])
    if state.get('cuda') is not None:torch.cuda.set_rng_state_all(state['cuda'])


def checkpoint(path,model,opt,cursor,kind,extra=None):
    value=dict(schema='D2C2_FULL_STATE_V1',kind=kind,config=model.config,model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),
               rng=rng_state(),cursor=cursor,scaler=None,precision='FP32',model_training=model.training,extra=extra or {})
    torch.save(value,Path(path))
    return value


def restore(path,model,opt,kind):
    v=torch.load(Path(path),map_location='cpu',weights_only=False)
    if v['schema']!='D2C2_FULL_STATE_V1' or v['kind']!=kind or v['config']!=model.config or v['precision']!='FP32' or v['scaler'] is not None:raise ValueError('Incompatible full checkpoint/precision policy')
    model.load_state_dict(v['model'],strict=True);opt.load_state_dict(v['optimizer']);model.train(v['model_training']);restore_rng(v['rng'])
    return v['cursor']


def finite_step(model,opt,meter,kind):
    params=[x for x in model.parameters() if x.requires_grad]
    if not all(torch.isfinite(x).all() and (x.grad is None or torch.isfinite(x.grad).all()) for x in params):raise FloatingPointError('First nonfinite effective step aborts; no cursor or success advance')
    norm=torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
    meter.optimizer_step(kind,opt)
    return float(norm)


def d2_step(model,opt,batch,micro,meter):
    x=batch['rgb'];m=batch['ball_mask'];v=batch['visible']
    if x.dtype==torch.uint8:x=x.float()/255
    n=len(x);eligible=int((v.bool() & m.flatten(1).any(1)).sum())
    if n==0:raise ValueError('Empty effective batch; no optimizer credit')
    opt.zero_grad(set_to_none=True);total=0.
    for start in range(0,n,micro):
        stop=min(start+micro,n);pred,_=model(x[start:stop]);loss=d2_loss(pred,x[start:stop],m[start:stop],v[start:stop],(n,eligible))
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite D2 loss')
        meter.reserve('D2_backward_calls');loss.backward();total+=float(loss.detach())
    norm=finite_step(model,opt,meter,'D2')
    return dict(loss=total,gradient_norm=norm,frames=n,visible_frames=eligible,backwards=(n+micro-1)//micro)


def c2_step(model,opt,batch,micro,meter):
    valid=batch['valid'].bool();denom=int(valid.sum());n=len(valid)
    if not denom:raise ValueError('All-invalid batch rejected before optimizer; no cursor advance')
    opt.zero_grad(set_to_none=True);total=0.
    for start in range(0,n,micro):
        stop=min(start+micro,n)
        out=model(batch['tokens'][start:stop],batch['actions'][start:stop],valid[start:stop])
        loss=c2_loss(out,batch['tokens'][start:stop,1:],batch['reward_labels'][start:stop],batch['terminated'][start:stop],valid[start:stop],batch['cell_mask'][start:stop],denominators=denom)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite C2 loss')
        meter.reserve('C2_backward_calls');loss.backward();total+=float(loss.detach())
    norm=finite_step(model,opt,meter,'C2')
    return dict(loss=total,gradient_norm=norm,windows=n,native_transitions=denom,native_token_targets=denom*64,backwards=(n+micro-1)//micro)


def tensor_window(window,tokens):
    return dict(tokens=tokens,actions=torch.as_tensor(window['actions'],dtype=torch.int64),
                reward_labels=torch.as_tensor(np.sign(window['rewards'])+1,dtype=torch.int64),
                terminated=torch.as_tensor(window['terminated'],dtype=torch.int64),truncated=torch.as_tensor(window['truncated'],dtype=torch.bool),
                valid=torch.as_tensor(window['valid'],dtype=torch.bool),cell_mask=torch.as_tensor(window['cell_mask'],dtype=torch.bool))


def stack_windows(windows):return {k:torch.stack([x[k] for x in windows]) for k in windows[0]}


def fit_d2(model,opt,data,schedule,meter,*,batch=16,micro=4,cursor=0,on_step=lambda *a:None):
    """One preauthorized fixed schedule, true tail normalization; never retry."""
    while cursor<len(schedule):
        ids=schedule[cursor:cursor+batch];raw=data.frames(ids);value={k:torch.as_tensor(v,device=next(model.parameters()).device) for k,v in raw.items()}
        receipt=d2_step(model,opt,value,micro,meter);cursor+=len(ids);on_step(cursor,receipt)
    return cursor


def fit_c2(model,opt,load_window,schedule,meter,*,batch=4,micro=1,cursor=0,on_step=lambda *a:None):
    """Targets are owned by the separately frozen D2 cache, not old D1."""
    if len(schedule)%batch:raise ValueError('Complete paired effective batches required')
    while cursor<len(schedule):
        value=stack_windows([load_window(i) for i in schedule[cursor:cursor+batch]])
        value={k:v.to(next(model.parameters()).device) for k,v in value.items()}
        receipt=c2_step(model,opt,value,micro,meter);cursor+=batch;on_step(cursor,receipt)
    return cursor

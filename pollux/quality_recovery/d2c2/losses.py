"""Source-owned losses with complete effective-batch denominators."""
import torch
from torch.nn import functional as F


def d2_loss(pred,target,mask,visible,denominators=None):
    if pred.shape!=target.shape or pred.shape[1:]!=(3,64,64):raise ValueError('D2 RGB shape')
    error=(pred-target).abs();full=error.mean((1,2,3))
    mask=mask.bool();visible=visible.bool() & mask.flatten(1).any(1)
    denom=mask.sum((1,2)).clamp_min(1)*3
    auxiliary=(error*mask[:,None]).sum((1,2,3))/denom
    n,m=denominators or (len(full),int(visible.sum()))
    if n<=0:raise ValueError('No valid D2 frame')
    return full.sum()/n+.25*(auxiliary[visible].sum()/max(1,m))


def token_weights(mask,valid,lam=1.0):
    if lam<0:raise ValueError('Nonnegative fixed lambda')
    marked=mask.bool() & valid.bool()[...,None]
    w=1+lam*marked.to(torch.float32)
    w=w*(w.shape[-1]/w.sum(-1,keepdim=True))
    return w*valid[...,None]


def c2_loss(outputs,targets,rewards,ends,valid,cell_mask,lam=1.0,denominators=None):
    logits,rlogits,elogits=outputs;valid=valid.bool()
    if logits.shape[:-1]!=targets.shape or targets.shape[-1]!=64 or logits.shape[-1]!=512:raise ValueError('Native64/K512 targets')
    safe_target=torch.where(valid[...,None],targets,torch.zeros_like(targets)).long()
    safe_reward=torch.where(valid,rewards,torch.zeros_like(rewards)).long()
    safe_end=torch.where(valid,ends,torch.zeros_like(ends)).long()
    if valid.any():
        if safe_target.min()<0 or safe_target.max()>511 or safe_reward.min()<0 or safe_reward.max()>2 or safe_end.min()<0 or safe_end.max()>1:raise ValueError('Valid native labels out of range')
    token=F.cross_entropy(logits.reshape(-1,512),safe_target.reshape(-1),reduction='none').reshape_as(targets)
    reward=F.cross_entropy(rlogits.reshape(-1,3),safe_reward.reshape(-1),reduction='none').reshape_as(valid)
    end=F.cross_entropy(elogits.reshape(-1,2),safe_end.reshape(-1),reduction='none').reshape_as(valid)
    n=denominators if denominators is not None else int(valid.sum())
    if n<=0:return logits.sum()*0+rlogits.sum()*0+elogits.sum()*0
    return (token*token_weights(cell_mask,valid,lam)).sum()/(64*n)+(reward*valid).sum()/n+(end*valid).sum()/n

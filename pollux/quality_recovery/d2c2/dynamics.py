"""Primary frame-parallel block-causal Transformer and complete-block KV cache.

Native MIT Simulusion GPT pre-norm, 4x GELU MLP, dropout .1 and heads are
preserved. The explicit block mask and factorized position interface are new;
no REM GPL implementation is copied. SDPA boolean True means allowed.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Cache:
    keys: list
    values: list
    valid: torch.Tensor
    length: int=0
    capacity: int=1300


def block_mask(valid,start_blocks,query_blocks):
    """Rectangular absolute-block causality, with safe ignored padding queries."""
    b,total=valid.shape;device=valid.device
    q=torch.arange(start_blocks,start_blocks+query_blocks,device=device).repeat_interleave(65)
    k=torch.arange(total,device=device).repeat_interleave(65)
    qvalid=valid[:,start_blocks:start_blocks+query_blocks].repeat_interleave(65,1)
    kvalid=valid.repeat_interleave(65,1)
    allowed=(k[None,:]<=q[:,None])[None] & kvalid[:,None,:]
    safe=torch.zeros_like(allowed);safe[:,:,0]=True
    return torch.where(qvalid[:,:,None],allowed,safe)[:,None]


class Block(nn.Module):
    def __init__(self):
        super().__init__();d=128
        self.ln1=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d);self.drop=nn.Dropout(.1)
        self.ln2=nn.LayerNorm(d);self.mlp=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d),nn.Dropout(.1))
    def forward(self,x,mask,cache,index,query_valid):
        b,n,d=x.shape;q,k,v=self.qkv(self.ln1(x)).chunk(3,-1)
        q=q.reshape(b,n,4,32).transpose(1,2);k=k.reshape(b,n,4,32).transpose(1,2);v=v.reshape(b,n,4,32).transpose(1,2)
        if cache is not None:
            start=cache.length;stop=start+n
            cache.keys[index][:,:,start:stop]=k;cache.values[index][:,:,start:stop]=v
            k=cache.keys[index][:,:,:stop];v=cache.values[index][:,:,:stop]
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=.1 if self.training else 0.,is_causal=False)
        x=x+self.drop(self.proj(y.transpose(1,2).reshape(b,n,d)))
        x=x+self.mlp(self.ln2(x))
        return x*query_valid[:,:,None]


class C2(nn.Module):
    config=dict(kind='PRIMARY_FRAME_PARALLEL_BLOCK_CAUSAL',layers=4,width=128,heads=4,FFN=512,activation='GELU',norm='pre_LayerNorm',dropout=.1,eval_dropout=0.,tokens_per_frame=64,action_positions=1,block_positions=65,context_blocks=20,input_positions=1300,vocabulary=512,action_vocabulary=6,positions='spatial_type65_plus_temporal20',token_readouts='spatial_t_predicts_same_cell_t_plus_1',reward_end_readout='action_t',cache='complete_layerwise_blocks_generated_only_reprime20')
    def __init__(self,meter=None):
        super().__init__();self.meter=meter
        self.token=nn.Embedding(512,128);self.action=nn.Embedding(6,128)
        self.spatial_type=nn.Embedding(65,128);self.temporal=nn.Embedding(20,128)
        self.dropout=nn.Dropout(.1);self.blocks=nn.ModuleList([Block() for _ in range(4)]);self.norm=nn.LayerNorm(128)
        self.token_head=nn.Linear(128,512);self.reward_head=nn.Linear(128,3);self.end_head=nn.Linear(128,2)
    def new_cache(self,batch,device=None):
        device=device or self.token.weight.device
        shape=(batch,4,1300,32)
        return Cache([torch.zeros(shape,device=device) for _ in self.blocks],[torch.zeros(shape,device=device) for _ in self.blocks],torch.zeros((batch,20),dtype=torch.bool,device=device))
    def forward(self,tokens,actions,valid=None,cache=None):
        if self.meter:self.meter.reserve('C2_full_or_cached_forward_invocations')
        if tokens.ndim!=3 or tokens.shape[-1]!=64 or actions.ndim!=2:raise ValueError('B,T,64 tokens and B,T actions')
        b,t=actions.shape
        if tokens.shape[1]==t+1:tokens=tokens[:,:-1]  # Native21/20 API; target never embedded.
        if tokens.shape[:2]!=(b,t) or not 1<=t<=20:raise ValueError('Complete matching input blocks')
        valid=torch.ones((b,t),dtype=torch.bool,device=tokens.device) if valid is None else valid.bool()
        if valid.shape!=(b,t):raise ValueError('Transition validity shape')
        z=torch.where(valid[...,None],tokens,torch.zeros_like(tokens)).long()
        a=torch.where(valid,actions,torch.zeros_like(actions)).long()
        if z.min()<0 or z.max()>511 or a.min()<0 or a.max()>5:raise ValueError('Valid input ID/action range')
        start=0 if cache is None else cache.length//65
        if cache is not None:
            if self.training or torch.is_grad_enabled():raise ValueError('Cache requires eval and no_grad')
            if cache.length%65 or cache.length+t*65>cache.capacity:raise ValueError('Complete-block cache capacity')
            cache.valid[:,start:start+t]=valid;key_valid=cache.valid[:,:start+t]
        else:key_valid=valid
        x=torch.cat([self.token(z),self.action(a)[:,:,None]],2)
        x=x+self.spatial_type.weight[None,None]+self.temporal(torch.arange(start,start+t,device=z.device))[None,:,None]
        qvalid=valid.repeat_interleave(65,1)
        x=self.dropout(x.reshape(b,t*65,128))*qvalid[:,:,None]
        mask=block_mask(key_valid,start,t)
        for i,block in enumerate(self.blocks):x=block(x,mask,cache,i,qvalid)
        h=self.norm(x).reshape(b,t,65,128)
        if cache is not None:cache.length+=t*65
        return self.token_head(h[:,:,:64]),self.reward_head(h[:,:,64]),self.end_head(h[:,:,64])


@torch.no_grad()
def rollout(model,initial5,actions,horizon,*,cached=True):
    """Five observations/four past actions; then only generated IDs feed back.

    Exact old policy: at capacity rebuild from generated[-20:] and their
    internal actions, excluding all original observations. Cached positions
    are recomputed; a KV slice is never shifted under different embeddings.
    """
    if model.training or initial5.shape[1:]!=(5,64) or actions.shape[1]!=4+horizon:raise ValueError('Eval past5/full action schedule')
    meter=model.meter
    if meter:
        meter.reserve('synthetic_H32_requests');meter.reserve('synthetic_generated_frames',horizon);meter.reserve('synthetic_image_ID_predictions',64*horizon)
    frames=list(initial5.unbind(1));used=list(actions[:,:4].unbind(1));generated=[];trace=[];logits=[]
    cache=model.new_cache(initial5.shape[0]) if cached else None
    if cached:model(torch.stack(frames[:4],1),torch.stack(used,1),cache=cache)
    reprimes=0
    for step in range(horizon):
        action=actions[:,4+step]
        if len(frames)>20:
            frames=list(generated[-20:]);used=used[-(len(frames)-1):] if len(frames)>1 else []
            reprimes+=1
            if cached:
                cache=model.new_cache(initial5.shape[0])
                if len(frames)>1:model(torch.stack(frames[:-1],1),torch.stack(used,1),cache=cache)
        if cached:out=model(frames[-1][:,None],action[:,None],cache=cache)
        else:out=model(torch.stack(frames,1),torch.stack(used+[action],1))
        next_logits=out[0][:,-1];new=next_logits.argmax(-1)
        trace.append(dict(h=step+1,context_frames=len(frames),cache_positions=cache.length if cached else len(frames)*65,reprime_count=reprimes,source_future_used=False,generated_only_after_reprime=reprimes>0))
        generated.append(new);frames.append(new);used.append(action);logits.append(next_logits)
    return torch.stack(generated,1),torch.stack(logits,1),trace

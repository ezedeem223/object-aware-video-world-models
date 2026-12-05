"""Production generated-only inference composed from the tested cached rollout.

The decoder hook observes completed single-block predictions. It never alters
the Transformer return value, re-encodes a generated image, or supplies a
reference image. This gives real RGB streaming milestones without changing
the frozen greedy/cache policy or inferring latency from dependency counts.
"""
import time
import torch
from .dynamics import rollout


class GenerationMeter:
    def __init__(self,delegate,kind):self.delegate=delegate;self.kind=kind
    def reserve(self,key,n=1):
        labels=dict(synthetic_H32_requests='requests',synthetic_generated_frames='generated_frames',synthetic_image_ID_predictions='image_ID_predictions')
        key=self.kind+'_'+labels[key] if key in labels else key
        self.delegate.reserve(key,n)


@torch.no_grad()
def generate(model,codec,initial5,past_actions,future_actions,meter,*,kind='scientific'):
    if model.training or codec.training:raise ValueError('Production inference must be eval')
    if kind=='fixture':
        if future_actions.shape[1]!=1:raise PermissionError('The Stage01 actual-source bridge is one frame only')
    elif kind=='scientific':
        if not getattr(meter,'allow_scientific_inference',False):raise PermissionError('Separate scientific inference authorization required before encoding')
        if future_actions.shape[1]!=32:raise ValueError('Frozen scientific request is H32')
    else:raise ValueError('Explicit source fixture or separately authorized scientific phase')
    if initial5.ndim!=5 or initial5.shape[1:]!=(5,3,64,64) or past_actions.shape[1]!=4:raise ValueError('Five RGB64 frames/four historical actions')
    device=next(codec.parameters()).device;batch=len(initial5);images=initial5.to(device)
    if images.dtype==torch.uint8:images=images.float()/255
    ids=[];tick=time.perf_counter()
    for start in range(0,batch*5,4):
        _,z=codec.encode(images.reshape(-1,3,64,64)[start:start+4]);ids.append(z.reshape(-1,64))
    initial_ids=torch.cat(ids).reshape(batch,5,64)
    actions=torch.cat([past_actions,future_actions],1).to(device=device,dtype=torch.int64)
    frames=[];reward=[];end=[];milestones={};old_meter=model.meter;model.meter=GenerationMeter(meter,kind)
    def completed(module,args,kwargs,out):
        if args[0].shape[1]!=1:return  # Complete historical/re-prime batches are not generated frames.
        z=out[0][:,-1].argmax(-1);image=codec.decode(z)
        frames.append(image);reward.append(out[1][:,-1]);end.append(out[2][:,-1])
        if image.is_cuda:torch.cuda.synchronize(image.device)
        h=len(frames)
        if h in (1,4,8,16,32):milestones[str(h)]=time.perf_counter()-tick
        return None
    hook=model.register_forward_hook(completed,with_kwargs=True)
    try:tokens,logits,trace=rollout(model,initial_ids,actions,future_actions.shape[1],cached=True)
    finally:hook.remove();model.meter=old_meter
    if len(frames)!=future_actions.shape[1]:raise RuntimeError('Every and only completed future block must decode once')
    return dict(tokens=tokens,frames=torch.stack(frames,1),reward_logits=torch.stack(reward,1),end_logits=torch.stack(end,1),
                logits=logits,trace=trace,milestone_seconds=milestones,total_seconds=time.perf_counter()-tick,
                initial_RGB_frames=5,source_future_inputs=0,generated_RGB_encoder_feedback=0)

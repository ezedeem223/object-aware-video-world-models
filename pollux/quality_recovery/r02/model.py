"""Bound native R3 warm start and decoder-only trainable interface.

No Torch import, checkpoint load, model construction or inference on import.
Functions are called only after exact full-stage authority in the GPU worker.
"""
import hashlib
from pathlib import Path
from . import R3_STATE_SHA,R3_WEIGHTS_SHA


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def set_mode(codec,training):
    # Explicitly handle any top-level train() propagation, including FSQ buffers.
    codec.train(training);codec.encoder.eval();codec.fsq.eval();codec.decoder.train(training)
    if any(m.training for m in codec.encoder.modules()) or any(m.training for m in codec.fsq.modules()):
        raise ValueError('Frozen encoder and quantizer stay in eval mode')


def frozen_snapshot(codec):
    from ..d2c2.training import state_digest
    return dict(encoder=state_digest(codec.encoder),FSQ_buffers=state_digest(codec.fsq))


def assert_partition(codec,optimizer=None):
    import torch
    frozen=list(codec.encoder.parameters())+list(codec.fsq.parameters())
    trained=list(codec.decoder.parameters())
    if sum(p.numel() for p in codec.parameters())!=1293254 or sum(p.numel() for p in trained)!=739203:
        raise ValueError('Original full architecture and exact decoder trainable partition')
    if sum(p.numel() for p in codec.encoder.parameters())!=554051:raise ValueError('Entire encoder including its learned projection frozen')
    if any(p.requires_grad or p.grad is not None for p in frozen):raise ValueError('Zero encoder/FSQ gradient ownership')
    if not all(p.requires_grad for p in trained):raise ValueError('All original decoder parameters remain trainable')
    if any(m.training for m in codec.encoder.modules()) or any(m.training for m in codec.fsq.modules()):raise ValueError('Frozen modes changed')
    fstor={v.untyped_storage().data_ptr() for v in list(codec.encoder.parameters())+list(codec.encoder.buffers())+list(codec.fsq.buffers()) if v.numel()}
    dstor={v.untyped_storage().data_ptr() for v in list(codec.decoder.parameters())+list(codec.decoder.buffers()) if v.numel()}
    if fstor&dstor:raise ValueError('No writable storage alias across frozen/trainable partitions')
    if optimizer is not None:
        op=[p for g in optimizer.param_groups for p in g['params']]
        if len(op)!=len(trained) or {id(p) for p in op}!={id(p) for p in trained}:raise ValueError('Decoder-only optimizer membership')
    if any(v.dtype!=torch.float32 for v in codec.parameters()):raise ValueError('FP32 full capacity unchanged')
    return dict(total_parameters=1293254,encoder_parameters=554051,trainable_parameters=739203,
                frozen_gradients_empty=True,shared_frozen_trainable_storage=False,encoder_eval=True,FSQ_eval=True)


def decoder_path(codec):
    import torch
    from torch import nn
    class IntegerDecoder(nn.Module):
        def __init__(self):
            super().__init__();self.decoder=codec.decoder;self.fsq=codec.fsq
        def train(self,mode=True):
            super().train(mode);self.fsq.eval();return self
        def forward(self,ids):
            if ids.dtype!=torch.int64 or ids.ndim!=3 or ids.shape[1:]!=(8,8):raise ValueError('Ordinary int64 B8x8 production IDs')
            if torch.is_inference(ids):raise ValueError('Inference-mode tensor must not cross decoder training boundary')
            if codec.meter:codec.meter.reserve('D2_decoder_forwards')
            return self.decoder(self.fsq.inverse(ids))
    wrapper=IntegerDecoder();wrapper.train(True)
    if sum(p.numel() for p in wrapper.parameters() if p.requires_grad)!=739203:raise ValueError('Only native decoder in DDP')
    return wrapper


def fresh_optimizer(codec):
    import torch
    groups=[dict(params=[p for p in codec.decoder.parameters() if p.ndim>=2],weight_decay=.01),
            dict(params=[p for p in codec.decoder.parameters() if p.ndim<2],weight_decay=0.)]
    opt=torch.optim.AdamW(groups,lr=2e-5,betas=(.9,.999),eps=1e-8,foreach=False)
    if opt.state:raise ValueError('No historical or disposable optimizer moments')
    assert_partition(codec,opt)
    return opt


def frozen_encode(codec,x):
    import torch
    if any(p.requires_grad or p.grad is not None for p in codec.encoder.parameters()):raise ValueError('Frozen encoder graph/gradient defect')
    if any(m.training for m in codec.encoder.modules()) or codec.fsq.training:raise ValueError('Frozen mode defect before encode')
    with torch.no_grad():
        _,ids=codec.encode(x)
    ids=ids.detach().to(dtype=torch.int64)
    if torch.is_inference(ids):raise ValueError('Ordinary no_grad integer IDs required')
    return ids


def warm_start(resources,meter,device,rank=0):
    import random
    import numpy as np
    import torch
    from ..d2c2.codec import D2
    from ..d2c2.pipeline import model_on_device
    from ..d2c2.training import state_digest
    from .gpu_runtime import absolute,ModelMeter
    if resources.get('scope')!='R02_ONE_COMPLETE_R4_EXECUTION':raise PermissionError('No R4 model loading under setup-only authority')
    path=absolute(resources['R3_weights_only_path'])
    if file_sha(path)!=R3_WEIGHTS_SHA:raise ValueError('Exact original R3 weights-only file')
    torch.manual_seed(20261128);np.random.seed(20261128);random.seed(20261128)
    codec=model_on_device(D2,ModelMeter(meter,'R4'),device)
    meter.reserve('R3_weights_only_loads')
    state=torch.load(path,map_location='cpu',weights_only=True)
    codec.load_state_dict(state,strict=True);del state
    if state_digest(codec)!=R3_STATE_SHA:raise ValueError('Native R3 complete state digest, not just file hash')
    codec.encoder.requires_grad_(False);codec.fsq.requires_grad_(False);codec.decoder.requires_grad_(True)
    set_mode(codec,True);receipt=assert_partition(codec);receipt['frozen_digests']=frozen_snapshot(codec)
    receipt['initial_full_state_sha']=R3_STATE_SHA
    torch.manual_seed(20261128+1009*rank)
    return codec,decoder_path(codec),receipt

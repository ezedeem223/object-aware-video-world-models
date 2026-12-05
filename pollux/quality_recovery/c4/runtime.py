"""Prospective C4 runtime: reuse pinned C3 configuration and tested IO meter.

No Torch import or device work occurs before the separately authorized
numerical worker calls these functions. No inherited grant is reused.
"""
from pathlib import Path
import sys

from ..c3.contract import Meter as NativeMeter, ModelMeter, absolute, fp, write
from ..c3.runtime import configure


class Meter(NativeMeter):
    """Native model compatibility names map to explicitly declared C4 counts."""
    def reserve(self, key, n=1):
        if key.startswith('C3_'):
            key = 'C4_'+key[3:]
        return super().reserve(key, n)

    def check(self, *, force=False):
        super().check(force=force)
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            # Real allocator high-water values include transient full paired
            # graph activations that a periodic RSS sample can miss. They
            # exclude non-PyTorch allocations and are labeled accordingly.
            self.peak['CUDA_allocator_max_reserved']=torch.cuda.max_memory_reserved()
            self.peak['CUDA_allocator_max_allocated']=torch.cuda.max_memory_allocated()


def build_dynamics(resources, meter, device, *, warm_start=True):
    import torch
    from ..d2c2.dynamics import C2
    from ..d2c2.training import state_digest
    from .attention import Arguments
    meter.reserve('C4_model_initializations')
    with torch.device(device):
        model = C2(ModelMeter(meter))
    model = model.to(device)
    if sum(p.numel() for p in model.parameters()) != 937221:
        raise ValueError('Entire unchanged original frame-parallel dynamics')
    meter.attention_audits.append(Arguments(model, meter))
    model.register_forward_hook(lambda module, args, result: meter.reserve('C4_forward_successes'))
    meter.reserve('C4_model_initialization_successes')
    if warm_start:
        path = absolute(resources['C3_warm_weights_path'])
        if fp(path) != resources['C3_warm_weights_identity']:
            raise PermissionError('Exact actual C3 terminal safe weights before deserialization')
        meter.reserve('C4_warm_weights_loads')
        value = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(value, strict=True)
        del value
        if state_digest(model) != resources['C3_warm_state_sha256']:
            raise ValueError('C4 initial weights equal the actual accepted C3 final tensor state')
        meter.reserve('C4_warm_weights_load_successes')
    return model


def load_codec(resources, meter, device):
    import torch
    from ..c3 import R4_STATE_SHA, R4_WEIGHTS_SHA
    from ..d2c2.codec import D2
    from ..d2c2.training import state_digest
    from ..r02.model import frozen_snapshot
    path = absolute(resources['codec_weights_path'])
    if fp(path)['sha256'] != R4_WEIGHTS_SHA:
        raise PermissionError('Exact qualified R4 safe weights')
    meter.reserve('R4_model_initializations')
    with torch.device(device):
        codec = D2(ModelMeter(meter))
    meter.reserve('R4_weights_only_loads')
    value = torch.load(path, map_location='cpu', weights_only=True)
    codec.load_state_dict(value, strict=True)
    del value
    codec = codec.to(device).eval().requires_grad_(False)
    if state_digest(codec) != R4_STATE_SHA or frozen_snapshot(codec) != resources['frozen_encoder_FSQ']:
        raise ValueError('Original exact R4 weights, buffers, encoder and FSQ')
    if sum(p.numel() for p in codec.parameters()) != 1293254:
        raise ValueError('Entire qualified codec capacity preserved')
    meter.reserve('R4_weights_only_load_successes')
    original_encode, original_quantized = codec.encode, codec.decode_quantized

    def encode(*args, **kwargs):
        value = original_encode(*args, **kwargs)
        meter.reserve('R4_encoder_successes')
        return value

    def decode_quantized(*args, **kwargs):
        value = original_quantized(*args, **kwargs)
        # Every actual decoder call passes here, including hard-equivalent
        # paired B2 and unchanged native B1 inference. Do not confuse calls
        # with frame occurrences or miss the differentiable input route.
        meter.reserve('R4_decoder_successes')
        meter.reserve('R4_decoded_frame_occurrences', value.shape[0])
        return value

    codec.encode, codec.decode_quantized = encode, decode_quantized
    return codec


def assert_partition(dynamics, codec):
    from ..c3.training import assert_partition as original
    original(dynamics, codec)


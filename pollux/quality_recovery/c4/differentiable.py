"""Prospective C4 full-gradient, hard-forward training path.

This module must be imported/called only after a separately verified C4
neural execution grant. The CPU source-only packet DOES NOT authorize it.
No experiment, model factory, weight load or operation runs on definition.

The unchanged production C2/Session remain the inference implementation.
Here the same native equations use functional K/V storage so earlier graphs
remain connected. Runtime parity and late-to-early gradients are NOT_MEASURED
until the exact prepriced affected numerical reference is actually executed.
"""
from contextlib import contextmanager
from dataclasses import dataclass


@contextmanager
def deterministic_training_path(model, codec):
    """Eval/dropout=0 changes module modes, never autograd or RNG state."""
    import torch
    if not torch.is_grad_enabled():
        raise ValueError("C4 paired path requires enabled autograd, not inference_mode/no_grad")
    if codec.training or any(p.requires_grad or p.grad is not None for p in codec.parameters()):
        raise ValueError("Exact R4 must already be frozen and eval")
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        yield
    finally:
        # Preserve every incoming module flag, including deliberately scoped
        # submodules; calling model.train() would overwrite such flags.
        for module, mode in modes:
            module.training = mode


@dataclass(frozen=True)
class GraphCache:
    keys: tuple
    values: tuple
    valid: object
    blocks: int


def inverse_table(codec):
    """Exact native FSQ[8,8,8] inverse, 512x3, never numeric ID distances."""
    import torch
    if codec.training or any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Frozen qualified R4 required")
    ids = torch.arange(512, device=codec.fsq.basis.device, dtype=torch.int64)
    digits = (ids[:, None]//codec.fsq.basis[None]) % codec.fsq.levels[None]
    result = (digits.to(torch.float32)-4)/codec.fsq.half_width[None]
    if result.shape != (512, 3) or result.requires_grad or not bool(torch.isfinite(result).all()):
        raise ValueError("Finite fixed inverse table only")
    return result


def hard_embedding(logits, table):
    """Selected-row embedding plus exactly-zero differentiable correction.

    Dense surrogate is detached with respect to the learned embedding table;
    selected rows retain their normal hard-index embedding gradient.
    """
    import torch
    from torch.nn import functional as F
    if logits.dtype != torch.float32 or table.dtype != torch.float32 or logits.shape[-1] != 512:
        raise ValueError("FP32 K512 straight-through path")
    ids = logits.argmax(-1)
    probabilities = F.softmax(logits, dim=-1)  # Fixed temperature exactly one.
    soft = probabilities @ table.detach()
    if not bool(torch.isfinite(soft).all()):
        raise FloatingPointError("Nonfinite surrogate cannot form an exact-zero correction")
    selected = F.embedding(ids, table)
    embedded = selected+(soft-soft.detach())
    return ids, embedded, probabilities


def hard_quantized(ids, probabilities, lookup):
    import torch
    if lookup.shape != (512, 3) or lookup.requires_grad or lookup.dtype != torch.float32:
        raise ValueError("Exact frozen FP32 FSQ table")
    if probabilities.shape[:-1] != ids.shape or ids.shape[-1] != 64:
        raise ValueError("Complete raster visual grid")
    soft = probabilities @ lookup
    if not bool(torch.isfinite(soft).all()):
        raise FloatingPointError("Nonfinite quantized surrogate")
    selected = lookup[ids]
    q = selected+(soft-soft.detach())
    return q.transpose(-1, -2).reshape(-1, 3, 8, 8)


def empty_cache(model, batch):
    import torch
    device = model.token.weight.device
    valid = torch.empty((batch, 0), dtype=torch.bool, device=device)
    return GraphCache(tuple(None for _ in model.blocks),
                      tuple(None for _ in model.blocks), valid, 0)


def _native_stride_view(value, total):
    """Keep the native B,4,1300,32 storage geometry without in-place writes.

    Padding is a functional tensor operation. The sliced view remains
    graph-connected and matches the frozen production cache's row strides.
    It is counted in the full paired graph's actual memory/timing reference.
    """
    from torch.nn import functional as F
    if not 0 < total <= 1300:
        raise ValueError("Original twenty complete cache blocks")
    full = F.pad(value, (0, 0, 0, 1300-total))
    return full[:, :, :total]


def cached_forward(model, visual_embeddings, actions, cache, *, meter, valid=None):
    """One complete-block forward, equivalent native equations, no replay.

    No target, mask for supervision, source future or action tape is accepted.
    The mask here is solely the original causal attention validity mask.
    """
    import torch
    from torch.nn import functional as F
    from ..d2c2.dynamics import block_mask
    if not torch.is_grad_enabled() or model.training or any(m.training for m in model.modules()):
        raise ValueError("Deterministic eval modules with enabled full autograd")
    if visual_embeddings.ndim != 4 or visual_embeddings.shape[2:] != (64, 128):
        raise ValueError("B,T,64,128 native visual embeddings")
    b, t = actions.shape
    if (visual_embeddings.shape[:2] != (b, t) or actions.dtype != torch.int64
            or visual_embeddings.dtype != torch.float32 or not 1 <= t <= 20
            or cache.blocks+t > 20):
        raise ValueError("Exact native dtype and complete-block capacity")
    if cache.valid.shape != (b, cache.blocks):
        raise ValueError("Same two-arm batch/cache ownership")
    valid = torch.ones((b, t), dtype=torch.bool, device=actions.device) if valid is None else valid.bool()
    if valid.shape != (b, t):
        raise ValueError("Native per-block input validity")
    action = torch.where(valid, actions, torch.zeros_like(actions))
    if bool((action < 0).any() | (action > 5).any()):
        raise ValueError("Exactly six native actions")
    meter.reserve("paired_transformer_forwards")
    start, stop = cache.blocks, cache.blocks+t
    key_valid = torch.cat((cache.valid, valid), dim=1)
    z = visual_embeddings*valid[:, :, None, None]
    x = torch.cat((z, model.action(action)[:, :, None]), dim=2)
    x = x+model.spatial_type.weight[None, None]+model.temporal(
        torch.arange(start, stop, device=actions.device))[None, :, None]
    query_valid = valid.repeat_interleave(65, dim=1)
    x = model.dropout(x.reshape(b, t*65, 128))*query_valid[:, :, None]
    mask = block_mask(key_valid, start, t)
    keys, values = [], []
    for number, block in enumerate(model.blocks):
        q, k, v = block.qkv(block.ln1(x)).chunk(3, -1)
        q = q.reshape(b, t*65, 4, 32).transpose(1, 2)
        k = k.reshape(b, t*65, 4, 32).transpose(1, 2)
        v = v.reshape(b, t*65, 4, 32).transpose(1, 2)
        if cache.keys[number] is not None:
            k = torch.cat((cache.keys[number], k), dim=-2)
            v = torch.cat((cache.values[number], v), dim=-2)
        k, v = _native_stride_view(k, stop*65), _native_stride_view(v, stop*65)
        # New tuple entries retain previous K/V graphs. No tensor is detached,
        # indexed-written, rewrapped, re-encoded or passed through NumPy.
        keys.append(k)
        values.append(v)
        meter.reserve("paired_attention_calls")
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            dropout_p=0., is_causal=False)
        x = x+block.drop(block.proj(y.transpose(1, 2).reshape(b, t*65, 128)))
        x = x+block.mlp(block.ln2(x))
        x = x*query_valid[:, :, None]
    h = model.norm(x).reshape(b, t, 65, 128)
    outputs = (model.token_head(h[:, :, :64]), model.reward_head(h[:, :, 64]),
               model.end_head(h[:, :, 64]))
    if not all(bool(torch.isfinite(value).all()) for value in outputs):
        raise FloatingPointError("All native paired-path readouts finite")
    return outputs, GraphCache(tuple(keys), tuple(values), key_valid, stop)


class PairedSession:
    """Training-only two-arm session; receives exactly one current action."""
    def __init__(self, model, codec, observed_ids, historical_actions, *, meter, lookup):
        import torch
        if observed_ids.shape != (2, 5, 64) or historical_actions.shape != (2, 4):
            raise ValueError("One same-parent pair, both real arms co-located")
        if observed_ids.dtype != historical_actions.dtype or observed_ids.dtype != torch.int64:
            raise ValueError("Native int64 input IDs/actions")
        if bool((observed_ids < 0).any() | (observed_ids > 511).any()):
            raise ValueError("Valid R4 observed prefix")
        if not torch.equal(observed_ids[0], observed_ids[1]) or not torch.equal(historical_actions[0], historical_actions[1]):
            raise ValueError("Exact common five observations/four actions")
        self.model, self.codec, self.meter, self.lookup = model, codec, meter, lookup
        self.cache = empty_cache(model, 2)
        self.current = model.token(observed_ids[:, 4])
        _, self.cache = cached_forward(model, model.token(observed_ids[:, :4]),
            historical_actions, self.cache, meter=meter)
        self.step_index = 0

    def step(self, current_actions):
        import torch
        if current_actions.shape != (2,) or current_actions.dtype != torch.int64 or self.step_index >= 16:
            raise ValueError("Two current native actions only; fixed maximal H16")
        outputs, cache = cached_forward(self.model, self.current[:, None],
            current_actions[:, None], self.cache, meter=self.meter)
        logits, reward, end = (x[:, -1] for x in outputs)
        ids, feedback, probabilities = hard_embedding(logits, self.model.token.weight)
        q = hard_quantized(ids, probabilities, self.lookup)
        self.meter.reserve("paired_decoder_forwards")
        rgb = self.codec.decode_quantized(q)
        if not rgb.requires_grad or not bool(torch.isfinite(rgb).all()):
            raise FloatingPointError("Frozen decoder output must retain its finite differentiable input path")
        self.cache, self.current = cache, feedback
        self.step_index += 1
        self.meter.reserve("paired_arm_generated_frames", 2)
        top = logits.topk(2, dim=-1).values
        return dict(ids=ids, logits=logits, rgb=rgb, reward_logits=reward, end_logits=end,
            minimum_argmax_gap=(top[..., 0]-top[..., 1]).min(),
            h=self.step_index, cache_blocks=cache.blocks,
            source_future_used=False, deterministic_dropout=0.)


def run_pair(model, codec, observed_ids, historical_actions, action_driver, *, meter, lookup):
    """Driver alone owns the tape; no supervision is passed into generation."""
    import torch
    if action_driver.ndim != 2 or action_driver.shape[0] != 2 or not 1 <= action_driver.shape[1] <= 16:
        raise ValueError("One registered two-arm tape with its actual event horizon")
    with deterministic_training_path(model, codec):
        session = PairedSession(model, codec, observed_ids, historical_actions, meter=meter, lookup=lookup)
        frames = [session.step(action_driver[:, j]) for j in range(action_driver.shape[1])]
    names = ("ids", "logits", "rgb", "reward_logits", "end_logits")
    result = {name: torch.stack([f[name] for f in frames], dim=1) for name in names}
    result['argmax_gaps'] = torch.stack([f['minimum_argmax_gap'] for f in frames])
    # Isolated, explicitly priced late-only gradient diagnostics need the
    # original nodes used by feedback, not a new view of stacked logits.
    # Retaining references does not create another trajectory or detach it.
    result['intermediate_logits'] = [f['logits'] for f in frames]
    result['intermediate_RGB'] = [f['rgb'] for f in frames]
    result['trace'] = [{k: f[k] for k in ('h', 'cache_blocks', 'source_future_used', 'deterministic_dropout')} for f in frames]
    return result

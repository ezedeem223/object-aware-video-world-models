"""Observe actual C4 native/paired SDPA calls without another forward."""
from collections import Counter
from ..c3.contract import write

_ACTIVE_LAYER = None


class Arguments:
    def __init__(self, model, meter):
        from torch.nn import functional as F
        self.model, self.meter = model, meter
        self.original = F.scaled_dot_product_attention
        self.counts, self.closed = Counter(), False
        self.hooks = []
        for index, block in enumerate(model.blocks):
            def mark(module, args, index=index, block=block):
                global _ACTIVE_LAYER
                _ACTIVE_LAYER = (self, index, block.training)
            self.hooks.append(block.qkv.register_forward_pre_hook(mark))

        def observed(query, key, value, *args, **kwargs):
            global _ACTIVE_LAYER
            active = _ACTIVE_LAYER
            mine = active is not None and active[0] is self
            if mine:
                import torch
                if query.ndim != 4 or query.shape[1] != 4 or query.shape[-1] != 32:
                    raise ValueError('Unchanged four-head,d32 C4 attention shape')
                expected = .1 if active[2] else 0.
                mask = kwargs.get('attn_mask')
                if (kwargs.get('dropout_p') != expected or kwargs.get('is_causal') is not False
                        or mask is None or mask.dtype != torch.bool or model.training != active[2]):
                    raise ValueError('Actual C4 dropout/mode and explicit block-causal Boolean mask')
                self.counts[model.training, expected, query.shape[-2], key.shape[-2],
                    bool(torch.is_grad_enabled())] += 1
            try:
                return self.original(query, key, value, *args, **kwargs)
            finally:
                if mine:
                    _ACTIVE_LAYER = None

        self.wrapped = observed
        F.scaled_dot_product_attention = observed

    def close(self, index):
        global _ACTIVE_LAYER
        from torch.nn import functional as F
        if self.closed:
            return
        if F.scaled_dot_product_attention is not self.wrapped:
            raise ValueError('Unexpected mutation of bound attention implementation')
        F.scaled_dot_product_attention = self.original
        for hook in self.hooks:
            hook.remove()
        if _ACTIVE_LAYER is not None and _ACTIVE_LAYER[0] is self:
            _ACTIVE_LAYER = None
        self.closed = True
        write(self.meter.output/f'ACTUAL_C4_SDPA_ARGUMENTS_{index}.json', dict(
            status='ACTUAL_C4_NATIVE_AND_FUNCTIONAL_CACHE_ARGUMENTS_OBSERVED',
            observations=[dict(training=k[0], dropout_p=k[1], query_positions=k[2],
                key_positions=k[3], grad_enabled=k[4], calls=v,
                boolean_True_means_allowed=True, is_causal=False)
                for k,v in self.counts.items()], extra_neural_calls=0, backend_changed=False))

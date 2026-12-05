"""Observe actual existing SDPA arguments without another neural invocation."""
from collections import Counter
from .contract import write


class Arguments:
    def __init__(self,model,meter):
        from torch.nn import functional as F
        self.model,self.meter=model,meter
        self.original=F.scaled_dot_product_attention
        self.counts=Counter();self.closed=False
        def observed(query,key,value,*args,**kwargs):
            # The frozen R4 CNN also has attention; this specifically identifies
            # the native four-head,d32 C3 operation without intercepting its
            # numerical implementation or changing the selected backend.
            if query.ndim==4 and query.shape[1]==4 and query.shape[-1]==32:
                expected=.1 if self.model.training else 0.
                mask=kwargs.get('attn_mask')
                if kwargs.get('dropout_p')!=expected or kwargs.get('is_causal') is not False:
                    raise ValueError('Actual production C3 SDPA dropout/causality mismatch')
                import torch
                if mask is None or mask.dtype!=torch.bool:
                    raise ValueError('Explicit Boolean block mask required')
                self.counts[(self.model.training,expected,query.shape[-2],key.shape[-2])]+=1
            return self.original(query,key,value,*args,**kwargs)
        self.wrapped=observed
        F.scaled_dot_product_attention=observed

    def close(self,index):
        from torch.nn import functional as F
        if self.closed:return
        if F.scaled_dot_product_attention is not self.wrapped:
            raise ValueError('Unexpected mutation of the observed production attention path')
        F.scaled_dot_product_attention=self.original;self.closed=True
        write(self.meter.output/f'ACTUAL_SDPA_ARGUMENTS_{index}.json',dict(
            status='ACTUAL_COUNTED_C3_FORWARD_ARGUMENTS_OBSERVED',
            observations=[dict(training=k[0],dropout_p=k[1],query_positions=k[2],
                key_positions=k[3],calls=v,boolean_True_means_allowed=True,is_causal=False)
                for k,v in self.counts.items()],extra_neural_calls=0,
            backend_changed=False,model_objective_changed=False))


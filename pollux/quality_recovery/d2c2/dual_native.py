"""Native distributed primitives lifted unchanged from the sealed v7 profile.

No Torch import occurs until a separately authorized numerical worker calls
these factories. The preserved single-device production files are unchanged.
"""

def make_step(meter, device):
    import torch
    import torch.distributed as dist
    from contextlib import nullcontext
    from .losses import d2_loss, c2_loss
    from . import training as tr
    def step(ddp, opt, batch, kind):
        model = ddp.module
        valid = batch['valid'] if kind == 'C2' else None
        local_n = len(batch['tokens'] if kind == 'C2' else batch['rgb'])
        numerator = [int(valid.sum())] if kind == 'C2' else [local_n, int((batch['visible'].bool() & batch['ball_mask'].flatten(1).any(1)).sum())]
        denominator = torch.tensor(numerator, device=device, dtype=torch.int64)
        dist.all_reduce(denominator)
        denominators = denominator.tolist()
        if denominators[0] <= 0:
            raise ValueError('Globally invalid batch cannot update')
        micro = 4 if kind == 'D2' else 1
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for begin in range(0, local_n, micro):
            end = min(begin + micro, local_n)
            sync = nullcontext() if end == local_n else ddp.no_sync()
            with sync:
                if kind == 'D2':
                    pred, _ = ddp(batch['rgb'][begin:end])
                    loss = 2 * d2_loss(pred, batch['rgb'][begin:end], batch['ball_mask'][begin:end], batch['visible'][begin:end], tuple(denominators))
                else:
                    outputs = ddp(batch['tokens'][begin:end], batch['actions'][begin:end], valid[begin:end])
                    loss = 2 * c2_loss(outputs, batch['tokens'][begin:end, 1:], batch['reward_labels'][begin:end], batch['terminated'][begin:end], valid[begin:end], batch['cell_mask'][begin:end], denominators=denominators[0])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite distributed loss; stop both ranks')
                meter.reserve(kind + '_backward_calls')
                loss.backward()
                total += float(loss.detach())
        norm = tr.finite_step(model, opt, meter, kind)
        value = torch.tensor(total, dtype=torch.float64, device=device)
        dist.all_reduce(value)
        return dict(loss=float(value) / 2, gradient_norm=norm, global_denominators=denominators)
    return step


def make_rank_rng(rank):
    import torch
    import numpy as np
    import random
    def rng():
        return dict(torch=torch.get_rng_state().clone(), numpy=np.random.get_state(), python=random.getstate(), cuda_local=torch.cuda.get_rng_state(rank).clone(), rank=rank)
    def restore_rng(value):
        if value['rank'] != rank:
            raise ValueError('RNG state is rank-owned')
        torch.set_rng_state(value['torch'])
        np.random.set_state(value['numpy'])
        random.setstate(value['python'])
        torch.cuda.set_rng_state(value['cuda_local'], rank)
    return rng, restore_rng

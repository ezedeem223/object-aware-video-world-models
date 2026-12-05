"""One synchronized C4 update, preserving two outer forwards and one clip.

Definitions only. Caller must establish fresh exact C4 neural authority,
source admission, operation/time/memory caps and the pinned runtime first.
No collective is hidden in a variable-horizon branch loop.
"""
from contextlib import nullcontext


def optimizer(dynamics):
    from ..d2c2.training import optimizer as original
    if sum(p.numel() for p in dynamics.parameters()) != 937221:
        raise ValueError('Original full C3 dynamics capacity, bare original parameter names')
    opt = original(dynamics)
    for group in opt.param_groups:
        group['lr'] = 3e-5
    if opt.state:
        raise ValueError('C4 starts fresh AdamW moments, never resumes closed C3 moments')
    return opt


def local_pair_denominators(source):
    """Metadata-only counts from this already-admitted source pair."""
    import torch
    from . import OBJECTS
    from .objectives import AUXILIARY_DENOMINATORS
    p = source['valid_pixels'].bool()
    obj = source['object_pixels'].bool() & p[:, :, None]
    paired = source['paired_object_pixels'].bool() & p.all(0)[:, None]
    h = int(source['event_h'])
    counts = dict(rollCE=int(bool(source['valid_cells'].all())),
        rollRGB=int(bool(p.flatten(2).any(-1).any())),
        delta_ball=int(bool(source['anchor_ball_pixels'].any())))
    for i, name in enumerate(OBJECTS):
        counts['roll_'+name] = int(bool(obj[:, :, i].any()))
        if i:
            counts['delta_'+name] = int(bool(paired[:, i].any()))
        counts['pairID_'+name] = int(bool(source['pairID_cells'][:, i].any()))
        counts['time_'+name] = int(bool((obj[:, 1:, i] & p[:, :-1]).any())) if h > 1 else 0
    if set(counts) != set(AUXILIARY_DENOMINATORS):
        raise ValueError('Every independent auxiliary denominator declared')
    return counts


def make_step(meter, device, *, before_clip=None):
    import torch
    import torch.distributed as dist
    from .objectives import AUXILIARY_DENOMINATORS
    world = dist.get_world_size()
    if world != 2:
        raise ValueError('Two active ranks with original effective batch four')
    flag = torch.ones((), dtype=torch.int32, device=device)

    def agree(ok, label):
        flag.fill_(int(bool(ok)))
        meter.reserve('control_all_reduces')
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if not int(flag):
            raise FloatingPointError('Shared C4 stop: '+label)

    def step(ddp, opt, batch, *, global_update, paired=None):
        expected_pair = global_update % 16 == 0
        valid_shape = (batch['tokens'].shape == (2, 21, 64)
            and batch['actions'].shape == batch['valid'].shape == (2, 20)
            and batch['object_cells'].shape == (2, 20, 3, 64)
            and batch['object_eligible'].shape == (2, 20, 3)
            and (paired is not None) == expected_pair)
        agree(valid_shape, 'complete source-aligned ordinary batch and common paired cadence')
        values = [int(batch['valid'].sum())]
        values += [int((batch['object_eligible'][:, :, o] & batch['valid']).sum()) for o in range(3)]
        local_pairs = local_pair_denominators(paired['source']) if paired else {k: 0 for k in AUXILIARY_DENOMINATORS}
        values += [local_pairs[k] for k in AUXILIARY_DENOMINATORS]
        denominators = torch.tensor(values, dtype=torch.int64, device=device)
        meter.reserve('source_denominator_all_reduces')
        dist.all_reduce(denominators)
        counts = denominators.cpu().tolist()
        agree(counts[0] > 0 and all(n >= 0 for n in counts), 'global source-only denominators fixed before backwards')
        pair_counts = dict(zip(AUXILIARY_DENOMINATORS, counts[4:]))
        if paired:
            paired = dict(paired, global_pairs=pair_counts)
        opt.zero_grad(set_to_none=True)
        records = []
        for microstep in range(2):
            part = {k: v[microstep:microstep+1] for k, v in batch.items()}
            active_pair = paired if microstep == 1 else None
            okay, result, error = True, None, None
            with ddp.no_sync() if microstep == 0 else nullcontext():
                try:
                    result = ddp(part, object_cells=part['object_cells'],
                        object_eligible=part['object_eligible'], native_frames=counts[0],
                        object_frames=tuple(counts[1:4]), paired=active_pair)
                    okay = bool(torch.isfinite(result['loss']))
                except Exception as exc:
                    okay, error = False, type(exc).__name__
                agree(okay, 'finite complete base/auxiliary forward'+(' '+error if error else ''))
                meter.reserve('backwards')
                # An asynchronous backward failure is propagated directly to
                # the bounded parent supervisor. Do not enter a mismatched
                # new collective while the peer reducer is still blocked.
                result['loss'].backward()
                meter.reserve('backward_successes')
            records.append(dict(loss=float(result['loss'].detach()),
                native_C3=float(result['base']['native_C3'].detach()),
                object_terms={k: float(v.detach()) for k, v in result['base']['object_terms'].items()},
                auxiliary_terms={k: float(v.detach()) for k, v in result['auxiliary']['terms'].items()}
                    if result['auxiliary'] is not None else None))
            del result
        model = ddp.module.dynamics
        parameters = list(model.parameters())
        agree(all(p.grad is not None and bool(torch.isfinite(p).all() & torch.isfinite(p.grad).all())
            for p in parameters), 'finite synchronized dynamics gradients')
        if any(p.requires_grad or p.grad is not None for p in ddp.module.codec.parameters()):
            raise ValueError('Frozen R4 never enters optimization')
        if before_clip is not None:
            before_clip(model)
        meter.reserve('clips')
        norm = torch.nn.utils.clip_grad_norm_(parameters, 10., error_if_nonfinite=False)
        agree(bool(torch.isfinite(norm)), 'finite single synchronized clipping operation')
        success = False
        try:
            meter.reserve('optimizer_attempts')
            opt.step()
            meter.reserve('optimizer_physical_successes')
            success = True
        except Exception:
            pass
        agree(success, 'both physical rank optimizer operations completed')
        meter.reserve('committed_global_steps')
        # Scalars are local DDP-compensated contributions. They are summed
        # and divided by world for the global log; they are not reweighted in
        # the optimization or confused with independent global updates.
        fields = ['loss', 'native_C3', 'ball', 'player', 'opponent']
        aux_names = list(records[1]['auxiliary_terms'] or {})
        local = [sum(row['loss'] for row in records), sum(row['native_C3'] for row in records)]
        local += [sum(row['object_terms'][name] for row in records) for name in fields[2:]]
        local += [records[1]['auxiliary_terms'][name] for name in aux_names]
        scalars = torch.tensor(local, dtype=torch.float64, device=device)
        meter.reserve('metric_all_reduces')
        dist.all_reduce(scalars)
        scalars /= world
        logged = dict(zip(fields+['aux_'+k for k in aux_names], scalars.cpu().tolist()))
        return dict(logged, global_update=global_update, paired=expected_pair,
            pair_id=paired['pair_id'] if paired else None,
            pair_event=paired['pair_event'] if paired else None,
            local_h=paired['h'] if paired else None, global_native_frames=counts[0],
            global_object_frames=counts[1:4], global_pair_counts=pair_counts,
            preclip_gradient_norm=float(norm), clip_threshold=10.,
            clipped=bool(norm > 10.), physical_rank_optimizer_successes=1,
            committed_global_successes=1, ordinary_outer_forwards=2, backwards=2,
            auxiliary_extra_optimizer_operations=0, auxiliary_accumulation_divisor=1)
    return step

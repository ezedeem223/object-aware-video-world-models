"""C4-only full continuation and safe weights, never edited C3 metadata."""
import copy
from pathlib import Path


def save(path, dynamics, optimizer, cursor, rank_states, extra, *, meter):
    import torch
    from ..d2c2.training import state_digest
    from ..c3.contract import fp, write
    path = Path(path)
    if cursor not in (0, 16384, 32768) or path.exists():
        raise ValueError('Only fresh registered C4 zero/midpoint/final checkpoints')
    expected = {0:'C4_INITIAL', 16384:'C4_MIDPOINT', 32768:'C4_FINAL'}[cursor]
    if path.stem != expected or [s['rank'] for s in rank_states] != [0, 1]:
        raise ValueError('Actual two-rank C4 checkpoint identity and independently owned RNG states')
    updates = cursor//4
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in dynamics.parameters()):
        raise ValueError('No nonfinite state can be exported as a completed C4 checkpoint')
    value = dict(schema='C4_V12_FULL_STATE_V1', kind='C4', config=dynamics.config,
        model=copy.deepcopy(dynamics.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
        rank_rng_states=rank_states, cursor=cursor, successful_global_updates=updates,
        pair_event_cursor=updates//16, pair_occurrences_total=2*(updates//16),
        model_training=dynamics.training, precision='FP32', scaler=None, extra=extra)
    meter.reserve('C4_full_checkpoint_saves')
    torch.save(value, path)
    receipt = dict(identity=fp(path), state_sha=state_digest(dynamics), cursor=cursor,
        successful_global_updates=updates, pair_event_cursor=updates//16,
        pair_occurrences_total=2*(updates//16), actual_rank_rng_streams=[0,1], extra=extra)
    write(path.with_suffix('.receipt.json'), receipt)
    safe = path.with_name(expected+'_WEIGHTS_ONLY.pt')
    if safe.exists():
        raise ValueError('Safe weights never overwrite an original endpoint')
    meter.reserve('C4_weights_only_saves')
    torch.save(dynamics.state_dict(), safe)
    write(safe.with_suffix('.receipt.json'), dict(identity=fp(safe), state_sha=receipt['state_sha'],
        successful_global_updates=updates, source_full_checkpoint=receipt['identity']))
    return receipt


def restore(path, dynamics, optimizer, rank, restore_rng, *, meter, expected_extra):
    import torch
    from ..d2c2.training import state_digest
    from ..d2c2.state_compare import compare_exact
    from ..d2c2.dual_native import make_rank_rng
    from ..c3.contract import fp, read
    path = Path(path)
    receipt = read(path.with_suffix('.receipt.json'))
    if fp(path) != receipt['identity'] or rank not in (0,1):
        raise PermissionError('Exact trusted C4 full checkpoint required before deserialization')
    meter.reserve('C4_full_checkpoint_loads')
    value = torch.load(path, map_location='cpu', weights_only=False)
    if (value['schema'] != 'C4_V12_FULL_STATE_V1' or value['kind'] != 'C4'
            or value['config'] != dynamics.config or value['precision'] != 'FP32'
            or value['scaler'] is not None or value['extra'] != expected_extra):
        raise ValueError('Original C4 architecture, source/codec/schedule and exact active authority')
    cursor = value['cursor']
    if (cursor not in (0,16384,32768) or value['successful_global_updates'] != cursor//4
            or value['pair_event_cursor'] != cursor//64
            or value['pair_occurrences_total'] != 2*(cursor//64)):
        raise ValueError('No hidden ordinary or auxiliary cursor advance')
    dynamics.load_state_dict(value['model'], strict=True)
    optimizer.load_state_dict(value['optimizer'])
    dynamics.train(value['model_training'])
    expected_optimizer = copy.deepcopy(value['optimizer'])
    device = next(dynamics.parameters()).device
    for state in expected_optimizer['state'].values():
        for key, tensor in state.items():
            if torch.is_tensor(tensor) and key != 'step':
                state[key] = tensor.to(device)
    optimizer_comparison = compare_exact(expected_optimizer, optimizer.state_dict())
    restore_rng(value['rank_rng_states'][rank])
    actual_rng, _ = make_rank_rng(rank)
    rng_comparison = compare_exact(value['rank_rng_states'][rank], actual_rng())
    if not optimizer_comparison['equal'] or not rng_comparison['equal']:
        raise ValueError('Exact optimizer tensor placement and rank-owned RNG continuation')
    if state_digest(dynamics) != receipt['state_sha']:
        raise ValueError('Exact retained model restored before next source draw')
    return value, dict(status='C4_EXACT_MODEL_OPTIMIZER_RNG_AND_TWO_SCHEDULE_CURSOR_RESTORE',
        optimizer_exact=optimizer_comparison, RNG_exact=rng_comparison,
        model_state_sha=receipt['state_sha'], cursor=cursor,
        pair_event_cursor=value['pair_event_cursor'], no_extra_optimizer_operation=True)

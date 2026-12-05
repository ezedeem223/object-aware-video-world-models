"""Prospective C4 initialize/head/tail role, after exact main authority.

This module contains no provider launcher and runs nothing on definition.
The completed source-only grant cannot invoke any of these numerical roles.
"""
from pathlib import Path
import json
import time

from ..c3.contract import absolute, fp, read, write


def checkpoint_lineage(resources):
    return dict(resource_identity=resources['self_identity'],
        protocol_identity=resources['input_identities'][resources['protocol_path']],
        C4_source_terminal_identity=resources['C4_source_terminal_identity'],
        C3_warm_weights_identity=resources['C3_warm_weights_identity'],
        C3_warm_state_sha256=resources['C3_warm_state_sha256'],
        codec_state_sha=resources['codec_state_sha'],
        cache_identity=resources['input_identities'][resources['cache_path']],
        base_schedule_identity=resources['input_identities'][resources['schedule_path']],
        paired_schedule_sha256=resources['paired_schedule_sha256'],
        role_nonces=resources['role_nonces'],
        candidate='ONE_C4_V12_WARM_START_WITH_FRESH_ADAMW')


def ranked(resources, meter, bridge, device, role, rank, root, output):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from torch.nn.parallel import DistributedDataParallel as DDP
    from ..d2c2.dual_native import make_rank_rng
    from ..d2c2.training import state_digest, stack_windows
    from .runtime import build_dynamics, load_codec, assert_partition
    from .learning import optimizer, make_step
    from .envelope import build_envelope
    from .differentiable import inverse_table
    from .checkpoint import save, restore
    root, output = Path(root), Path(output)
    if role not in ('initialize', 'fit_head', 'fit_tail'):
        raise PermissionError('Only one zero checkpoint and the two registered C4 halves')
    dist.init_process_group('nccl', init_method=(root/(role+'_FILESTORE')).as_uri(),
        rank=rank, world_size=2, timeout=timedelta(seconds=30), device_id=device)
    curve = timings = None
    try:
        model = build_dynamics(resources, meter, device, warm_start=role == 'initialize')
        opt = optimizer(model)
        rng, restore_rng = make_rank_rng(rank)
        if role == 'initialize':
            # Exact accepted C3 terminal parameters, new empty C4 optimizer.
            # No old C3 optimizer/cursor or diagnostic state is imported.
            model.train()
            ddp = DDP(model, device_ids=[rank], broadcast_buffers=False,
                static_graph=False, find_unused_parameters=False, gradient_as_bucket_view=False)
            torch.manual_seed(resources['seed']+1009*rank)
            identities, states = [None, None], [None, None]
            meter.reserve('state_gathers', 2)
            dist.all_gather_object(identities, state_digest(model))
            dist.all_gather_object(states, rng())
            if identities[0] != identities[1] or identities[0] != resources['C3_warm_state_sha256'] or opt.state:
                raise ValueError('Exact shared warm-start state, fresh optimizer and actual new rank RNGs')
            if rank == 0:
                save(root/'C4_INITIAL.pt', model, opt, 0, states,
                    checkpoint_lineage(resources), meter=meter)
            meter.reserve('barriers')
            dist.barrier()
            return dict(status='C4_ACTUAL_WARM_ZERO_CREATED_WITH_FRESH_OPTIMIZER', rank=rank,
                model_state_sha=identities[rank], successful_global_updates=0,
                pair_event_cursor=0, optimizer_entries=0,
                actual_Torch_rank_seed=resources['seed']+1009*rank)
        codec = load_codec(resources, meter, device)
        assert_partition(model, codec)
        envelope = build_envelope(model, codec, meter=meter, lookup=inverse_table(codec)).train()
        ddp = DDP(envelope, device_ids=[rank], broadcast_buffers=False,
            static_graph=False, find_unused_parameters=False, gradient_as_bucket_view=False)
        checkpoint = root/('C4_INITIAL.pt' if role == 'fit_head' else 'C4_MIDPOINT.pt')
        value, restored = restore(checkpoint, model, opt, rank, restore_rng,
            meter=meter, expected_extra=checkpoint_lineage(resources))
        begin, stop = (0, 16384) if role == 'fit_head' else (16384, 32768)
        if value['cursor'] != begin or value['pair_event_cursor'] != begin//64:
            raise ValueError('Both ordinary and paired cursors restored exactly at the registered boundary')
        if role == 'fit_tail':
            accepted = read(absolute(resources['head_acceptance_path']))
            if (accepted['status'] != 'HEAD4096_SEALED_ACCEPTED_FOR_C4_TAIL'
                    or accepted['midpoint_identity'] != fp(checkpoint)
                    or accepted['resource_identity'] != resources['self_identity']):
                raise PermissionError('Tail imports only the actually inspected accepted C4 head4096')
        write(output/'RESTORATION.json', restored)
        envelope.train()
        # Last state-changing setup before the first new draw. No profile,
        # diagnostic, target-based checkpoint choice or extra update follows.
        restore_rng(value['rank_rng_states'][rank])
        step = make_step(meter, device)
        curve = (output/'TRAINING_CURVE.log').open('xb', buffering=0)
        timings = (output/'UPDATE_TIMINGS.log').open('xb', buffering=0)
        cursor = begin
        while cursor < stop:
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            update = cursor//4+1
            global_rows = bridge.schedule[cursor:cursor+4]
            local_rows = global_rows[rank*2:rank*2+2]
            batch = stack_windows([bridge.window(i) for i in local_rows])
            batch = {k: v.to(device) for k,v in batch.items()}
            paired = bridge.pair(update, rank, device=device) if update % 16 == 0 else None
            values = step(ddp, opt, batch, global_update=update, paired=paired)
            cursor += 4
            row = dict(global_cursor=cursor, logical_global_update=update, rank=rank,
                local_row_indices=list(map(int, local_rows)),
                original_component=bridge.schedule_record['batches'][update-1]['component'],
                source_pair_id=paired['pair_id'] if paired else None,
                actual_registered_h=paired['h'] if paired else None,
                learning_rates=[g['lr'] for g in opt.param_groups], **values)
            meter.check()
            torch.cuda.synchronize(device)
            row['actual_update_seconds_before_curve_write'] = time.perf_counter()-tick
            curve.write((json.dumps(row, allow_nan=False)+'\n').encode())
            timings.write((json.dumps(dict(event_id=f'C4_{role}_{update}',
                rank=rank, global_update=update, global_cursor=cursor,
                kind='paired_full' if paired else 'ordinary_only',
                seconds=time.perf_counter()-tick, complete_global_effective_update=True,
                global_batch=4, ordinary_microsteps_per_rank=2, precision='FP32',
                full_autograd_and_all_losses=True, horizon=paired['h'] if paired else None),
                allow_nan=False)+'\n').encode())
        if (meter.counts['optimizer_physical_successes'] != 4096
                or meter.counts['committed_global_steps'] != 4096
                or meter.counts['paired_source_pairs'] != 256):
            raise ValueError('Exactly4096 committed updates and256 fixed pair events per rank and half')
        assert_partition(model, codec)
        if state_digest(codec) != resources['codec_state_sha']:
            raise ValueError('R4 remains exactly unchanged after all native/paired backwards')
        identities, states = [None, None], [None, None]
        meter.reserve('state_gathers', 2)
        dist.all_gather_object(identities, state_digest(model))
        dist.all_gather_object(states, rng())
        if identities[0] != identities[1]:
            raise ValueError('Exact C4 model replica consistency at retained endpoint')
        if rank == 0:
            path = root/('C4_MIDPOINT.pt' if role == 'fit_head' else 'C4_FINAL.pt')
            save(path, model, opt, cursor, states, checkpoint_lineage(resources), meter=meter)
        meter.reserve('barriers')
        dist.barrier()
        return dict(status='C4_RETAINED_HALF_COMPLETE', role=role, rank=rank,
            cursor=cursor, successful_total_global_updates=cursor//4,
            successful_global_updates_this_half=4096, physical_rank_optimizer_successes=4096,
            pair_events_this_half=256, pair_event_cursor=cursor//64,
            model_state_sha=identities[0], exact_replica_match=True,
            restored=restored, ordinary_dropout=.1, paired_dropout=0., precision='FP32',
            additional_unplanned_updates=0, frozen_R4_unchanged=True)
    finally:
        if curve:
            curve.close()
        if timings:
            timings.close()
        if dist.is_initialized():
            dist.destroy_process_group()

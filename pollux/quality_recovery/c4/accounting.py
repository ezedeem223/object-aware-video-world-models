"""Exact prospective neural counts from the once-admitted frozen schedule.

Pure metadata arithmetic; no source arrays or numerical model execution.
Actual counters must later match successes, not these proposed maxima.
"""
from collections import Counter


def retained_counts(events):
    if len(events)!=512 or [e['global_update'] for e in events]!=list(range(16,8193,16)):
        raise ValueError('All original512 paired events, no substitute schedule')
    values={}
    for role,start in (('fit_head',0),('fit_tail',256)):
        for rank in (0,1):
            subset=events[start:start+256]
            h=sum(e['rank_pairs'][rank]['horizon'] for e in subset)
            if any(e['rank_pairs'][rank]['rank']!=rank or not 1<=e['rank_pairs'][rank]['horizon']<=16 for e in subset):
                raise ValueError('Each real source arm pair stays on its registered rank')
            values[role,rank]=dict(C4_forwards=8192,ordinary_outer_forwards=8192,
                paired_transformer_forwards=256+h,paired_decoder_forwards=h,
                R4_decoder_forwards=h,R4_decoded_frame_occurrences=2*h,
                backwards=8192,optimizer_physical_successes=4096,
                committed_global_steps=4096,paired_source_pairs=256,
                paired_arm_generated_frames=2*h,paired_target_frame_reads=2*h)
    total=Counter()
    for counts in values.values():total.update(counts)
    if total['paired_arm_generated_frames']!=16804:
        raise ValueError('Actual measured exposure16804, not the larger theoretical upper')
    return dict(per_rank_role=[dict(role=k[0],rank=k[1],counts=v) for k,v in values.items()],
        total=dict(total),logical_global_updates=8192,physical_rank_optimizer_operations=16384,
        summed_rank_commit_credits_are_not_independent_global_updates=True)


def fixed_nonretained_counts():
    # Source-shape fixture: warm graph, one target-perturbation repeat,
    # one separate nondegenerate scratch graph, two paired solo references.
    # Every paired trajectory is prime4 +16 current actions, B2.
    solo=dict(C4_forwards=64,paired_transformer_forwards=85,
        paired_decoder_forwards=80,R4_decoder_forwards=128,
        R4_decoded_frame_occurrences=224,backwards=8,
        isolated_VJP_calls=5,optimizer_physical_successes=2)
    each_rank=dict(C4_forwards=12,paired_transformer_forwards=51,
        paired_decoder_forwards=48,R4_decoder_forwards=48,
        R4_decoded_frame_occurrences=96,backwards=12,
        optimizer_physical_successes=6)
    evaluation=dict(C4_forwards=55*45+7+20,R4_decoder_forwards=1760,
        R4_decoded_frame_occurrences=1760,scientific_H32_requests=55,teacher_window_forwards=80)
    demo=dict(C4_forwards=45,R4_decoder_forwards=32,R4_decoded_frame_occurrences=32,
        R4_encoder_forwards=2,demo_H32_requests=1)
    total=Counter(solo);total.update(each_rank);total.update(each_rank)
    total.update(evaluation);total.update(demo)
    return dict(diagnostic_single=solo,diagnostic_dual_each_rank=each_rank,
        evaluate_final=evaluation,demo=demo,total=dict(total),
        proposed_complete_DDP_global_disposable_events=6,
        complete_timing_events_by_kind=dict(ordinary_only=3,paired_full=3),
        rank_timing_observations=12,physical_disposable_optimizer_operations=14,
        CPU_leaf_VJP_calls=8,retained_diagnostic_updates=0,
        new_scientific_or_demo_H32_requests=56,new_scientific_or_demo_frames=1792)

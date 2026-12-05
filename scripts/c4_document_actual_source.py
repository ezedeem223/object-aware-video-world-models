"""Document the completed sealed source pass; no arrays/models/provider IO."""
from datetime import datetime, timezone
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pollux.quality_recovery.c4.source_admission import read, write, fp

CFG = ROOT/'configs/quality_recovery/c4_20261203_r1'
REPORT = ROOT/'reports/quality_recovery/c4_20261203'
SOURCE = ROOT/'.cache/quality_recovery/c4_20261203_r1/source01'


def table(rows, fields):
    return '\n'.join(['| '+' | '.join(fields)+' |', '| '+' | '.join('---' for _ in fields)+' |']+
        ['| '+' | '.join(str(r.get(k, 'UNDEFINED')).replace('|', '\\|') for k in fields)+' |' for r in rows])


def main():
    terminal, seal = read(SOURCE/'TERMINAL.json'), read(SOURCE/'FINAL_SEAL.json')
    assert fp(SOURCE/'FINAL_SEAL.json') == terminal['seal']
    assert terminal['verified'] is True and seal['process_group_closed'] is True
    actual = read(SOURCE/'C4_SOURCE_ADMISSION_RESULT.json')
    verification = read(SOURCE/'C4_SOURCE_INDEPENDENT_SAVED_VERIFICATION.json')
    assert fp(SOURCE/'C4_SOURCE_ADMISSION_RESULT.json') == verification['result_identity']
    assert actual['required_support_failures'] == []
    worker = read(SOURCE/'WORKER_RESULT.json')
    packet = read(CFG/'SOURCE_SETUP_RESOURCE_PACKET.json')
    assert terminal['whole_seconds'] <= packet['hard_seconds']
    assert all(value <= packet['caps'][name] for name, value in worker['counts'].items())
    assert terminal['output_file_SHA256_passes'] <= packet['caps']['output_file_SHA256_passes']
    assert all(value == 0 for key, value in packet['forbidden'].items())
    sources = []
    for name in ('differentiable.py', 'objectives.py', 'envelope.py', 'data.py', 'learning.py'):
        p = ROOT/'pollux/quality_recovery/c4'/name
        b = p.read_bytes()
        ast.parse(b.decode('utf-8'), filename=str(p))
        sources.append(dict(path=p.relative_to(ROOT).as_posix(), **fp(p),
            syntax='PARSED', neural_execution='NOT_RUN', numerical_validity='NOT_MEASURED'))
    write(CFG/'C4_NUMERICAL_IMPLEMENTATION_PREPARATION.json', dict(
        status='FIVE_NUMERICAL_SOURCE_MODULES_PREPARED_SYNTAX_ONLY', files=sources,
        model_loads=0, neural_forwards=0, autograd_calls=0, optimizer_updates=0,
        actual_source_admission='VERIFIED', future_neural_grant='NOT_GRANTED',
        full_gradient_viability='NOT_MEASURED', DDP_equivalence='NOT_MEASURED',
        warm_start_parity='NOT_MEASURED', practical_speed_and_memory='NOT_MEASURED'))
    status_path = REPORT/'C4_CURRENT_STATUS.json'
    previous = status_path.read_bytes()
    with (REPORT/'C4_STATUS_BEFORE_ACTUAL_SOURCE_ADMISSION.json').open('xb') as f:
        f.write(previous)
    status = dict(status='C4_SOURCE_ADMISSION_COMPLETE_NEURAL_EXECUTION_NOT_GRANTED',
        UTC=datetime.now(timezone.utc).isoformat(), source_packet_identity=fp(CFG/'SOURCE_SETUP_RESOURCE_PACKET.json'),
        source_terminal=terminal, source_verification=verification,
        C4_design_adopted=True, source_owner_grant='GRANTED_AND_ONE_ATTEMPT_COMPLETE',
        actual_public_software_assertions=55, actual_private_source_admission='VERIFIED',
        C4_neural_calls=0, C4_autograd_calls=0, C4_retained_updates=0,
        C4_provider_calls=0, C4_numerical_source_modules_prepared=5,
        C4_numerical_validation='NOT_RUN', C4_scientific_quality='NOT_MEASURED',
        source_required_support=actual['nonempty_required_support'],
        new_auxiliary_arm_frame_occurrences=actual['actual_auxiliary_generated_frame_occurrences'],
        direct_evaluation_pair_overlap='39_OF_39_EXPOSED_TRAIN_FEASIBILITY_ONLY',
        C3_closed_negative=True, C0_default=True, R4_adopted=True,
        next='Finish complete exact neural implementation/call/resource binding before separately requesting activation authority')
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    old_check = CFG/'C4_SOURCE_PREPARATION_CURRENT_CHECK.json'
    with (CFG/'pregrant_history/PRE_SOURCE_CURRENT_CHECK_ORIGINAL.json').open('xb') as f:
        f.write(old_check.read_bytes())
    current_check = dict(status='C4_SOURCE_GRANT_COMPLETED_WITH_SEALED_VERIFIED_SUPPORT_NEURAL_NOT_GRANTED',
        packet_identity=fp(CFG/'SOURCE_SETUP_RESOURCE_PACKET.json'), source_terminal_identity=fp(SOURCE/'TERMINAL.json'),
        source_seal_identity=terminal['seal'], code_was_validated_at_source_start=True,
        model_calls=0, numerical_modules_prepared_not_executed=5)
    old_check.write_text(json.dumps(current_check, indent=2)+'\n', encoding='utf-8')
    exposures = []
    for p in actual['pair_exposures']:
        exposures.append(dict(pair=p['pair_id'], **{k:p[k] for k in ('kind','family','root_id','parent','horizon','occurrences')},
            pairID_ball=p['support_per_occurrence']['pairID'][0],
            pairID_player=p['support_per_occurrence']['pairID'][1],
            pairID_opponent=p['support_per_occurrence']['pairID'][2],
            temporal_ball=p['support_per_occurrence']['temporal'][0],
            temporal_player=p['support_per_occurrence']['temporal'][1],
            temporal_opponent=p['support_per_occurrence']['temporal'][2]))
    parts = ['# Pollux C4 v1.2: complete current evidence through actual source admission',
        'Prepared 3 December 2026, Asia/Riyadh. **The exact corrected source-only computation was explicitly approved and completed once. All required source terms have lawful nonempty support. No C4 model was loaded, called or trained. No GPU/provider call occurred.** This is current evidence, not a new outline or a scientific model-success claim.',
        '## Actual owner authority and complete execution',
        f"The owner approved the corrected packet SHA-256 `{fp(CFG/'SOURCE_SETUP_RESOURCE_PACKET.json')['sha256']}` with the exact reply recorded in `owner_decisions/SOURCE_SETUP_REPLY_20261203.md`. This adopts the prospective v1.2/N1-N9 design and permits source admission only. Earlier ungranted proposals and their code/decision histories remain preserved. The actual single parent-owned Windows job finished in {terminal['whole_seconds']:.9f} seconds against 300, with no retry, live worker or unclosed process group. All 104 before/after input hashes, four existing source/cache array mappings, 22,343 owner checks, 19,246 canonical window checks and 19,291 actual owner-view checks completed. The native source result's internal pending-saved-verification label is its historical producer status; the separate saved verifier and terminal confirm completion.",
        '## Actual support, repeats and source information limits',
        f"All 39 original pairs (31 positive/eight null) were admitted. The frozen auxiliary schedule has 512 global paired events, 1,024 pair occurrences and 2,048 arms. The actual sum of event horizons is **{actual['actual_auxiliary_generated_frame_occurrences']:,} arm-frame occurrences**, not the conservative 32,768 maximum. All original pairs receive exposure; no source or outcome-based replacement was used. The counts below are source supervision/exposure, not gradients, independent samples or improved control.",
        table([dict(term=k, ball=v[0], player=v[1], opponent=v[2]) for k,v in actual['nonempty_required_support'].items()], ['term','ball','player','opponent']),
        'PairID counts are scheduled eligible cell occurrences; temporal counts are eligible arm/object-step occurrences; signed-delta counts are eligible pair/object-step or ball-anchor occurrences. These denominators differ and must not be compared as if they were one quantity.',
        'All 39 evaluation pairs are directly eligible for the training auxiliary. This is explicitly supervised developmental evaluation, **TRAIN_FEASIBILITY_ONLY**, with 100% exact pair overlap. Any subsequent successful A8 would not establish held-out generalization.',
        table(actual['observable_history_ambiguity'], ['scope','canonical_input_groups','canonical_arm_step_records','arm_step_occurrences','repeated_input_groups','conflicting_observable_groups','conflicting_group_cells','modal_correct_occurrences','valid_cell_occurrences','finite_sample_deterministic_modal_accuracy_ceiling']),
        'There were 498 unique canonical arm-step records and 498 distinct complete observable input keys. Thus the unique scope has no repeated-key comparison group and no observed alias collision. The finite-multiset modal value 1.0 is vacuous on these unique keys; it proves neither physical-state identifiability nor achievable generalization or successful optimization. Repetition of the same 498 keys in the frozen schedule adds exposure, not independent evidence. Same-state pre-divergence comparisons are zero in these tables; original exact parent-state/prefix and action-clock receipts provide the separate lineage proof.',
        '## Full ordinary schedule object support and independent loss mass',
        table(actual['base_object_exposure'], ['category','object','window_occurrences','valid_transitions','eligible_transitions','unknown_transitions','known_empty_transitions','marked_cells','source_changed_marked_cells','source_persistent_marked_cells','old_location_cells','new_location_cells','old_only_cells','new_only_cells','old_and_new_cells','normalized_object_loss_mass_rational','normalized_object_loss_mass','fixed_half_coefficient_weight_mass','global_zero_eligible_batches_for_this_object']),
        'Normalized masses use the full four-window effective-batch eligible-frame count, independently for each object. They are source loss-weight arithmetic, not measured parameter-gradient contribution. Empty/unknown support does not transfer its coefficient to another object.',
        '## Every original pair and its frozen exposure',
        table(exposures, ['pair','kind','family','root_id','parent','horizon','occurrences','pairID_ball','pairID_player','pairID_opponent','temporal_ball','temporal_player','temporal_opponent']),
        'Per-occurrence columns describe that original pair once; `occurrences` records its fixed repeated schedule weight. Full clock, branch, core-knowledge and cell lists remain in the sealed `C4_PAIRED_SOURCE_SUPPORT.json`.',
        '## Actual operations and memory',
        table([dict(operation=k, actual=v, cap=packet['caps'][k]) for k,v in worker['counts'].items()], ['operation','actual','cap']),
        f"The complete closure recorded {terminal['output_file_SHA256_passes']} output hash passes against 20. Parent and child each verified all 98 bound source/producer code files. Worker sampled working-set maximum: {worker['memory_samples']['working_set_bytes']:,} bytes; Windows-reported process peak working set: {worker['memory_samples']['peak_working_set_bytes']:,} bytes; sampled private commit maximum: {worker['memory_samples']['private_commit_bytes']:,} bytes. Worker limit remained 2 GiB and supervisor 128 MiB. Samples are not continuous private-memory maxima. All new outputs remained inside 256 MiB. This CPU pass consumes no GPU reservation and does not refund any older allocation.",
        '## Numerical implementation prepared, with no neural validation yet',
        table(sources, ['path','bytes','sha256','syntax','neural_execution','numerical_validity']),
        'The prepared training path uses immutable graph-connected cache tensors, exact hard selected embeddings plus an exactly-zero soft surrogate, the fixed FSQ inverse table and frozen R4 decoder with gradients to its input. It implements all ten N6 auxiliary components, source-only denominators, the two ordinary outer DDP forwards and one synchronized clipping/optimizer operation. Syntax parsing is the only new check on these numerical modules. Full-horizon gradient flow, shared action credit/cancellation, hard-output parity, reducer equivalence, exact scheduled checkpoint continuation, actual time/memory and every C4 quality endpoint remain **NOT_MEASURED**. No source-only permission was used to import Torch, load a model or call these functions.',
        '## Complete current outstanding boundary',
        'Complete the exact numerical reference, controller, checkpoint, evaluation, transport and role-budget binding before seeking a separately bounded complete neural-route grant. Existing source results and the frozen schedule must be reused. The proposed two-allocation 24,000-device-second C4 route and cumulative 88,146.832 remain prospective, not approved or measured live quota. No transfer, Kaggle launch, retained training, automatic retry or C5 is implied. The prior 64,146.832 planning account remains preserved. C3 remains NO_UPGRADE, R4 remains adopted and C0 remains the presentation default.',
        '## Existing sealed source artifacts',
        table([dict(path='C4 source01/'+name, **identity) for name,identity in seal['files'].items()], ['path','bytes','sha256']),
        f"Actual source seal SHA-256: `{terminal['seal']['sha256']}`. Saved result SHA-256: `{verification['result_identity']['sha256']}`. Frozen pair schedule SHA-256: `{verification['paired_schedule_identity']['sha256']}`. Full source table SHA-256: `{verification['paired_source_support_identity']['sha256']}`.",
        '## Complete preceding review and resource decision, preserved as historical context',
        'The following is the complete review written before the source approval. Its NOT_GRANTED and pending-source statements describe that earlier point; the actual source result above supersedes those current-status statements, while its scientific limits and future neural boundary remain operative.',
        (REPORT/'C4_SCIENTIFIC_REVIEW_AND_EXACT_SOURCE_DECISION_EN.md').read_text(encoding='utf-8')]
    target = REPORT/'C4_COMPLETE_CURRENT_EVIDENCE_EN.md'
    with target.open('x', encoding='utf-8', newline='\n') as f:
        f.write('\n\n'.join(parts)+'\n')
    write(REPORT/'C4_SOURCE_ADMISSION_ACTUAL_COMPLETION_RECEIPT.json', dict(status=status['status'],
        source_terminal=fp(SOURCE/'TERMINAL.json'), actual_source_seal=terminal['seal'],
        current_report=target.relative_to(ROOT).as_posix(), current_report_identity=fp(target),
        actual_qualified_pairs=39, actual_auxiliary_arm_frame_occurrences=16804,
        model_calls=0, retained_updates=0, numerical_grant='NOT_GRANTED'))
    print(json.dumps(dict(status=status['status'], seconds=terminal['whole_seconds'],
        pairs=39, auxiliary_arm_frames=16804, current_report=target.relative_to(ROOT).as_posix(),
        current_report_identity=fp(target), numerical_validation='NOT_RUN')))


if __name__ == '__main__':
    main()

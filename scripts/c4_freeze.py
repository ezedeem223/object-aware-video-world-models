# Sanitized operator template; exact executed private version is retained in the owner archive.
"""Freeze the existing C4 v1.2 implementation and exact proposed resources.

Not another outline, grant or experiment. Existing source-array, model and
baseline identities are reused from actual seals; those bytes are NOT read or
rehashed here. Only code, Markdown and existing JSON evidence are inspected.
"""
import ast
from datetime import datetime,timezone
from decimal import Decimal
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from pollux.quality_recovery.c3.contract import read,write,fp
from pollux.quality_recovery.c4.authority import MAIN_SCOPE
from pollux.quality_recovery.c4 import OUTLINE_SHA256
from pollux.quality_recovery.c4.accounting import retained_counts,fixed_nonretained_counts
from scripts.c4_preparation_software import code_files

CFG=ROOT/'configs/quality_recovery/c4_20261203_r1'
BASE=ROOT/'.cache/quality_recovery/c4_20261203_r1'
REPORT=ROOT/'reports/quality_recovery/c4_20261203'
SOURCE=BASE/'source01'
C3=ROOT/'.cache/quality_recovery/c3_20261130_r1/recovery01/main01'
rel=lambda p:Path(p).relative_to(ROOT).as_posix()
GiB=1024**3;MiB=1024**2


def _caps(role,counts):
    """Finite caps per physical worker; actual successes are journaled later."""
    c=dict(sha256_file_passes=768,protected_read_opens=2048,protected_write_opens=20000,
        source_array_maps=4,C4_support_array_maps=5,training_window_reads=0,
        ordinary_object_support_windows=0,paired_source_pairs=0,paired_target_frame_reads=0,
        C4_model_initializations=0,C4_model_initialization_successes=0,
        C4_warm_weights_loads=0,C4_warm_weights_load_successes=0,
        C4_forwards=0,C4_forward_successes=0,ordinary_outer_forwards=0,
        paired_transformer_forwards=0,paired_attention_calls=0,paired_decoder_forwards=0,
        paired_arm_generated_frames=0,R4_model_initializations=0,
        R4_weights_only_loads=0,R4_weights_only_load_successes=0,
        R4_encoder_forwards=0,R4_encoder_successes=0,R4_decoder_forwards=0,R4_decoder_successes=0,
        R4_decoded_frame_occurrences=0,backwards=0,backward_successes=0,isolated_VJP_calls=0,
        CPU_leaf_VJP_calls=0,CPU_synthetic_base_objective_evaluations=0,clips=0,optimizer_attempts=0,optimizer_physical_successes=0,
        committed_global_steps=0,control_all_reduces=0,source_denominator_all_reduces=0,
        metric_all_reduces=0,state_gathers=0,barriers=0,disposable_checkpoint_saves=0,
        disposable_checkpoint_loads=0,C4_full_checkpoint_saves=0,C4_full_checkpoint_loads=0,
        C4_weights_only_saves=0,C4_weights_only_loads=0,
        all512_FSQ_contracts=0,generated_steps=0,scientific_H32_requests=0,
        teacher_window_forwards=0,uncached_reference_comparisons=0,demo_H32_requests=0)
    c.update(counts)
    c['C4_forward_successes']=c['C4_forwards']
    c['paired_attention_calls']=4*c['paired_transformer_forwards']
    c['R4_decoder_successes']=c['R4_decoder_forwards']
    c['R4_encoder_successes']=c['R4_encoder_forwards']
    c['backward_successes']=c['backwards']
    c['clips']=c['optimizer_attempts']=c['optimizer_physical_successes']
    if role=='initialize':
        c.update(source_array_maps=0,C4_support_array_maps=0,
            C4_model_initializations=1,C4_model_initialization_successes=1,
            C4_warm_weights_loads=1,C4_warm_weights_load_successes=1,
            state_gathers=2,barriers=1,C4_full_checkpoint_saves=1,C4_weights_only_saves=1)
    elif role=='tensor_checks':
        c.update(source_array_maps=0,C4_support_array_maps=0,CPU_leaf_VJP_calls=8,CPU_synthetic_base_objective_evaluations=4)
    elif role=='saved_verify':
        c.update(training_window_reads=160,ordinary_object_support_windows=160)
    else:
        c.update(C4_model_initializations=2 if role=='diagnostic_single' else 1,
            C4_model_initialization_successes=2 if role=='diagnostic_single' else 1,
            R4_model_initializations=1,R4_weights_only_loads=1,R4_weights_only_load_successes=1)
    if role in ('fit_head','fit_tail'):
        c.update(training_window_reads=8192,ordinary_object_support_windows=8192,
            control_all_reduces=7*4096,source_denominator_all_reduces=4096,
            metric_all_reduces=4096,state_gathers=2,barriers=1,
            C4_full_checkpoint_loads=1,C4_full_checkpoint_saves=1,C4_weights_only_saves=1)
    if role in ('diagnostic_single','diagnostic_dual'):
        c.update(C4_warm_weights_loads=1,C4_warm_weights_load_successes=1)
    if role=='diagnostic_single':
        c.update(ordinary_outer_forwards=8,paired_arm_generated_frames=160,
            training_window_reads=4,ordinary_object_support_windows=4,
            paired_source_pairs=1,paired_target_frame_reads=32,
            disposable_checkpoint_saves=2,generated_steps=32,all512_FSQ_contracts=1)
    if role=='diagnostic_dual':
        c.update(ordinary_outer_forwards=12,paired_arm_generated_frames=96,
            training_window_reads=12,ordinary_object_support_windows=12,
            paired_source_pairs=3,paired_target_frame_reads=96,
            control_all_reduces=42,source_denominator_all_reduces=6,
            metric_all_reduces=6,committed_global_steps=6,
            disposable_checkpoint_saves=2,disposable_checkpoint_loads=4,
            state_gathers=1,barriers=2)
    if role=='evaluate_final':
        c.update(training_window_reads=80,ordinary_object_support_windows=80,
            C4_full_checkpoint_loads=1,generated_steps=1760,uncached_reference_comparisons=7)
    if role=='demo':c.update(C4_weights_only_loads=1,generated_steps=32)
    return c


def freeze():
    if (CFG/'C4_MAIN_RESOURCE_PACKET.json').exists():
        raise PermissionError('Freeze once; preserve any original identity and disclose a surgical correction separately')
    checks=sorted((BASE/'preparation').glob('PUBLIC_COMPLETE_ROUTE_SOFTWARE_*.json'))[-1]
    software=read(checks)
    if software['status']!='C4_COMPLETE_NON_NEURAL_SOFTWARE_CHECKS_PASS':
        raise PermissionError('Actual current non-neural checks before candidate freeze')
    files=code_files()
    identities={rel(p):fp(p) for p in files}
    if identities!=software['checked_file_identities']:
        raise PermissionError('Every final source file must match the actual last software check')
    source_packet=read(CFG/'SOURCE_SETUP_RESOURCE_PACKET.json')
    original_source_binding=read(ROOT/source_packet['code_binding_path'])
    for name,want in original_source_binding['files'].items():
        if fp(ROOT/name)!=want:raise PermissionError('No closed source-admission implementation change: '+name)
    c3_binding=read(ROOT/'configs/quality_recovery/c3_20261130_r1/C3_TAIL_RECOVERY2_LIVE_CODE_BINDING.json')
    for name,want in c3_binding['files'].items():
        if fp(ROOT/name)!=want:raise PermissionError('No immutable validated C3 implementation edit: '+name)
    terminal=read(SOURCE/'TERMINAL.json');source_seal=read(SOURCE/'FINAL_SEAL.json')
    if terminal['status']!='C4_SOURCE_ADMISSION_VERIFIED_RETAINED_NOT_GRANTED' or not terminal['verified']:
        raise PermissionError('Actual completed source-only grant and sealed supports')
    events=read(SOURCE/'C4_AUXILIARY_PAIRED_SCHEDULE.json')['events']
    paired=read(SOURCE/'C4_PAIRED_SOURCE_SUPPORT.json')['pairs']
    fixture_event,fixture_rank=next((e,p) for e in events for p in e['rank_pairs'] if p['horizon']==16)
    fixture_pair=next(p for p in paired if p['pair_id']==fixture_rank['pair_id'])
    if any(all(x['horizon']==16 for x in e['rank_pairs']) for e in events):
        raise ValueError('Actual source fixture assumption changed; do not silently reclassify exposure')
    original=read(ROOT/'configs/quality_recovery/c3_20261130_r1/C3_TAIL_RECOVERY2_LIVE_RESOURCE_PACKET.json')
    base_schedule=read(ROOT/original['schedule_path'])
    retained=retained_counts(events);extra=fixed_nonretained_counts()
    proto=dict(status='IMPLEMENTATION_OF_ADOPTED_C4_V12_NOT_AN_OUTLINE_OR_GRANT',
        outline_sha256=OUTLINE_SHA256,candidate='ONE_C4_WARM_START_FULL_CAPACITY',
        architecture='Unchanged C3/R4:937221 dynamics +1293254 codec',
        warm_state_sha='6c978cfb4257d33703c867e5bc13e344a1ace860b755008a20e424334db0ed1d',
        seed=20261203,Torch_rank_seeds=[20261203,20262212],precision='FP32',
        optimizer=dict(kind='Original AdamW grouping/decay',lr=.00003,betas=[.9,.999],eps=1e-8,
            foreach=False,initial_moments='EMPTY',clip=10.),
        retained_updates=8192,scheduled_continuation=4096,global_batch=4,rank_local_batch=2,
        ordinary_microbatch=1,ordinary_accumulations=2,ordinary_dropout=.1,paired_dropout=0.,
        base_schedule_sha256=original['input_identities'][original['schedule_path']]['sha256'],
        paired_schedule_sha256=source_seal['files']['C4_AUXILIARY_PAIRED_SCHEDULE.json']['sha256'],
        pairs=39,positive_pairs=31,null_pairs=8,pair_events=512,pair_occurrences=1024,
        auxiliary_arm_frame_occurrences=16804,retained_physical_counts=retained,
        extra_explicit_counts=extra,ordinary_object_terms=['ball','player','opponent'],
        base='L_C3+.50*CE_ball+.50*CE_player+.50*CE_opponent',
        auxiliary='rollCE+rollRGB+rollBall+.50rollPlayer+.50rollOpponent+2deltaBall+deltaPlayer+.50deltaOpponent+pairID+.50temporal',
        total='base+2*auxiliary only every16th retained update',
        pairID='One-nat independent per-arm hinges, equal three-object mean, source-only eligibility',
        temporal='Signed consecutive generated RGB differences vs true source; j2..h, equal three-object mean',
        frozen_R4_input_gradients_enabled=True,full_BPTT=True,checkpoint_recomputation=False,
        same_two_outer_DDP_forwards=True,auxiliary_inside_second_forward=True,
        first_no_sync_encloses_forward_and_backward=True,find_unused_parameters=False,static_graph=False,
        baseline='Sealed actual C3 final after real fixed two-arm H16 warm production parity; no new baseline inference',
        evaluation='55 terminalH32+80 full-logit teacher windows+one scriptedH32demo',
        qualification='Exact original historical A8 plus separate adopted warm/static guards',
        report_scope='All39 pairs auxiliary-supervised development TRAIN only; no held-out inference')
    write(CFG/'C4_PROTOCOL.json',proto)
    write(CFG/'C4_MAIN_CODE_BINDING.json',dict(status='EXACT_PRE_MAIN_IMPLEMENTATION',files=identities,
        protected_source_code_98_unchanged=True,imported_C3_implementation_unchanged=True))
    with zipfile.ZipFile(CFG/'C4_MAIN_CODE.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name in sorted(identities):archive.write(ROOT/name,name)
        archive.write(CFG/'C4_MAIN_CODE_BINDING.json',rel(CFG/'C4_MAIN_CODE_BINDING.json'))
    inputs=dict(original['input_identities'])
    inputs.update(source_packet['inputs'])
    for name,want in source_seal['files'].items():inputs[rel(SOURCE/name)]=want
    for path in (SOURCE/'FINAL_SEAL.json',SOURCE/'TERMINAL.json',CFG/'SOURCE_SETUP_RESOURCE_PACKET.json',
        CFG/'owner_decisions/SOURCE_SETUP.json',ROOT/source_packet['code_binding_path'],
        ROOT/source_packet['software_receipt_path'],CFG/'C4_PROTOCOL.json',checks):inputs[rel(path)]=fp(path)
    c3head=read(C3/'head_control/FINAL_SEAL.json')['files']
    c3tail=read(C3/'tail_control/FINAL_SEAL.json')['files']
    for name,want in c3tail.items():
        if name.startswith('C3_final_evaluation/') or name in ('C3_scored/SUMMARY.json',):
            inputs[rel(C3/name)]=want
    bounds='C3_initial_scored/C3_INITIAL_BOUNDS.json'
    inputs[rel(C3/bounds)]=c3head[bounds]
    for path in (C3/'head_control/FINAL_SEAL.json',C3/'tail_control/FINAL_SEAL.json',
            REPORT/'C4_COMPLETE_CURRENT_EVIDENCE_EN.md',
            ROOT/'reports/quality_recovery/c3_20261130/OBLIGATIONS_LEDGER_THROUGH_C3_FINAL.csv'):
        inputs[rel(path)]=fp(path)
    # No old data/model/forecast is hashed here. All are rechecked by the
    # newly authorized actual worker before CUDA or source tensor access.
    warm=ROOT/'artifacts/quality_recovery/C3_verified_20261202_guardfix1/C3_FINAL_WEIGHTS_ONLY.pt'
    inputs[rel(warm)]=dict(bytes=3770635,sha256='6ffb932cca6676290f21ba8797183820a48e292ecb6d66a324f157116c10d128')
    counts_by_role={}
    for role in ('diagnostic_single','diagnostic_dual','initialize','evaluate_final','demo','tensor_checks','saved_verify'):
        values=(extra['diagnostic_dual_each_rank'] if role=='diagnostic_dual' else extra.get(role,{}))
        counts_by_role[role]=_caps(role,values)
    for role in ('fit_head','fit_tail'):
        # Per-rank maxima are explicit caps; the verifier later requires each
        # rank's exact individual frozen horizon sum, not just this maximum.
        rows=[x['counts'] for x in retained['per_rank_role'] if x['role']==role]
        maxima={k:max(x[k] for x in rows) for k in rows[0]}
        counts_by_role[role]=_caps(role,maxima)
    keep=('codec_state_sha','codec_weights_path','cache_path','cache_manifest_path','frozen_encoder_FSQ',
        'cache_overlap_paths','R4_source_reconstructions_path','R4_summaries_path','core_path','source_dir',
        'index_path','schedule_path','registry_path','event_units_path','train_input_identities','train_dataset',
        'train_dataset_version','train_transport_identity','runtime','docker_image')
    r={k:original[k] for k in keep}
    admin_seconds=dict(prepare=180,asset_create=120,asset_verify=180,publish_head=90,inspect_head=45,
        download_head=180,accept_head=90,head_package=60,head_create=120,head_verify=120,
        publish_tail=90,inspect_tail=45,download_tail=180,accept_tail=90,observe_head=30,observe_tail=30,close=120)
    admin_caps={k:1 for k in admin_seconds}
    admin_caps.update(asset_verify=3,head_verify=3,inspect_head=8,inspect_tail=8,observe_head=12,observe_tail=12)
    r.update(status='PROPOSED_NOT_GRANTED',scope=MAIN_SCOPE,attempt_id='C4_20261203_R1',
        outline_path=source_packet['outline_path'],outline_sha256=OUTLINE_SHA256,
        packet_path=rel(CFG/'C4_MAIN_RESOURCE_PACKET.json'),grant_path=rel(CFG/'owner_decisions/C4_MAIN.json'),
        protocol_path=rel(CFG/'C4_PROTOCOL.json'),code_binding_path=rel(CFG/'C4_MAIN_CODE_BINDING.json'),
        code_binding_identity=fp(CFG/'C4_MAIN_CODE_BINDING.json'),code_archive_path=rel(CFG/'C4_MAIN_CODE.zip'),
        code_archive_identity=fp(CFG/'C4_MAIN_CODE.zip'),software_receipt_path=rel(checks),software_receipt_identity=fp(checks),
        C4_source_admission_path=rel(SOURCE),C4_source_terminal_identity=fp(SOURCE/'TERMINAL.json'),
        C3_warm_weights_path=rel(warm),C3_warm_weights_identity=inputs[rel(warm)],
        C3_warm_state_sha256=proto['warm_state_sha'],
        C3_baseline_evaluation_path=rel(C3/'C3_final_evaluation'),
        C3_original_summary_path=rel(C3/'C3_scored/SUMMARY.json'),
        C3_original_bounds_path=rel(C3/bounds),
        input_identities=inputs,required_protected_inputs=sorted(inputs),
        inherited_ledger_path='reports/quality_recovery/c3_20261130/OBLIGATIONS_LEDGER_THROUGH_C3_FINAL.csv',
        head_acceptance_path=rel(BASE/'C4_HEAD_ACCEPTANCE.json'),
        retained_updates=8192,frame_draws=32768,global_batch=4,ordinary_microbatch=1,
        active_T4s=2,CPU_cores=2,precision='FP32',seed=20261203,
        base_schedule_sha256=proto['base_schedule_sha256'],paired_schedule_sha256=proto['paired_schedule_sha256'],
        affected_fixture=dict(ordinary_row_indices=base_schedule['schedule'][:4],
            full16_global_update=fixture_event['global_update'],full16_source_rank=fixture_rank['rank'],
            full16_pair_id=fixture_rank['pair_id'],first_divergent_h=fixture_pair['first_divergent_h'],
            both_diagnostic_ranks_repeat_same_existing_source_pair=True,
            retained_schedule_changed=False,selection='First existing maximal shape, no candidate output selection'),
        operation_caps=counts_by_role,physical_operation_account=dict(retained=retained,extra=extra,
            total_physical_optimizer_operations=16398,total_GPU_backward_calls=32800,
            isolated_GPU_VJP_calls=5,CPU_leaf_VJP_calls=8,retained_diagnostic_updates=0),
        rank_RSS_bytes=4*GiB,host_RSS_bytes=8*GiB,supervisor_RSS_bytes=128*MiB,
        VRAM_reserved_bytes_per_device=14*GiB,role_RSS_bytes=dict(tensor_checks=2*GiB,saved_verify=2*GiB),
        worker_seconds=dict(head=5400,tail=5400),notebook_seconds=dict(head=6000,tail=6000),
        role_hard_seconds=dict(diagnostic_single=300,diagnostic_dual=300,initialize=60,
            fit_head=4600,fit_tail=4500,evaluate_final=500,demo=80,tensor_checks=120,saved_verify=480),
        terminal_reserve_seconds=120,shutdown_reserve_seconds=30,
        tail_startup_allowance_seconds=180,fit_setup_save_allowance_seconds=120,
        remaining_nonfit_seconds=dict(head=210,tail=790),prefit_uncertainty_factor=1.35,
        per_half_updates=dict(ordinary_only=3840,paired_full=256),
        timing_policy='Maximum actual complete slow-rank event; all cold outliers; historical ordinary floor; role and worker caps both enforced',
        local_base=rel(BASE),output_root=rel(BASE/'main01'),report_root=rel(REPORT),
        artifact_root='artifacts/quality_recovery/C4_verified_20261203_r1',
        local_working_roots=[rel(BASE),rel(REPORT),'artifacts/quality_recovery/C4_verified_20261203_r1'],
        visual_review_path=rel(REPORT/'C4_ACTUAL_VISUAL_REVIEW.json'),
        local_README_appends=1,
        local=dict(aggregate_active_seconds=3600,pregrant_software_reserve_seconds=60,
            reserved_saved_closure_seconds=720,close_seconds=120,working_bytes=4*GiB,
            head_acceptance_seconds=90,tail_acceptance_seconds=90,
            administration_seconds=admin_seconds,administration_call_caps=admin_caps,
            agent_image_view_and_reasoning_time='Not CPU execution; no new science while actually viewing'),
        working_tree_bytes=4*GiB,phase_new_output_bytes=dict(head=256*MiB,tail=512*MiB),
        native_new_output_total_bytes=768*MiB,mounted_input_reserve_bytes=dict(head=600*MiB,tail=860*MiB),
        export_header_reserve_bytes=2*MiB,
        private_delivery=dict(owner='your-kaggle-account',asset_dataset='your-kaggle-account/pollux-c4-assets-20261203',
            head_dataset='your-kaggle-account/pollux-c4-head-20261203',initial_upload_bytes=512*MiB,
            head_upload_bytes=256*MiB,output_download_bytes_each=514*MiB,provider_log_bytes=2*MiB,
            all_private=True,exact_original_train_reused=True,no_GPU_start_or_cancel_API=True,
            no_automatic_transport_retry=True,code_inputs_manifest_and_exact_new_grant_only=True,
            API_caps_count='Named official SDK operations, not claimed individual HTTP transaction counts'),
        API_caps=dict(authentication_initializations=48,quota_reads=24,dataset_metadata_reads=20,
            dataset_status_reads=6,dataset_file_downloads=6,private_dataset_creates=2,
            private_no_run_pushes=2,kernel_source_reads=48,kernel_status_reads=48,
            kernel_output_file_downloads=4,kernel_absence_listing_reads=2,kernel_log_stream_reads=24),
        quota_required_remaining_seconds=dict(head=12120,tail=6060),
        notebooks=dict(head='your-kaggle-account/pollux-c4-head-20261203',tail='your-kaggle-account/pollux-c4-tail-20261203'),
        role_nonces=dict(head='C4_V12_20261203_R1_HEAD_1F2855C940D2',tail='C4_V12_20261203_R1_TAIL_318DA6039A44'),
        live_observation=dict(native_interval_seconds=15,native_stall_seconds=180,stream_capture_seconds=12,
            maximum_provider_log_bytes_each=2*MiB,actual_C4_progress_not_liveness_only=True),
        device_account=dict(previous_allocated_device_seconds='64146.832',previous_remaining_planning_seconds=0,
            two_manual_notebooks_device_seconds=24000,explicit_opaque_no_run_reserve_device_seconds=240,
            proposed_new_total_device_seconds=24240,proposed_cumulative_device_seconds='88386.832',
            opaque_reserve_definition='Two save-only deliveries conservatively60wall seconds times2T4 each; not a measured charge',
            no_refund_of_old_caps=True,exact_all_version_provider_bill='NOT_MEASURED',
            remaining_actual_provider_quota='NOT_OBSERVED_REQUIRES_THIS_NEW_GRANT'),
        forbidden=dict(automatic_GPU_launch=0,automatic_retry=0,unplanned_resume=0,new_sources=0,
            ROM_calls=0,DEV_reads=0,FINAL_reads=0,R4_updates=0,new_candidate=0,
            architecture_change=0,AMP=0,TF32=0,activation_checkpoint_recomputation=0,
            further_profiling_campaigns=0,publications=0,cloud_purchase=0),
        final_disposition='Actual complete positive OR complete negative OR truthful source/resource/technical block; never guaranteed success')
    if Decimal(r['device_account']['previous_allocated_device_seconds'])+24240!=Decimal('88386.832'):
        raise ValueError('Exact conservative complete device account')
    write(CFG/'C4_MAIN_RESOURCE_PACKET.json',r)
    write(CFG/'owner_decisions/C4_MAIN.json',dict(status='NOT_GRANTED',scope=MAIN_SCOPE,
        packet_identity=fp(CFG/'C4_MAIN_RESOURCE_PACKET.json'),raw_reply=None,
        closed_source_only_grant_cannot_authorize_this_packet=True))
    _human(r,software,retained,extra)
    write(CFG/'C4_MAIN_FREEZE_RECEIPT.json',dict(status='EXACT_MAIN_PREPARED_NOT_GRANTED',
        UTC=datetime.now(timezone.utc).isoformat(),resource_identity=fp(CFG/'C4_MAIN_RESOURCE_PACKET.json'),
        protocol_identity=fp(CFG/'C4_PROTOCOL.json'),code_binding_identity=r['code_binding_identity'],
        source_admission_complete=True,code_files=len(files),protected_inputs=len(inputs),
        new_private_array_reads=0,new_weight_reads=0,new_neural_calls=0,new_autograd_calls=0,
        private_transfers=0,provider_calls=0,GPU_starts=0,
        software_receipt=r['software_receipt_identity']))
    print('C4_COMPLETE_IMPLEMENTATION_FROZEN_NOT_GRANTED',fp(CFG/'C4_MAIN_RESOURCE_PACKET.json'))


def _human(r,software,retained,extra):
    packet=fp(CFG/'C4_MAIN_RESOURCE_PACKET.json')
    text=f'''# C4 actual source results and exact complete main resource decision

The unchanged adopted C4 v1.2/N1-N9 is implemented as one candidate. This file is a resource decision packet and current evidence report, not another execution outline. Source admission completed successfully once in60.90700000000652 of300seconds. All39 original pairs, including31 positive and8 pure-null cases, and all three object, pairID, signed-delta and temporal supports qualified. No C4 neural inference, autograd, weight update, GPU use, provider call or private transfer has occurred. Original C3 remains closed NO_UPGRADE; R4 remains adopted; C0 remains the presentation default.

## Exact decision identity

Resource file: `{r['packet_path']}`. Bytes: {packet['bytes']}. SHA-256: **{packet['sha256']}**. State: **NOT_GRANTED**. The completed owner decision covered source checking only. All limits below are prospective; source/test successes are not trained model improvement.

## One complete resource decision, with both manual halves

Two active Tesla T4s, two CPU cores (one thread per rank), full unchanged FP32. One8192-global-update warm start from the exact C3 final, new empty AdamW at0.00003, batch4, ordinary local2/micro1/accum2. Original ordinary schedule, frozen R4 and original A8 thresholds remain intact. Exactly512 auxiliary events,1024 pair occurrences and16804 actual two-arm frame occurrences. All39 evaluation pairs are directly supervised; the claim scope remains exposed TRAIN feasibility.

Each owner-manual notebook is capped at6000seconds; its complete worker, including staging, import, protected identity validation, numerical checks as applicable, fitting, evaluation, export and shutdown, is capped at5400seconds. There is one head and one planned tail, with one exact4096 continuation. No automatic GPU launch or retry. Head diagnostics share its allocation and consume its budget. Worker role limits: solo reference300seconds; dual reference300; initialization60; head fit4600; tail fit4500; final evaluation500; actual scripted demo80. RSS is4GiB per rank/8GiB combined rank RSS, plus a128MiB native supervisor. VRAM reserved limit14GiB per T4. Provider notebook/runtime non-rank overhead is not presented as measured rank RSS.

The head remaining nonfit allowance is210seconds, including120 fit setup/save and90 seal/export; shutdown30 is separate once. Tail remaining nonfit790 comprises120 fit setup/save,500 evaluation/scoring,80 actual demo and90 seal/export; shutdown30 is separate once. Future tail startup allowance180seconds is priced before head fit and replaced by actual elapsed at tail. Both worker and fit-role inequalities must pass using1.35 times actual slow-rank maximum ordinary/full-paired event durations and the historical ordinary floor0.5884313880000036. No first-step outlier is discarded. No paired performance, resource sufficiency or architectural failure is inferred before real measurement. If a bound fails, stop before the relevant retained half and report the measured limitation and minimum complete requirement; no capacity/objective reduction.

## Explicit finite numerical operations

Short CPU algebra first:120seconds maximum, one thread,2GiB, eight leaf VJPs, no model, weight or source tensor loading, no optimizer or CUDA. It must pass before private delivery. The GPU affected reference has five isolated VJPs on unwrapped graphs, two solo optimizer operations, and six complete DDP global events (twelve physical rank optimizer operations). Thus14 physical disposable optimizer operations; their states and RNG effects are discarded before retained initialization. Exactly32 GPU backward calls in these references plus five isolated VJPs. The six DDP events give12 rank timing observations, not12 independent samples. Three ordinary and three fullh16 paired events include deterministic comparisons and production stochastic replay. Numerical gradient tolerances3e-6 absolute/1e-3 relative, parameters3e-5/1e-3; hard IDs exact and native output tolerances1e-5/1e-4. No threshold relaxation or extra quality checkpoint.

No retained scheduled event naturally gives both ranks h16. The first existing maximal pair (event96, source rank0) is predeclared on both diagnostic ranks only to price the real complete graph. The actual retained512-event schedule is unchanged. Both ordinary rank fixtures are the exact first original four draws. Five isolated full-model VJPs comprise late-only warm feedback, two signed branch contributions, paired latent ranking, and one late-only deliberately nondegenerate scratch fixture. Real warm gradient zeros/cancellation are descriptive, never a quality rejection. Exact all512 FSQ lattice, selected embedding derivative, decoder-input path, no target leakage, native hard B2 versus B1 trajectories and sealed C3 baseline parity are tested in this same finite pass. No hidden recompute, detached BPTT, architectural change or adaptive coefficients.

Retained fitting has16384 physical optimizer operations and32768 backward calls across ranks. Total including disposable references:16398 physical optimizer operations and32800 GPU backward calls, plus the separately named five GPU/eight CPU VJPs. Full raw role counters and exact per-rank horizon sums are in the machine packet; successful actual counters must later match, not merely remain under maxima.

## Evaluation, private transport, observation and closure

Reuse sealed C3 final comparators after actual two-armH16 runtime parity and exact source/protocol proof; do not rerun zero/baseline rollouts. Produce55 terminalH32 forecasts (1760frames),80 teacher windows with complete200MiB token logits and reward/end logits, and one distinct actual scriptedH32 step/reset demo (32frames). No early-quality choice. The independent CPU saved verifier rechecks both existing baseline and new endpoint arrays, complete keyed scalar tables, teacher logits, all retained source/counter order, checkpoints, actual SDPA/dropout records and clock/prefix integrity. It has480seconds,2GiB and zero Torch/inference. Generate39 fixed contrast boards and9 fixed timelines; actual48-image viewing with substantive observations is mandatory, never an automated pass. Complete true original A8, warm guards, efficiency, local delivery, exact1525-row ledger prefix/original274, factual model card/brief/README and finite terminal disposition. No public release.

Complete new local administrative/verification budget3600active seconds, including60seconds conservative software preparation reserve and720seconds preserved closure reserve; short CPU work runs locally. Reasoning, actual image viewing and waiting for owner runs are not new scientific CPU operations. No attempt is repeated except bounded read-only observation/asset-readiness checks explicitly counted. Windows jobs limit workers to2GiB and128MiB supervisor; native GPU rank limits above remain separate. New local and Kaggle working storage each4GiB, including code, full input copies, private archives, native outputs and exports. Head fresh raw output256MiB; tail512MiB; full logits and all checkpoints are retained. Initial private transfer maximum512MiB; accepted midpoint transfer maximum256MiB; each output file download maximum514MiB. Exact12 original TRAIN assets are reused; every additional existing protected file and identity is enumerated ({len(r['input_identities'])} files), with no new source. All arrays and weights are rehashed before protected execution under this fresh grant, not during this documentary freeze. Original external secrets are never embedded in transport.

Exactly two new private datasets, two no_run notebook saves, and owner-manual head/tail execution only. Existing original TRAIN version1 and exact pinned production image are reused. Corrected transport uses canonical provider identities, source attachment multisets, exact version-specific closed dataset archives and direct integer-version output file streams, with no output-list pagination, blind overwrite or automatic mutation retry. Quota/active overlap must be observed before enabling; unavailable quota blocks the route. Named official SDK operations are capped in the packet, not misreported as individual HTTP counts. Up to24 bounded12-second log windows share the local/API budgets; visible15-second C4 progress uses both actual committed rank cursors, while180seconds without common advance triggers bounded teardown. Stream silence never proves a stopped GPU job.

Prior planning remains64146.832 allocated-device seconds, exhausted without refund. New two-notebook reservation24000 device seconds plus explicit conservative240-device-second opaque save-only allocation reserve gives **24240 new /88386.832 cumulative** device seconds. The opaque allowance is120wall seconds across the two save-only deliveries times two T4s; it is a reserve, not a measured bill. Provider quota and exact version billing remain NOT_MEASURED until actual narrowly scoped observation, and exact per-version billing may remain unexposed. CPU transfer time and storage are separately capped. No payment, automatic purchase, old provenance investigation or historical refund is authorized.

## What is already validated, and what is not

Actual source admission is independently sealed. Earlier55 source assertions,29 execution-contract assertions and8 mocked attention-routing assertions remain documented, without repeating the closed source run. Current complete-route public software: **{software['actual_new_public_tests']} tests passed**, **{software['compiled_source_files']} source files compiled**, no Torch, arrays, weights, autograd, network or child execution. Numerical STE, real gradients, distributed parity, memory and speed are **NOT_RUN** until this exact new main grant and owner manual launch. Predictive and action improvements are **NOT_MEASURED**. Architectural feasibility is not inferred from local single-CPU limitations. The exact source record is reproduced below in full.

The proposed authority covers the entire finite path, including conditional tail/closure, so a separate permission cycle is not needed for already covered operations. It does not grant an automatic retry, resource extension or fallback. A complete negative result is valid closure. C0 stays default unless both original conjunctions, all additional guards, integrity, actual image review and delivery succeed. No independent generalization, physical coordinate/velocity/direction inference, new institutional affiliation or upstream authorship claim.

## Complete preserved source-stage report

'''
    text+=(REPORT/'C4_COMPLETE_CURRENT_EVIDENCE_EN.md').read_text('utf-8')
    with (REPORT/'C4_COMPLETE_MAIN_IMPLEMENTATION_AND_EXACT_RESOURCE_DECISION_EN.md').open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text)


if __name__=='__main__':freeze()

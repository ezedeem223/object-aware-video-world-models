# Sanitized operator template; exact executed private version is retained in the owner archive.
"""Freeze one C3 implementation/resource packet, not a new execution outline.

Ordinary code, existing JSON receipts and document bytes only. No NumPy, Torch,
source-array decoder, network, private packaging or provider allocation.
"""
import argparse
import ast
import csv
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pollux.quality_recovery.c3.contract import read,write,fp,SCOPE
from pollux.quality_recovery.c3 import OUTLINE_SHA,R4_STATE_SHA,R4_WEIGHTS_SHA,CACHE_SHA

CFG=ROOT/'configs/quality_recovery/c3_20261130_r1'
BASE=ROOT/'.cache/quality_recovery/c3_20261130_r1'
REPORT=ROOT/'reports/quality_recovery/c3_20261130'
NATIVE=ROOT/'.cache/quality_recovery/r02_gradient_reference_recovery_20261130_r1/actual_saved_review01/.cache/quality_recovery/r02_gradient_reference_recovery_20261130_r1/main01'
R4=ROOT/'artifacts/quality_recovery/R02_R4_verified_v3_20261130'
OUTLINE=ROOT/'docs/reference/POLLUX_C3_COMPLETE_WORLD_MODEL_EXECUTION_AND_CLOSURE_v1.1.1_INDEPENDENT_FINAL_EN.md'
rel=lambda p:Path(p).relative_to(ROOT).as_posix()


def protocol():
    CFG.mkdir(parents=True,exist_ok=True);BASE.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    if fp(OUTLINE)!=dict(bytes=78453,sha256=OUTLINE_SHA):raise ValueError('Exact owner C3 outline')
    blob=OUTLINE.read_bytes()
    for n,want in [(40004,'702ec97f3e8e04ba9cef5b3d81e1f29531e30678b764430c6926c0c2a68f99fb'),
            (55211,'c4deae1e75cbbee70c2850f19aa531596920faec98781babfbfce4f6e6a54cc5')]:
        if hashlib.sha256(blob[:n]).hexdigest()!=want:raise ValueError('Exact embedded governing prefixes')
    core=read(ROOT/'configs/quality_recovery/d2c2_20261128/CORE_CONFIGURATION_FREEZE.json')
    record=dict(status='ONE_IMPLEMENTATION_BINDING_NOT_ANOTHER_OUTLINE_OR_GRANT',candidate='C3',codec='R4',
        outline_identity=fp(OUTLINE),original_core_identity=fp(ROOT/'configs/quality_recovery/d2c2_20261128/CORE_CONFIGURATION_FREEZE.json'),
        architecture=core['C2'],parameters=937221,codec_parameters=1293254,
        optimizer=core['optimizer'],AdamW_foreach=False,initialization_device='CUDA under CPU control default',
        seed=20261128,Torch_rank_seeds=[20261128,20262137],Python_NumPy_seed_common=20261128,
        global_batch=4,local_batch=2,microbatch=1,accumulations_per_rank=2,
        retained_updates=8192,planned_fresh_process_restore=4096,window_draws=32768,
        categories=dict(base=29492,positive=1638,null=1638),base_law='Original exact rational75/25 natural/branch, unchanged',
        schedule_sha256='5ecf93e56bb7caa37ce067a76415049205fe0f1cea8a9dd3fd9687bccaeab402',
        fresh_initialization=True,no_old_dynamics_weights=True,no_disposable_state_reuse=True,
        loss=dict(native20_token_CE='λ1 binary target-neighborhood any tile overlap; mean frame weight1',
            cell_weights='marked128/(64+k); unmarked64/(64+k); invalid0',
            neutral='zero/all-one/unknown masks remain neutral native CE',
            reduction='complete global native-valid transition denominator; DDP world compensation once',
            reward='sign(reward)+1 CE, coefficient1',end='terminated CE, coefficient1',truncated='subsequent validity only'),
        generator=dict(observed_frames=5,historical_actions=4,API='Session.step(one_native_action)',
            driver_holds_future_tape=True,generator_future_tape_access=False,
            source_future_ID_RGB_mask_reward_end_access=False,action_clock='Hh action a_(h+3) predicts z_(h+4)',
            greedy=True,predicted_end_does_not_censor=True,
            rollover='H17 generated16; H22-H32 last20 generated; fresh local positions',
            H32_reprime_steps=[17]+list(range(22,33)),actual_cached_generation_forwards_per_H32=45),
        evaluation=dict(scientific_H32_requests=110,demo_H32_requests=1,scientific_and_demo_frames=3552,
            generated_IDs=227328,registered_arms=55,positive_contrasts=31,pure_null_contrasts=8,
            teacher_windows_each=80,teacher_windows_total=160,full_teacher_logit_bytes=419430400,
            native20_and_forecast16_separate=True,horizons=[4,8,16,32],seam_descriptions=[17,22],
            all_original_A8_conjunctions=True,bounds='Frozen actual zero-update bounds before retained fit',
            presentation='C0 unless BOTH_PASS',scope='Exposed TRAIN only',
            visual_cases='All39 contrasts; original first anchor per positive family plus first2 null-family timelines',
            no_new_detector=True,no_extra_rollout_benchmark=True),
        affected_checks=dict(single_C3_forwards=93,dual_C3_forwards_each_rank=6,
            reference_optimizer_operations=1,dual_global_disposable_operations=3,
            total_physical_disposable_optimizer_calls=7,retained_disposable_updates=0,
            non_scientific_cache_fixture_H32_requests=2,fixture_generated_ID_grids=64,fixture_R4_decoder_calls=0,
            numerical_reference_dropout=0,production_replay_dropout=.1,
            two_full_global_timing_events=True,four_rank_observations_are_not_four_independent_updates=True,
            representative_timing='Original untouched first4 schedule rows, real masks, loader, complete effective update',
            native_scorer_fixture='Context.adapter_contract without Context constructor or old host probes',
            gradient_atol=3e-6,parameter_atol=3e-5,gradient_parameter_rtol=1e-3,
            cache_logit_atol=1e-5,cache_logit_rtol=1e-4,greedy_ID_parity='EXACT',
            full_checkpoint_optimizer_RNG_replay='EXACT same path and actual rank states'),
        total_C3_forward_upper=37922,total_retained_physical_optimizer_calls=16384,
        total_physical_optimizer_calls_including_disposable=16391,
        no_extra_training_or_retry=True,no_architecture_or_scientific_threshold_change=True,
        C3_qualification_results='NOT_MEASURED',R02_inquiry='CLOSED_UNKNOWN_HISTORY_PRESERVED')
    write(CFG/'C3_PROTOCOL.json',record)
    print('C3_PROTOCOL_FROZEN_NO_EXECUTION',fp(CFG/'C3_PROTOCOL.json'))


def source_closure(seeds):
    pending=list(seeds);found=set()
    def candidate(module):
        stem=ROOT/Path(*module.split('.'))
        if stem.with_suffix('.py').is_file():return stem.with_suffix('.py')
        if (stem/'__init__.py').is_file():return stem/'__init__.py'
        return None
    while pending:
        path=Path(pending.pop()).resolve()
        if path in found:continue
        found.add(path)
        relative=path.relative_to(ROOT)
        for parent in relative.parents:
            init=ROOT/parent/'__init__.py'
            if init.is_file() and init not in found:pending.append(init)
        module='.'.join(relative.with_suffix('').parts[:-1] if path.name=='__init__.py' else relative.with_suffix('').parts)
        package=module if path.name=='__init__.py' else module.rpartition('.')[0]
        for node in ast.walk(ast.parse(path.read_text('utf-8-sig'))):
            names=[]
            if isinstance(node,ast.Import):names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    name=importlib.util.resolve_name('.'*node.level+(node.module or ''),package)
                else:name=node.module or ''
                names=[name]+[name+'.'+a.name for a in node.names if a.name!='*']
            for name in names:
                if name.split('.')[0] not in ('pollux','scripts'):continue
                p=candidate(name)
                if p is not None and p not in found:pending.append(p)
    return sorted(found)


def freeze():
    began=time.monotonic()
    p=read(CFG/'C3_PROTOCOL.json')
    if p['outline_identity']!=fp(OUTLINE):raise ValueError('Original protocol and governing outline unchanged')
    software=BASE/'software_checks01/SOFTWARE_CHECKS.json';checks=read(software)
    if checks['status']!='C3_NON_NEURAL_SOFTWARE_CHECKS_PASS':raise ValueError('Actual software checks before freezing')
    for name,want in checks['checked_file_identities'].items():
        if fp(ROOT/name)!=want:raise ValueError('No implementation edit after checks: '+name)
    previous=read(ROOT/'configs/quality_recovery/r02_20261130_r1/R02_MAIN_RESOURCE_PACKET.json')
    seal=read(NATIVE/'FINAL_SEAL.json')
    gate=read(R4/'R4_GATE.json');manifest=read(R4/'CACHE_MANIFEST.json')
    if (gate['status']!='ADOPT_GO' or not all(gate['A5']['checks'].values()) or
            gate['preservation']['status']!='PASS' or not all(gate['preservation']['checks'].values()) or
            manifest['codec_state_sha']!=R4_STATE_SHA):
        raise ValueError('Actual qualified R4; no failed-codec exception')
    train=previous['train_input_identities'].copy();inputs=train.copy()
    # Already sealed array identities are carried forward without opening an
    # NPZ/NPY payload for another ungranted scientific source analysis.
    for name in ('R4_terminal/R4_SOURCE_RECONSTRUCTIONS.npz','workers/diagnostic_solo_rank0/FIT_DIAGNOSTIC_INITIAL.npz',
            'R4_terminal/R4_SUMMARIES.json','CONDITIONAL_C3_CONFIG.json','R4_FINAL_RECEIPT.json'):
        path=NATIVE/name;want=seal['files'][name]
        if path.stat().st_size!=want['bytes']:raise ValueError('Native sealed existing file size')
        inputs[rel(path)]=want
    for name in ('R4_WEIGHTS_ONLY.pt','R4_B_IDS.npy','CACHE_MANIFEST.json','R4_GATE.json','INDEPENDENT_SAVED_VERIFICATION.json'):
        path=R4/name
        if name=='R4_WEIGHTS_ONLY.pt':want=dict(bytes=5229545,sha256=R4_WEIGHTS_SHA)
        elif name=='R4_B_IDS.npy':want=manifest['identity']
        else:want=fp(path)
        if path.stat().st_size!=want['bytes']:raise ValueError('Existing delivered R4 identity extent')
        inputs[rel(path)]=want
    prior_paths=[
        'docs/reference/POLLUX_FINAL_BOUNDED_MODEL_UPGRADE_MASTER_v2.1_EN.md',
        'docs/reference/POLLUX_NEXT_STAGE_01_INTEGRATION_RESOURCE_FREEZE_OUTLINE_v1.3_FINAL_EN.md',
        'docs/reference/POLLUX_R01_FOREGROUND_REPRESENTATION_RECOVERY_EXECUTION_OUTLINE_v1.2.1_INDEPENDENT_FINAL_EN.md',
        'docs/reference/POLLUX_R02_FROZEN_LATENT_BACKGROUND_BALANCE_EXECUTION_OUTLINE_v1.1.1_INDEPENDENT_FINAL_EN.md',
        rel(OUTLINE),
        'configs/quality_recovery/d2c2_dual_20261129_r3/CONDITIONAL_DUAL_RESOURCE_FREEZE.json',
        'configs/quality_recovery/r02_20261130_r1/WHOLE_ROUTE_PROSPECTIVE_PLANNING_ACCOUNT.json',
        'reports/quality_recovery/r02_20261130/OBLIGATIONS_LEDGER_R02_VERIFIED_V3_FINAL.csv',
        'reports/quality_recovery/r02_20261130/POLLUX_R02_COMPLETE_FINAL_CONSOLIDATED_SCIENTIFIC_EVIDENCE_EN_20261130.md',
        rel(NATIVE/'FINAL_SEAL.json'),rel(software),rel(CFG/'C3_PROTOCOL.json')]
    for name in prior_paths:inputs[name]=fp(ROOT/name)
    source_receipts=[name for name in previous['input_identities'] if name.startswith('.cache/quality_recovery/r02_20261130_r1/setup01/source/')]
    for name in source_receipts:inputs[name]=previous['input_identities'][name]
    code=source_closure(list((ROOT/'pollux/quality_recovery/c3').glob('*.py'))+list((ROOT/'scripts').glob('c3_*.py')))
    files={rel(path):fp(path) for path in code}
    for path in (ROOT/'NOTICE',ROOT/'sources/licenses/simulusion-MIT.txt',CFG/'C3_PROTOCOL.json'):files[rel(path)]=fp(path)
    binding=CFG/'C3_CODE_BINDING.json'
    write(binding,dict(status='EXACT_ONE_C3_IMPLEMENTATION_CLOSURE',files=files,third_party_commit='4637ad570797ac39bd4c539af3782eb2c3fad8e5',
        copied_new_external_code=False,model_calls=0,optimizer_calls=0))
    archive=BASE/'C3_CODE.bin'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in sorted(files):z.write(ROOT/name,name)
        z.write(binding,rel(binding))
    common=dict(sha256_file_passes=500,protected_read_opens=5000,protected_write_opens=2000,source_array_maps=4)
    counters=('C3_forwards C3_forward_successes C3_model_initializations C3_model_initialization_successes '
        'C3_full_checkpoint_loads C3_full_checkpoint_saves C3_weights_only_loads C3_weights_only_saves '
        'R4_model_initializations R4_weights_only_loads R4_weights_only_load_successes '
        'R4_encoder_forwards R4_encoder_successes R4_decoder_forwards R4_decoder_successes '
        'backwards backward_successes clips optimizer_attempts optimizer_physical_successes committed_global_steps '
        'control_all_reduces metric_all_reduces state_gathers barriers training_window_reads event_window_reads '
        'teacher_window_forwards scientific_H32_requests demo_H32_requests fixture_H32_requests generated_steps '
        'uncached_reference_comparisons reference_backwards reference_backward_successes reference_clips '
        'reference_optimizer_attempts reference_optimizer_successes disposable_checkpoint_loads disposable_checkpoint_saves '
        'saved_overlap_archive_reads cache_owner_checks native_scorer_fixture_calls').split()
    caps={}
    def role(name,**extra):caps[name]=dict.fromkeys(counters,0);caps[name].update(common);caps[name].update(extra)
    role('source_bridge',training_window_reads=19246,cache_owner_checks=22343,saved_overlap_archive_reads=2)
    role('diagnostic_single',C3_forwards=93,C3_forward_successes=93,C3_model_initializations=1,C3_model_initialization_successes=1,
        training_window_reads=4,event_window_reads=78,fixture_H32_requests=2,generated_steps=64,uncached_reference_comparisons=7,
        reference_backwards=4,reference_backward_successes=4,reference_clips=1,reference_optimizer_attempts=1,
        reference_optimizer_successes=1,disposable_checkpoint_saves=1,native_scorer_fixture_calls=1)
    role('diagnostic_dual',C3_forwards=6,C3_forward_successes=6,C3_model_initializations=1,C3_model_initialization_successes=1,
        training_window_reads=6,backwards=6,backward_successes=6,clips=3,optimizer_attempts=3,
        optimizer_physical_successes=3,committed_global_steps=3,control_all_reduces=24,metric_all_reduces=3,
        state_gathers=1,disposable_checkpoint_loads=2,disposable_checkpoint_saves=1)
    role('initialize',C3_model_initializations=1,C3_model_initialization_successes=1,state_gathers=2,barriers=1,
        C3_full_checkpoint_saves=1,C3_weights_only_saves=1)
    for label in ('fit_head','fit_tail'):
        role(label,C3_model_initializations=1,C3_model_initialization_successes=1,C3_full_checkpoint_loads=1,
            C3_full_checkpoint_saves=1,C3_weights_only_saves=1,C3_forwards=8192,C3_forward_successes=8192,
            backwards=8192,backward_successes=8192,clips=4096,optimizer_attempts=4096,
            optimizer_physical_successes=4096,committed_global_steps=4096,control_all_reduces=32768,
            metric_all_reduces=4096,training_window_reads=8192,state_gathers=2,barriers=1)
    for label in ('evaluate_initial','evaluate_final'):
        role(label,C3_model_initializations=1,C3_model_initialization_successes=1,C3_full_checkpoint_loads=1,
            C3_forwards=2502,C3_forward_successes=2502,R4_model_initializations=1,R4_weights_only_loads=1,
            R4_weights_only_load_successes=1,R4_decoder_forwards=1760,R4_decoder_successes=1760,
            scientific_H32_requests=55,generated_steps=1760,uncached_reference_comparisons=7,
            training_window_reads=80,teacher_window_forwards=80)
    role('demo',C3_model_initializations=1,C3_model_initialization_successes=1,C3_weights_only_loads=1,
        C3_forwards=45,C3_forward_successes=45,R4_model_initializations=1,R4_weights_only_loads=1,R4_weights_only_load_successes=1,
        R4_encoder_forwards=2,R4_encoder_successes=2,R4_decoder_forwards=32,R4_decoder_successes=32,
        demo_H32_requests=1,generated_steps=32)
    role('saved_verify',training_window_reads=160,protected_read_opens=12000,protected_write_opens=6000,
        sha256_file_passes=1000)
    admin=dict(prepare=60,asset_create=120,asset_verify=120,publish_head=120,inspect_head=60,download_head=180,
        accept_head=90,head_package=60,head_create=120,head_verify=180,publish_tail=120,inspect_tail=60,
        download_tail=180,accept_tail=90,close=180)
    api_caps=dict(quota_reads=24,dataset_metadata_reads=20,dataset_status_reads=8,dataset_file_listing_reads=2,
        dataset_file_downloads=7,private_dataset_creates=2,private_no_run_pushes=2,
        kernel_source_reads=24,kernel_status_reads=24,kernel_output_metadata_reads=2,kernel_output_file_downloads=4,
        kernel_absence_listing_reads=2)
    resource=dict(status='FROZEN_EXACT_C3_PACKET_PENDING_NEW_OWNER_DECISION',scope=SCOPE,
        attempt_id='c3_20261130_r1',outline_path=rel(OUTLINE),outline_sha256=OUTLINE_SHA,
        packet_path=rel(CFG/'C3_MAIN_RESOURCE_PACKET.json'),grant_path=rel(CFG/'owner_decisions/C3_MAIN.json'),
        protocol_path=rel(CFG/'C3_PROTOCOL.json'),code_binding_path=rel(binding),code_binding_identity=fp(binding),
        code_archive_path=rel(archive),code_archive_identity=fp(archive),
        software_receipt_path=rel(software),software_receipt_identity=fp(software),
        retained_updates=8192,frame_draws=32768,draw_unit='21-observation training window, not an individual RGB frame',
        codec_state_sha=R4_STATE_SHA,codec_weights_path=rel(R4/'R4_WEIGHTS_ONLY.pt'),
        cache_path=rel(R4/'R4_B_IDS.npy'),cache_manifest_path=rel(R4/'CACHE_MANIFEST.json'),
        frozen_encoder_FSQ=manifest['frozen_digests'],cache_overlap_paths=[rel(NATIVE/'R4_terminal/R4_SOURCE_RECONSTRUCTIONS.npz'),rel(NATIVE/'workers/diagnostic_solo_rank0/FIT_DIAGNOSTIC_INITIAL.npz')],
        R4_source_reconstructions_path=rel(NATIVE/'R4_terminal/R4_SOURCE_RECONSTRUCTIONS.npz'),
        R4_summaries_path=rel(NATIVE/'R4_terminal/R4_SUMMARIES.json'),
        core_path='configs/quality_recovery/d2c2_20261128/CORE_CONFIGURATION_FREEZE.json',
        source_dir='.cache/quality_recovery/d2c2_stage01_20261128_r1/source_r2',
        index_path=next(x for x in train if x.endswith('EXPLORATORY_MODEL_DATA_INDEX.json')),
        schedule_path=next(x for x in train if x.endswith('/C2_SCHEDULE.json')),
        registry_path=next(x for x in train if x.endswith('FROZEN_EVALUATION_REGISTRY.json')),
        event_units_path=next(x for x in train if x.endswith('EVENT_UNITS.json')),
        input_identities=inputs,required_protected_inputs=list(inputs),
        original_arrays_identity_evidence='Carried exact native sealed identities; all files rehashed after grant before CUDA',
        train_input_identities=train,train_dataset=previous['train_dataset'],train_dataset_version=1,
        train_transport_identity=previous['train_transport_identity'],
        bridge_result_path=rel(BASE/'main01/SOURCE_CACHE_BRIDGE.json'),
        head_acceptance_path=rel(BASE/'C3_HEAD_ACCEPTANCE.json'),
        conditional_producer_inputs=dict(source_bridge='One actual admitted receipt under this exact packet; transport hashes frozen after production',
            head='Only actual accepted4096 head bundle and byte acceptance; private remote bytes reverified',
            no_fabricated_future_hash=True),
        precision='FP32',active_T4s=2,CPU_cores=2,seed=20261128,
        runtime=dict(torch='2.11.0+cu130',CUDA='13.0',GPU='Tesla T4',SDPA='MATH',TF32=False,AMP=False),
        docker_image=previous['docker_image'],
        rank_RSS_bytes=4*2**30,host_RSS_bytes=8*2**30,supervisor_RSS_bytes=128*2**20,
        VRAM_reserved_bytes_per_device=14*2**30,role_RSS_bytes=dict(source_bridge=2*2**30,saved_verify=2*2**30),
        worker_seconds=dict(head=2760,tail=3360),notebook_seconds=dict(head=3300,tail=3900),
        role_hard_seconds=dict(source_bridge=180,diagnostic_single=180,diagnostic_dual=120,initialize=60,
            evaluate_initial=600,fit_head=2520,fit_tail=2880,evaluate_final=600,demo=60,saved_verify=600),
        terminal_reserve_seconds=180,prefit_uncertainty_factor=1.35,
        tail_restore_allowance_seconds=90,tail_eval_minimum_allowance_seconds=300,
        tail_saved_scoring_extra_seconds=60,demo_allowance_seconds=60,
        operation_caps=caps,API_caps=api_caps,
        operation_definition='Reserve attempts before invoking; physical successes and globally committed steps separate; source maps include original3 plus R4 cache',
        GPU_optimizer_account=dict(retained_global=8192,retained_physical=16384,disposable_reference=1,
            disposable_dual_global=3,disposable_dual_physical=6,total_physical=16391),
        model_forward_account=dict(C3=37922,R4_encoder=2,R4_decoder=3552,
            scientific_H32=110,scripted_live_path_H32=1,non_scientific_cache_H32_fixture=2),
        local_base=rel(BASE),output_root=rel(BASE/'main01'),report_root=rel(REPORT),
        artifact_root='artifacts/quality_recovery/C3_verified_20261130_r1',
        local_working_roots=[rel(BASE),rel(REPORT),rel(CFG),'artifacts/quality_recovery/C3_verified_20261130_r1'],
        visual_review_path=rel(BASE/'C3_ACTUAL_VISUAL_REVIEW.json'),
        inherited_ledger_path='reports/quality_recovery/r02_20261130/OBLIGATIONS_LEDGER_R02_VERIFIED_V3_FINAL.csv',
        local_README_appends=1,
        local=dict(aggregate_active_seconds=1800,pregrant_software_reserve_seconds=30,
            pregrant_software_measured_function_seconds=checks['whole_seconds'],
            reserved_saved_closure_seconds=780,close_seconds=180,working_bytes=2*2**30,
            head_acceptance_seconds=90,tail_acceptance_seconds=90,
            administration_seconds=admin,administration_call_caps={k:(4 if k in ('asset_verify','head_verify') else 8 if k in ('inspect_head','inspect_tail') else 1) for k in admin},
            agent_image_view_and_reasoning_time='Not CPU execution; no new scientific operations during viewing'),
        working_tree_bytes=2*2**30,phase_new_output_bytes=dict(head=384*2**20,tail=384*2**20),
        native_new_output_total_bytes=2*384*2**20,output_evidence_bytes=2**30,
        mounted_input_reserve_bytes=dict(head=48*2**20,tail=448*2**20),export_header_reserve_bytes=5*2**20,
        storage_policy='Count archives and unpacked members separately; tail export is a delta, both full teacher sets retained; only new transient upload-verification copies are removed after exact hash validation',
        private_delivery=dict(owner='your-kaggle-account',asset_dataset='your-kaggle-account/pollux-c3-assets-20261130',
            head_dataset='your-kaggle-account/pollux-c3-accepted-head-20261130',initial_upload_bytes=32*2**20,
            head_upload_bytes=400*2**20,output_download_bytes_each=389*2**20,provider_log_bytes=2*2**20,
            code_inputs_manifest_and_exact_new_grant_only=True,all_private=True,internet_in_notebooks=False,
            API_caps_count='Named high-level SDK operations; upload/download transport internals not claimed as individual HTTP counts',
            no_GPU_start_or_cancel_API=True,no_new_old_R02_inquiry=True),
        notebooks=dict(head='your-kaggle-account/pollux-c3-head-20261130',tail='your-kaggle-account/pollux-c3-tail-20261130'),
        role_nonces=dict(head='C3_20261130_R1_HEAD_8192_FIXED_CD00FECE',tail='C3_20261130_R1_TAIL_8192_FIXED_CD00FECE'),
        whole_route_account=dict(planning_device_seconds='49506.832',planning_ceiling='57600',headroom='8093.168',
            C3_already_included_device_seconds=14400,old_and_opaque_reservations_not_refunded=True,
            C3_notebook_role_allowance='Each3300/3900 role includes its private no_run possible allocation and owner-manual activation; worker2760/3360 plus540 provider overhead each',
            opaque_per_version_bill='NOT_MEASURED',provider_quota_units_not_device_seconds=True,
            no_extra_headroom_spend=True,paid_scaling=False),
        retries=0,unplanned_resumes=0,new_sources=0,ROM_calls=0,DEV_reads=0,FINAL_reads=0,
        encoder_updates=0,decoder_updates=0,publications=0,automatic_extension=0,old_dynamics_initializations=0,
        final_disposition='Native complete plus independent saved verifier, actual48-image review and local model/report delivery; negative science closes truthfully')
    write(CFG/'C3_MAIN_RESOURCE_PACKET.json',resource)
    decision=CFG/'owner_decisions/C3_MAIN.json'
    write(decision,dict(status='NOT_GRANTED',scope=SCOPE,resource_identity=fp(CFG/'C3_MAIN_RESOURCE_PACKET.json'),
        raw_reply='',C3_exception_adopted=False,actual_R4_adopted=False,inherited_contracts_preserved=False,
        whole_route_account_preserved=False,private_transfer_approved=False,owner_manual_head_tail_only=True,no_automatic_retry=True,
        explanation='New attached document is not exact fresh owner authority; historical R02 grants are closed'))
    if Decimal('30306.832')+Decimal(4200)+Decimal(600)+Decimal(14400)!=Decimal('49506.832'):raise AssertionError('Whole account exact decimal')
    receipt=dict(status='C3_EXACT_IMPLEMENTATION_AND_RESOURCE_PACKET_READY_NOT_GRANTED',packet_identity=fp(CFG/'C3_MAIN_RESOURCE_PACKET.json'),
        protocol_identity=fp(CFG/'C3_PROTOCOL.json'),binding_identity=fp(binding),archive_identity=fp(archive),
        source_code_files=len(files),protected_input_paths=len(inputs),initial_uncompressed_auxiliary_bound=sum(v['bytes'] for k,v in inputs.items() if k not in train and k not in files),
        byte_only_freeze_seconds=time.monotonic()-began,source_array_decodes=0,model_calls=0,optimizer_updates=0,private_API_calls=0,GPU_starts=0)
    write(BASE/'PREPARATION_FREEZE_RECEIPT.json',receipt)
    append_review(resource,checks,receipt)
    print('C3_PACKET_READY_NOT_GRANTED',receipt['packet_identity'])


def append_review(r,checks,receipt):
    from pollux.quality_recovery.c3.handoff import table
    packet=receipt['packet_identity']
    rows=[dict(role=k,seconds=v,ranks=2 if k in ('diagnostic_dual','initialize','fit_head','fit_tail') else 1,
        neural='NO' if k in ('source_bridge','saved_verify') else 'GPU_ONLY_AFTER_NEW_GRANT') for k,v in r['role_hard_seconds'].items()]
    text=f'''# Pollux C3 — scientific review, implemented integration and exact owner decision

Prepared {datetime.now(timezone.utc).isoformat()}. Current status: **READY FOR ONE NEW EXACT OWNER DECISION; C3 NOT RUN**.

The supplied C3 v1.1.1 route is appropriate for the remaining bounded research question. R4 has actually passed its original reconstruction and preservation criteria; the useful next test is the original full-capacity fresh dynamics trajectory with R4 frozen. This does not predict that C3 will pass action-conditioned prediction. Lower teacher CE, moving pixels, or a passing R4 reconstruction gate cannot replace the original separate predictive and action conjunctions. No further master or execution outline has been created.

## Governing identities and evidence actually inspected

The original attached outline is 78,453 bytes with SHA-256 `{OUTLINE_SHA}`. The archived copy matches, and its first40,004 and55,211 bytes match the stated complete v1.0/v1.1 prefixes. Masterv2.1, Stage01v1.3, R01v1.2.1 and R02v1.1.1 exact local identities were verified. The complete owner-native R02 report is1,189,590 bytes, SHA-256 `afbabaebd901eb4e65bd0917264fbf75dca201fcc0221125bd245795f4d53985`; the C3 drafting appendix refers to a1,199,363-byte indexed/pasted copy. That is a documented copy identity difference, not a native scientific contradiction or missing byte-bound dependency. The native report is preserved.

Measured predecessor evidence remains `R02_COMPLETE_R4_ADOPT_GO`:2,793 retained decoder updates,44,686 frame draws,10/10 original A5 checks and6/6 preservation checks. R4 has1,293,254 parameters, including554,051 frozen encoder and739,203 decoder parameters. R4 source ball MAE is.012089919262074719 versus R3.03040952854871881; background MAE is.0031136929459004955 versus.005140393475869866. These are exposed-TRAIN source reconstruction results. C3 has zero retained or disposable operations so far. R02's opaque corrected-notebook v2 remains CANCEL_ACKNOWLEDGED with zero returned log/output bytes; its actual operations, actor, execution type and bill remain NOT_MEASURED. Under M1 that inquiry stays closed, with all historical/opaque reservations retained.

## Implementation completed without protected C3 execution

The unchanged native937,221-parameter four-layer block-causal Transformer is used under the new experiment name C3. Its CUDA initialization stream, CPU control default, common Python/NumPy seed, rank-specific Torch streams, original AdamW groups, full FP32 precision, MATH attention, complete1300-position context and deterministic flags are preserved. Native model code and prior reports were not edited. The original32,768-window schedule remains an exact byte-bound input; no schedule is regenerated.

The generator Session receives only five observed ID grids, four historical actions, and one current external action per step. The driver owns the full action tape. Teacher and scorer functions receive source futures only in their separate interfaces. Hh uses a_(h+3) to predict z_(h+4). Reset clears actual mutable cache, validity, action/generated history, counter and sampling state. H17 and H22–H32 re-prime from generated context only. The cached reference compares the same retained context with reset positions, not an unbounded history. Exact greedy-ID parity is mandatory; no near-tie exception.

The head creates a fresh zero checkpoint, runs its actual fixed initial evaluation and freezes init-dependent A8 bounds before fitting. It then trains exactly4,096 global updates. The tail is enabled only after the actual checkpoint, both rank counters, curves, replica digest, source readback and provider overlap are accepted. It restores actual model/optimizer/RNG/cursor state in a fresh process and completes the remaining4,096. Mere provider COMPLETE is insufficient. Imported head files are immutable, and the tail exports only new files to avoid duplicating the full initial teacher set in another archive.

Both200-MiB teacher-logit sets are retained at full FP32. The independent CPU verifier recomputes all935 ordinary rows,195 paired rows, all160 teacher windows,3,520 source-change rows,78 common-prefix rows and the native A8 conjunction. It checks actual attention dropout arguments, ordered retained schedule, numerical/replay receipts and the one scripted live step/reset path. Saved-only code creates all39 contrast panels and the original nine fixed family timelines, charts, private replay, architecture diagram, model card, scientific brief, full report and additive ledger. Actual image viewing stays pending until images exist and are viewed. No generated file name constitutes a visual pass.

Several defects were caught before execution: a native mixed batch stores four component labels rather than one; fixed nine timeline selection is seven positive families plus two null families rather than every unique parent; local admission files sharing the review root must not become fictitious tail-bundle dependencies; and temporary remote-byte/upload copies must be counted and removed only after exact validation. These were implementation-preparation corrections, not failed scientific experiments. No threshold, label, source membership, model capacity or loss was changed.

## Actual software verification versus unmeasured numerical checks

{checks['case_count']} non-neural software checks passed. They parsed{checks['Python_files_parsed']} C3 Python files, compiled both17-cell/eight-code-cell notebooks without running cells, imported C3 modules without Torch/NumPy/provider runtimes, and tested exact-grant denial, closed-R02 rejection, incomplete-producer rejection, safe archive membership and counted native model names. Measured check-function time:{checks['whole_seconds']:.6f}seconds; a30-second conservative pregrant software/launch reserve remains in the new local account. These are software results, not model integration or scientific success.

Affected T05–T12 numerical/cache/scorer/equivalence/replay checks are implemented and **NOT_RUN**. They need the new exact grant and the single manual head activation. There will be one single-device four-microbatch reference operation and three two-rank disposable global operations:7 physical optimizer calls total, discarded before the independently created zero checkpoint. The representative timing has two actual complete-global-update events and four rank observations; the second event is exact production stochastic replay, not an invented independent sample. Timings use untouched source masks and real loader/transfers/loss/collectives/optimizer/logging. The cloned unequal-denominator padding fixture is only the numerical equivalence reference. No extra profile campaign is proposed.

PyTorch's actual2.11 SDPA contract requires explicit zero evaluation dropout and uses Boolean True for allowed attention. The production attention already had the correct explicit behavior; new instrumentation records actual arguments without changing kernels. DDP no_sync encloses both forward and backward for the first local microbatch. See [official2.11 SDPA](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html) and [official2.11 DDP](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html). [REM/POP](https://proceedings.mlr.press/v235/cohen24b.html) provides design motivation for parallel prediction; its RetNet speed results are not C3 evidence. [IRIS](https://github.com/eloialonso/iris) is a research reference, not new copied code or authority to change this candidate.

## One exact integrated resource and adoption decision

Adopt C3 v1.1.1, actual qualified R4 and the unchanged inherited scientific/rights/resource boundaries. Authorize one local source/cache bridge, private transport, affected disposable checks, the complete8,192-update C3 trajectory,110 scientific H32 requests plus one actual scripted live-path demo,160 full-logit teacher windows, local saved verification, actual image review, model delivery and one preserving append to the working README. CV/SOP text remains draft; no public edit or publication. The additional two H32 requests belong only to the already required cache fixture, generate64 ID grids without R4 decoding and receive no scientific score.

Exact resource packet:{packet['bytes']}bytes, SHA-256 **`{packet['sha256']}`**. The packet and separate NOT_GRANTED decision are immutable until the owner's actual reply is recorded separately. R02 grants cannot satisfy C3 authority. Section05 and M3 of the supplied outline require the fresh exact packet before the first protected call; attachment alone is not a grant.

Two active T4 ranks and two CPU cores, one thread per rank; FP32,8GiB combined host RAM/4GiB per rank,128MiB supervisor and14GiB reserved VRAM per GPU. Head worker2,760seconds with notebook3,300; tail worker3,360 with notebook3,900. Both allocations count during single-device diagnostics/evaluation too. Each role's540-second provider overhead covers its no_run publication uncertainty and actual owner-manual activation overhead; unknown per-version billing is not asserted as zero. Two intended owner-manual activations only; the agent never starts or cancels GPU. Actual source/status/quota observations and role nonces are captured prospectively. Material source, active-overlap or grant uncertainty blocks the affected step.

The14,400 allocated-device seconds are ALREADY included in49,506.832 of57,600, with8,093.168 planning headroom. Old/opaque30,306.832, R02reservation4,200 and private-delivery reserve600 remain unchanged. No new spending of the headroom, paid scaling, live extension, automatic retry or shorter substitute. The mandatory1.35 prefit factor prices the entire head and tail before the first retained update; the tail boundary is re-evaluated using actual full head timings, without new optimizer probes. A resource failure is a resource limitation, not architectural infeasibility.

Local work uses one CPU,2GiB worker/128MiB supervisor,1,800 cumulative active seconds including the30-second conservative pregrant check reserve; source bridge180, saved verification600, final byte/documentary closure180, bounded transport/readback operations share the remainder. Agent reasoning/viewing pauses are not extra CPU computation. The long retained work goes to Kaggle; no long local training is proposed.

{table(rows,('role','ranks','seconds','neural'))}

Role ceilings overlap under the stricter complete-phase wall limit; they are not additive renewed grants. The source bridge maps only the original three arrays plus the already-qualified cache, validates22,343 owners and the original single-dilated binary target-neighborhood mask, checks two existing integer overlaps, and records actual schedule exposure. It does not encode frames, infer a model, create labels or regenerate the cache.

## Capacity, private delivery and exact outputs

Raw scientific/demo RGB is174,587,904bytes and full teacher logits419,430,400, subtotal594,018,304 before headers/IDs/checkpoints/logs/figures. Each new native head/tail output is capped384MiB, aggregate768MiB within the1GiB evidence envelope; native archive worst-case includes a separate5MiB header reserve. Both raw files and ZIPs, existing source extraction and conservative mounted input reserves48MiB/448MiB count against2GiB. Local new task storage is also2GiB across base, configs, reports and delivered models. No logit reduction, row deletion, float precision change or posthoc evidence omission is selected.

Private owner is your-kaggle-account. The existing12-member TRAIN datasetv1 (356,927,742 raw bytes;9,457,769-byte compressed transport) is reused unchanged. New initial private assets are limited32MiB and the conditional accepted-head transfer400MiB. Exact dynamic source-bridge/head identities are frozen by their actual native producer receipts after grant, not fabricated now. Only newly created transient upload-check copies are removed after their hashes match; historical native files, original weights and scientific evidence remain intact. New notebooks are clear17-cell/eight-code-cell private, Internet OFF, exact pinned image, no_run publication only. **Nothing has been uploaded or enabled for C3 yet.**

## Decision and finite stop

My recommendation is to authorize this one fixed experiment, rather than another representation repair or changed objective. It directly tests predictive use of the actually improved representation while holding architecture, schedule, loss and original action criteria fixed. It can still yield a negative result. Source aliasing, small moving-cell mass, limited independent source diversity and teacher/free-run exposure mismatch are plausible limitations; they are hypotheses, not new C3 measurements.

The terminal result must distinguish fit completion, predictive conjunction, action conjunction, original tier, parity, actual inference latency, scripted demo, saved-output verification, actual image review, private delivery, rights and provider uncertainty. C0 remains default unless BOTH_PASS. Complete negative or partial science closes the stage honestly while preserving R4. Missing Phase7v1.1 originals, standalone Phase8originals, strict E1/E2/H32 physical support, detector/absence calibration, external generalization and independent replication remain inherited unresolved/unmeasured conditions. All original274 obligations and the complete1,512-row ledger survive byte-for-byte before additive entries. No C4/R5, tuning, new source, public release or further experiment is authorized.
'''
    with (REPORT/'C3_SCIENTIFIC_REVIEW_IMPLEMENTATION_AND_EXACT_RESOURCE_DECISION_EN.md').open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)
    rows=[]
    for number,line in enumerate(OUTLINE.read_text('utf-8').splitlines(),1):
        if not line.strip():continue
        rows.append(dict(line=number,text=line,status='REVIEWED_IMPLEMENTED_WHERE_APPLICABLE_PROTECTED_EXECUTION_NOT_GRANTED',
            inherited_override='M1-M8 operative; original wording preserved, not deleted',
            evidence=rel(REPORT/'C3_SCIENTIFIC_REVIEW_IMPLEMENTATION_AND_EXACT_RESOURCE_DECISION_EN.md')))
    with (REPORT/'C3_SOURCE_LINE_PREPARATION_CROSSWALK.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['protocol','freeze']);args=parser.parse_args()
    protocol() if args.phase=='protocol' else freeze()

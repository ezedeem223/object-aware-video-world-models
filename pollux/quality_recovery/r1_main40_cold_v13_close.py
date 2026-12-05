"""Truthful terminal saved-review record; never modifies original main or model."""
from __future__ import annotations
from .r1_main40_cold_v13_common import *
from .r1_main40_cold_v13_cold import ReusedLocals
from .r1_main40_saved_exact_recovery_science import source_result,weighted_index


def csv_text(headers,rows):
    import csv,io
    output=io.StringIO();writer=csv.writer(output,lineterminator='\n');writer.writerow(headers);writer.writerows(rows)
    return output.getvalue()


def csv_chunks(headers,rows):
    import csv,io
    text=io.StringIO();csv.writer(text,lineterminator='\n').writerow(headers);yield text.getvalue()
    for row in rows:
        text=io.StringIO();csv.writer(text,lineterminator='\n').writerow(row);yield text.getvalue()


def table(headers,rows):
    def cell(value):
        if isinstance(value,dict):value='; '.join(str(k)+': '+str(v) for k,v in value.items())
        return str(value).replace('|','/').replace('\n',' ')
    return '\n'+'\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                            ['| '+' | '.join(cell(v) for v in row)+' |' for row in rows])+'\n\n'


def close(protocol,seal,*,output=None,simulation=False):
    out=output or RUN
    reuse=Reuse(read(ROOT/protocol["primary_reuse_manifest_path"]),phase="close")
    require(not (out/'FINAL_SEAL.json').exists(),'One terminal close only')
    require(simulation==(protocol.get('synthetic_fixture') is True),'Separate simulation closure')
    start=time.monotonic()
    def write(name,value):return atomic(out/name,value,base=out,ceiling=protocol['limits']['private_bytes'])
    def check_closure():
        require(time.monotonic()-start<protocol['limits'].get('phase_seconds',{}).get('closure',300),'Closure elapsed bound')
    def stream(name,chunks):return atomic_stream(out/name,chunks,base=out,ceiling=protocol['limits']['private_bytes'],check=check_closure)
    primary=out/'PRIMARY_SAVED_ANALYSIS_PENDING_COLD.json';cold=out/'INDEPENDENT_RAW_SOURCE_CHECK.json'
    unsealed=[]
    locals_=[]
    for local in ReusedLocals(reuse):
        local.pop('unweighted_index')  # Do not retain the complete primary index.
        locals_.append(local)
    cold_record=read(cold) if verify_atomic(cold) else {}
    correct_cold='PASS_SYNTHETIC_REAL_ENGINE_INDEPENDENT_CHECK' if simulation else 'PASS_INDEPENDENT_SAVED40_RAW_SOURCE_AND_COMPLETE_GRAPH'
    valid=cold_record.get('status')==correct_cold and verify_atomic(out/'COLD_VERIFIER_COMPLETENESS_CERTIFICATE.json')
    valid=valid and not unsealed and len(locals_)==cold_record.get('source_count') and len({x['root']['root_id'] for x in locals_})==len(locals_)
    if not simulation:
        require(time.monotonic()-read(out/'GLOBAL_START.json')['monotonic_start']<protocol['limits']['whole_wall_seconds'],'Whole elapsed ceiling before closure')
        valid=valid and (out/'cold_FINISH.json').exists() and read(out/'cold_FINISH.json')['returncode']==0 and reuse.load('primary_FINISH.json')['returncode']==0
    if valid:
        families=reuse.load('FAMILY_GRAPH_PROVISIONAL_PENDING_COLD.json')['families']
        decision=source_result(locals_,families,cold_pass=True,synthetic=simulation)
        additional_outputs(protocol,locals_,families,decision,reuse,write)
        write('FAMILY_GRAPH_COMPLETE.json',{'status':'SYNTHETIC_SOFTWARE_ONLY' if simulation else 'INDEPENDENT_COMPLETE_FINITE_GRAPH',
              'families':families,'original_global_holdout_independence':'NOT_VERIFIED','code_sha':seal['code_bundle_sha']})
        matching=reuse.load('MATCHING_PRIMARY_RESULT.json')
        write('EXPOSURE_FINITE_AND_GLOBAL_UNCERTAINTY.json',{
              'finite_registered_state_signature_and_near_graph':'INDEPENDENTLY_RECONSTRUCTED',
              'global_historic_holdout_independence':'NOT_VERIFIED',
              'known_old_exposed_roots':sum(f['known_old_exposed'] for f in families),
              'cross_role_quarantined_roots':sum(f['cross_role_quarantine'] for f in families),
              'protected_original_DEV_TEST_FINAL_arrays_opened':0,
              'new_sources':0,'no_clean_global_claim_from_finite_index':True})
        def parts():
            for i,summary in enumerate(matching['certificates']):
                if 'subpartitions' in summary:pair=summary
                else:
                    pair=reuse.load('pair_progress/'+f'pair{i:03d}.json')['result']
                    require(pair['coverage_sha']==summary['coverage_sha'],'Final summary/full pair binding')
                for part in pair['subpartitions']:yield pair,part
        candidates=([*pair['root_pair'],part['kind'],part.get('action_sha','NOT_APPLICABLE'),part['status'],
                     part.get('left_count','NO_SHARED_STRATUM'),part.get('right_count','NO_SHARED_STRATUM'),
                     part.get('queried_windows',0),part.get('projected_candidates',0),part.get('full_predicate_calls',0)] for pair,part in parts())
        stream('ROOT_PAIR_PREDICATE_CANDIDATE_COUNTS.csv',csv_chunks(['Root1','Root2','Kind','Action key','Status','Earlier eligible windows','Later eligible windows','Queries','Projected candidates','Full predicate calls'],candidates))
        stream('ROOT_PAIR_EXACT_WITNESSES.jsonl',(canonical({'root_pair':pair['root_pair'],'subpartition':part['kind'],'witness':part['witness'],
               'predicate_contract_sha':protocol['predicate_contract_sha'],'status':'INDEPENDENTLY_VERIFIED_SUBPARTITION_FIRST_WITNESS'})+'\n' for pair,part in parts() if part.get('witness')))
        stream('ROOT_PAIR_NO_MATCH_CERTIFICATES.jsonl',(canonical({'root_pair':pair['root_pair'],'subpartition':part,'predicate_contract_sha':protocol['predicate_contract_sha']})+'\n' for pair,part in parts() if not part.get('witness')))
        # One original global first witness per root pair is the measured output,
        # not an unbounded list of every matching window or action subpartition.
        prefix=[{'root_pair':pair['root_pair'],'kind':pair['witness']['kind'],'source':pair['witness']['source'],
                 't':pair['witness']['t'],'other_source':pair['witness']['other_source'],'other_t':pair['witness']['other_t']}
                for pair in matching['certificates'] if pair['witness']]
        natural=[{'root_pair':pair['root_pair'],'t':part['witness']['t'],'other_t':part['witness']['other_t'],
                  'both_starts_in_registered_diagnostic_0_through_63':max(part['witness']['t'],part['witness']['other_t'])<=63}
                 for pair,part in parts() if part['kind']=='natural64' and part.get('witness')]
        write('SHARED_PREFIX_AND_TRUE_MATCH_DENSITY_NON_GATING_DIAGNOSTIC.json',{
              'scope':'NON_GATING_ORIGINAL_ROOT_PAIR_FIRST_WITNESS_LOCATIONS_NOT_TOTAL_WINDOW_MATCH_DENSITY','rows':prefix,
              'total_window_match_multiplicity':'NOT_AN_ORIGINAL_ESTIMAND_NOT_MEASURED',
              'natural64_subpartition_first_witnesses':natural,
              'natural64_pairs_with_both_first_witness_starts_0_through_63':sum(r['both_starts_in_registered_diagnostic_0_through_63'] for r in natural),
              'diagnostic_threshold':'Starts0..63 inclusive, precommitted temporal description only; never a predicate or family exclusion',
              'ball_phase_or_serve_from_window_position':'NOT_INFERRED',
              'early_match_does_not_certify_later_whole_episode_equality':True,'no_threshold_or_quarantine_change':True})
        write('ROOTWISE_E0_E1_E2_NEGATIVE_UNKNOWN_BY_ROLE.csv',csv_text(['Root','Role','Joint label','Dependent frame rows','Qualification'],
              [[x['root']['root_id'],x['root']['role'],label,count,'DESCRIPTIVE_VERIFIED_SOURCE_NOT_AUTOMATIC_FAMILY_ELIGIBILITY']
               for x in locals_ for label,count in x['root']['joint_classes'].items()]))
        write('SCORE_EPISODE_VIDEO_MASKS.jsonl',''.join(canonical({'root':x['root']['root_id'],'role':x['role'],
              'input_identity':x['input_identity'],'mask':m})+'\n' for x in locals_ for m in x['masks']))
        write('NATIVE64_REAL_POSITIVE_SEPARABILITY.csv',csv_text(['Root','Role','Parent','Pair','h','Native case','64 status','Native max','Native sum','64 max','64 sum'],
              [[x['root']['root_id'],x['role'],r['parent'],r['pair'],r['h'],r['case_kind'],r['status'],r['native_ROI_max_abs'],
                r['native_ROI_sum_abs'],r['processed64_ROI_max_abs'],r['processed64_ROI_sum_abs']]
               for x in locals_ for r in x['sensors'] if r['case_kind']=='E1_PRE_SCORE']))
        write('TRAINING_WINDOW_ACTION_OWNERSHIP.csv',csv_text(['Root','Role','Parent','Pair','Shifted start','Real targets','Equal history','Direct16 ownership'],
              [[x['root']['root_id'],x['role'],r['parent'],r['pair'],r['start'],r['all_real_targets_exist'],r['equal_observed_history'],r['direct_16_target_eligibility']]
               for x in locals_ for r in x['masks'] if r['stream']=='PAIRED_BRANCH_WINDOW']))
        write('DEV_SOURCE_QUALIFICATION_ONLY.json',{'status':'SOURCE_ONLY_NEVER_TRAIN','families':[f for f in families if f['role']=='DEV'],
              'current_DEV_to_TRAIN_promotion':False,'optimizer_authority':False,'new_model_result':'NOT_MEASURED'})
        if decision['status']=='SAVED_REVIEW_QUALIFIED_RECOMMEND_R1_SOURCE_GO':
            payload=''.join(canonical(r)+'\n' for r in weighted_index(ReusedLocals(reuse),families,raw_cold_pass=True,source_gate_pass=True))
            require(hashlib.sha256(payload.encode()).hexdigest()==cold_record['expected_weighted_index']['sha256'],'Entire final TRAIN-index independent formula checksum')
            write('TRAINING_SOURCE_INDEX_WEIGHTED.jsonl',payload)
            write('ROOTWISE_QUALIFICATION_MAP.json',{'source_qualification':'RECOMMENDED_PENDING_MASTER_OWNER_RECOGNITION',
                  'root_family_statuses':families,'original_provisional_files_unchanged':True,'optimizer_authority':False})
        else:
            require(not (out/'TRAINING_SOURCE_INDEX_WEIGHTED.jsonl').exists(),'Insufficient source evidence cannot create accepted training index')
    else:
        families=[]
        decision={'status':'SAVED_REVIEW_ABORT_INTEGRITY_OR_CAP','axes':'NOT_ESTABLISHED',
                  'original_unchanged':'R1_SOURCE_ABORT_INTEGRITY_OR_CAP','master_disposition':'R1_SOURCE_NO_GO_STOP',
                  'local_complete_receipts':len(locals_),'local_status':'PROVISIONAL_NOT_FAMILY_QUALIFIED',
                  'independent_graph_source_gate':'NOT_ESTABLISHED','R2_D1_C0_C1_FINAL':'NOT_RUN'}
    decision.update(new_run_id=out.name,original_run_id=ORIGINAL.name,protocol_sha=seal['protocol_sha'],code_bundle_sha=seal['code_bundle_sha'],
                    primary_reused_from=reuse.manifest['old_run_id'],primary_executions_in_this_run=0,new_model_improvement='NOT_MEASURED',master_R1_GO_automatically_issued=False,retry_resume=0,
                    real_source_claim=not simulation,root_local_receipts=len(locals_),unsealed_local_receipts=unsealed)
    compute={}
    compute['primary_reused_historic_cost_not_new_execution']=reuse.load('primary_WORKER_RECEIPT.json')
    for name in ('cold',):
        path=out/(name+'_WORKER_RECEIPT.json')
        if path.exists():compute[name]=read(path)
    write('SAVED_REVIEW_COMPUTE_AND_READ_LEDGER.json',{'readers':compute,'independent_raw_check_receipt':cold_record.get('resource_receipt','NOT_COMPLETED'),
          'original_array_read_during_closure':0,'provisional_receipts_remain_immutable':True,
          'real_source_claim':not simulation,'old_seconds_transferred':False})
    write('SAVED_REVIEW_FINAL_DECISION.json',decision)
    phases=[(p.name,read(p)) for p in sorted(out.glob('*_FINISH.json'))]
    scientific=['# MAIN40 saved-only exact source recovery: complete final scientific record\n',
                '**New analytical result: '+decision['status']+'. Original main remains ABORT / NO_GO_STOP.**\n',
                'SYNTHETIC SOFTWARE FIXTURE ONLY. No real MAIN40 source read or scientific qualification.\n' if simulation else
                'This is one separately authorized analysis of the identical40 sealed files. No new source, ROM/ALE, GPU, model/codec forward, optimizer, FINAL or publication. All source-local descriptions were sealed PROVISIONAL before the global family join. The new result cannot overwrite the original aborted experiment or automatically confer master R1 GO.\n',
                table(['Decision field','Actual value'],decision.items()),
                '## Actual reader/resource stage receipts\n',table(['Stage','Recorded outcome'],phases),
                table(['Independent raw checker field','Recorded value'],[(k,v) for k,v in cold_record.items() if k!='root_results']),
                '## All source-local measured quantities and qualifications\n',
                'On abort or failed qualification, these remain descriptive and PROVISIONAL_NOT_FAMILY_QUALIFIED. Unknown or unverified independence is not a measured zero. A real score/serve does not invalidate continuing genuine video, while strict E1 is censored at the first either-arm boundary. Repeat1 and sibling arms are not independent families.\n']
    for local in locals_:
        r=local['root'];scientific+=['### Root '+str(r['slot'])+' / '+r['role']+' / '+r['root_id']+'\n',
                    table(['Input/provisional field','Recorded value'],[(k,v) for k,v in local.items() if k not in ('root','unweighted_index','masks','pair_cases','sensors','controls','signatures','old_edges','pages','timing','repeat_tapes','states')]),
                    table(['Source scientific field','Measured value'],[(k,v) for k,v in r.items() if k!='natural_transition_keyset']),
                    'Distinct observed natural-transition key count before final family exclusion: '+str(len(r['natural_transition_keyset']))+'.\n',
                    table(['Parent','Arm pair','h','Strict joint label','First either boundary','E0 difference'],[[x['parent'],x['pair'],x['h'],x['joint_label'],x['first_boundary_either'],x['E0_difference']] for x in local['pair_cases']]),
                    table(['Parent','Arm pair','Negative predicate','Observed interval'],[[x['parent'],x['pair'],x['kind'],x['interval']] for x in local['controls']]),
                    table(['Parent','Pair','h','Native class','Native64 status','Native ROI max','64 ROI max'],[[x['parent'],x['pair'],x['h'],x['case_kind'],x['status'],x['native_ROI_max_abs'],x['processed64_ROI_max_abs']] for x in local['sensors']]),
                    table(['Parent','Pair','First E1 h','First boundary','Pulse'],[[x['parent'],x['pair'],x['first_pre_score_h'],x['first_boundary_either'],x['pulse_length']] for x in local['timing']])]
    scientific+=['## Every finite family/role outcome\n',table(['Root','Family','Members','Old exposed','Cross-role quarantine','Novel eligible'],
                [[f['root_id'],f['family_id'],f['members'],f['known_old_exposed'],f['cross_role_quarantine'],f['novel_independent_unit_eligible']] for f in families]),
                '## Next bounded decision\n',
                'If and only if a qualified saved-only recommendation was produced, request separate explicit owner recognition of that post-abort evidence for master R1 and a separate master R2 scope for paired selected-D1 representation checking. Otherwise stop with this exact undercoverage/scientific failure/abort. No new seeds, altered matching rule, free reanalysis, model forward or optimizer follows. R3 actual C0, optional R4 matched C1, R5 H8/H16/H32 and sealed FINAL, R6 paper/repo/CV and original phases8-10 retain their original future obligations.\n']
    if valid:
        scientific+=['## Every finite root-pair certificate\n',
                    table(['Roots','Status','Coverage SHA','Original first witness'],
                          [[r['root_pair'],r['status'],r['coverage_sha'],r['witness']] for r in matching['certificates']]),
                    '## Shared-opening and true-match explanation (non-gating)\n',
                    table(['Metric','Observed value'],[("Natural64 witnessed pairs",len(natural)),
                          ('Both natural64 first starts0..63',sum(r['both_starts_in_registered_diagnostic_0_through_63'] for r in natural)),
                          ('All window-pair match multiplicity','NOT_MEASURED_NOT_AN_ORIGINAL_ESTIMAND'),
                          ('Ball phase inferred from position alone','NOT_INFERRED')])]
    if not simulation:
        scientific+=['## Original main40 execution and historical record, reproduced verbatim\n',
                     (ROOT/'reports/quality_recovery/R1_MAIN40_V12_ACTUAL_SAVED_REVIEW_COMPLETE_REPORT_EN.md').read_text(encoding='utf-8')]
    write('SAVED_REVIEW_FINAL_SCIENTIFIC_REPORT_EN.md','\n'.join(scientific))
    write('R1_SOURCE_RECOVERY_OWNER_DISPOSITION_PACKET.md','# Saved-only recovery owner disposition\n\n'+
          'Actual new result: '+decision['status']+'. The original main remains ABORT. A qualified recommendation is not automatic master R1 recognition. All proposed downstream model work remains NOT_RUN.\n')
    write('R1_TO_R2_HANDOFF_IF_PERMITTED.md','# Conditional R1 to R2 handoff\n\n'+
          'Source assessment: '+decision['status']+'. R2 is NOT_RUN. Only after independent saved-source qualification and explicit owner acceptance may a separately bounded R2 examine native-source to64 toselected-D1 encode/decode effect preservation. Preserve D1/768 and TF4000 identities and all negative evidence. No C0/C1 training, FINAL access, new data or third training arm is authorized by this file.\n')
    require(time.monotonic()-start<protocol['limits'].get('phase_seconds',{}).get('closure',300),'Finite closure reserve')
    write('PRIMARY_REUSE_CLOSURE_READ_LEDGER.json',reuse.receipt())
    # A cold/close payload seal cannot hash a file still owned by a live writer.
    # The outer supervisor binds those operational files only after guardian exit.
    volatile={'GUARDIAN_LAST_STATE.json','GUARDIAN_TERMINAL.json','close.log','close_FINISH.json',
        'close_WORKER_RECEIPT.json','SUPERVISOR_FALLBACK_SLOT.receipt','EXTERNAL_STUDY_TERMINAL_RECEIPT.json'}
    def payload_file(path):
        return path.is_file() and path.name not in volatile and not path.name.endswith('.new')
    final={'status':'CLOSED_SYNTHETIC_ENGINE_TEST' if simulation else 'CLOSED_ONE_SAVED_REVIEW_NO_RETRY','decision':decision['status'],
           'files':{p.relative_to(ROOT).as_posix():fingerprint(p) for p in sorted(out.rglob('*')) if payload_file(p)},
           'seal_scope':'IMMUTABLE_PAYLOAD_ONLY_OPERATIONAL_WRITERS_ARE_EXTERNALLY_SEALED_AFTER_EXIT',
           'excluded_live_operational_names':sorted(volatile),
           'original_source_seal_reference':'694895571000d5365fdc30e6dea26c80213205a61343026daeb288f6eb778649',
           'protocol_sha':seal['protocol_sha'],'code_bundle_sha':seal['code_bundle_sha'],'real_source_claim':not simulation}
    for name,identity in final['files'].items():require(fingerprint(ROOT/name)==identity,'Final new saved-review byte readback')
    # Commit a final science seal only after immutable byte verification succeeds.
    write('FINAL_SEAL.json' if valid else 'ABORT_CLOSURE_SEAL.json',final)
    print(canonical(decision),flush=True)


def additional_outputs(protocol,locals_,families,decision,reuse,write):
    contract=read(ROOT/protocol['gate_contract_path'])
    rows=[]
    for role,criteria in contract['requirements'].items():
        for key,minimum in criteria.items():
            actual=decision['axes'][role][key]
            rows.append([role,key,minimum,actual,'PASS' if actual>=minimum else 'FAIL',
                'MANDATORY_PRE_OUTCOME_EXECUTABLE_AND_AUTHORIZED_PROTOCOL',contract['executable']['sha256']])
    for key in ('policy_overlap_ok','natural_diversity_ok'):
        rows.append(['BOTH_ROLES',key,True,decision['axes'][key],
            'PASS' if decision['axes'][key] else 'FAIL','MANDATORY_PRE_OUTCOME_EXECUTABLE_AND_AUTHORIZED_PROTOCOL',contract['executable']['sha256']])
    rows.append(['BOTH_ROLES','strict_E2_collision_truth','NO_NEW_R1_NUMERIC_GATE','NOT_PASSED',
        'NOT_ESTABLISHED','SEPARATE_SOURCE_DESCRIPTOR_NOT_REDEFINED_AS_E1',contract['executable']['sha256']])
    write('R1_GATE_AXIS_TABLE.csv',csv_text(['Role','Axis','Required','Observed','Status','Authority','Executable SHA'],rows))
    attrition={}
    for role in ('TRAIN','DEV'):
        role_rows=[r for r in families if r['role']==role]
        clean=[r for r in role_rows if r['novel_independent_unit_eligible']]
        attrition[role]={'roots':len(role_rows),'all_component_ids':sorted({r['family_id'] for r in role_rows}),
            'mixed_role_root_rows':sum(r['cross_role_quarantine'] for r in role_rows),
            'old_exposed_root_rows':sum(r['known_old_exposed'] for r in role_rows),
            'eligible_root_rows':len(clean),'eligible_components':len({r['family_id'] for r in clean}),
            'evaluable_components':decision['axes'][role]['evaluable_families'],
            'denominators_not_interchangeable':True}
    matching=reuse.load('MATCHING_PRIMARY_RESULT.json')
    bound=monotone_dev_bound([x['root'] for x in locals_],matching['edges'])
    bound.update(status='ONLY_AFTER_FULL_COLD_GRAPH_EQUALITY',required_DEV=contract['requirements']['DEV']['evaluable_families'],
        attrition=attrition,global_historic_holdout_independence='NOT_VERIFIED',
        training_weighted_index_permitted=decision['status']=='SAVED_REVIEW_QUALIFIED_RECOMMEND_R1_SOURCE_GO')
    write('FAMILY_ATTRITION_AND_UPPER_BOUND.json',bound)
    write('PRIVATE_FIGURE_READY_ATTRITION.csv',csv_text(['Role','Root occurrences','Eligible roots','Eligible components','Evaluable components'],
        [[role,r['roots'],r['eligible_root_rows'],r['eligible_components'],r['evaluable_components']] for role,r in attrition.items()]))
    write('PRIVATE_FIGURE_READY_FAMILY_GRAPH.csv',csv_text(['Root','Role','Family','Mixed','Old exposed','Eligible'],
        [[r[k] for k in ('root_id','role','family_id','cross_role_quarantine','known_old_exposed','novel_independent_unit_eligible')] for r in families]))

"""Independent raw reopen, source validation, complete pair cover and graph check."""
from __future__ import annotations
from collections import Counter,defaultdict
from .r1_main40_cold_v13_common import *
from .r1_main40_cold_v13_common import prior as _v12_bindings
from .r1_main40_saved_exact_recovery_reader import load_root
from .r1_main40_saved_exact_recovery_cold_source import source_check
from .r1_main40_saved_exact_recovery_cold_index import verify
from .r1_main40_cold_v13_completeness import scheduled_sources,check as complete_local_records


def expected_weighted_digest(locals_,families):
    """Independent formula; no import of producer weight/effect helper."""
    import copy
    family={f['root_id']:f for f in families};frequency=Counter();keys=defaultdict(set);classes=defaultdict(set)
    for item in locals_:
        root=item['root'];f=family[root['root_id']];p=root['policy']
        if not f['cross_role_quarantine'] and not f['known_old_exposed']:classes[root['role'],p].add(f['family_id'])
        for w in item['unweighted_index']:
            population=w['population'];key=w['source_window_key']
            frequency[f['family_id'],p,population,key]+=1;keys[f['family_id'],p,population].add(key)
    digest=hashlib.sha256();count=0
    for item in locals_:
        p=item['root']['policy']
        for original in item['unweighted_index']:
            w=dict(original);f=family[w['root_id']];fid=f['family_id'];population=w['population'];freq=frequency[fid,p,population,w['source_window_key']]
            weight=(.75 if population=='NATURAL' else .25)/(len(keys[fid,p,population])*freq)
            allowed=w['role']=='TRAIN' and not f['cross_role_quarantine'] and not f['known_old_exposed']
            family_class=1/max(1,len(classes[w['role'],p]))
            w.update(family_id=fid,family_weight=f['family_weight'],source_window_multiplicity=freq,policy_class_weight=.5,
                     family_class_unit_weight=family_class,effective_within_family_window_weight=weight,
                     training_allowed=allowed,new_independent_evidence_eligible=not f['cross_role_quarantine'] and not f['known_old_exposed'])
            if population=='BRANCH':
                parent,arm=w['stream'].split(':');parent=int(parent[1:]);lo=w['start']+1;hi=w['start']+16
                matched=lambda r:r['root_id']==w['root_id'] and r['parent']==parent and arm in r['pair'].split('_vs_') and lo<=r['h']<=hi
                w.update(accepted_pre_score_E1=any(matched(r) and r['joint_label']=='E1_PRE_SCORE' for r in item['pair_cases']),
                         unconfounded_native64=any(matched(r) and r['case_kind']=='E1_PRE_SCORE' and r['status']=='NATIVE_BALL_EFFECT_VISIBLE_64' for r in item['sensors']),
                         effect_labels_available=True)
            w['effect_annotation_status']='PAIRED_SOURCE_LABELS' if w['effect_labels_available'] else 'NOT_ANNOTATED_UNPAIRED_VIDEO_NOT_A_PHYSICAL_NEGATIVE'
            w['effective_C0_sampling_mass']=.5*family_class*weight if allowed else 0
            digest.update((canonical(w)+'\n').encode());count+=1
    return {'sha256':digest.hexdigest(),'rows':count,'status':'INDEPENDENT_FORMULA_ONLY_NOT_RELEASED_TRAIN_INDEX'}


def run(protocol,seal,budget,*,inputs=None,output=None,legacy_prep=None,simulation=False):
    reuse=Reuse(read(ROOT/protocol["primary_reuse_manifest_path"]),phase="cold")
    ORIGINAL=inputs if inputs is not None else globals()['ORIGINAL']
    RUN=output if output is not None else globals()['RUN']
    OLDPREP=legacy_prep if legacy_prep is not None else globals()['OLDPREP']
    require(simulation==(protocol.get('synthetic_fixture') is True),'Independent explicit simulation/real boundary')
    require((RUN.resolve().is_relative_to(PREP) and ORIGINAL.resolve()==(ROOT/protocol['simulation_inputs']).resolve() and OLDPREP.resolve()==(ROOT/protocol['simulation_legacy_prep']).resolve() and ORIGINAL.resolve().is_relative_to(_v12_bindings.PREP.resolve())) if simulation else
            (ORIGINAL==globals()['ORIGINAL'] and RUN==globals()['RUN'] and OLDPREP==globals()['OLDPREP']), 'Cold namespace boundary')
    import cv2
    cv2.setNumThreads(1)
    manifest=read(ORIGINAL/'FINAL_SEAL.json')['files']
    ident=lambda path:manifest[Path(path).relative_to(ROOT).as_posix()]
    capture=bound_json(ORIGINAL/'CAPTURE_RESULT.json',ident(ORIGINAL/'CAPTURE_RESULT.json'))
    sources=capture['sources'];require(len(sources)==(4 if simulation else 40) and all(bool(s.get('synthetic_fixture'))==simulation for s in sources),'Cold exact actual or declared synthetic source scope')
    def ledger(name):return list(bound_jsonl(ORIGINAL/name,ident(ORIGINAL/name)))
    receipts=ledger('GENUINE_STEP_RETURNS.jsonl');selections=ledger('PAST_ONLY_SELECTION_AND_POLICY.jsonl')
    review=bound_json(ORIGINAL/'ACTUAL_VISUAL_REVIEW.json',ident(ORIGINAL/'ACTUAL_VISUAL_REVIEW.json'))
    require((simulation and review['opened_images']==[]) or (review['review_complete'] is True and len(review['opened_images'])==268),'Historical actual image review or explicit no-real-image fixture')
    context={'source_receipts':receipts,'receipt':{r['key']:r for r in receipts},'positions':{r['key']:i for i,r in enumerate(receipts)},
             'actor_rows':{(r['slot'],r['h']):r for r in selections if r['kind']=='NATURAL_POLICY'},
             'selection_rows':{(r['slot'],r['h']):r for r in selections if r['kind']=='PARENT_SELECTION'},
             'opened':{r['file']['path']:r for r in review['opened_images']},'require_review':not simulation,
             'protocol':read(OLDPREP/'R1_MAIN_FROZEN_PROTOCOL.json')}
    old=bound_json(OLDPREP/'R1_MAIN_FINITE_OLD_TRAIN_AND_PILOT_EXPOSURE_INDEX.json',protocol['old_exposure_index'])
    specs=scheduled_sources(sources,context['protocol']['schedule'])
    old_keys={(r['kind'],r['sha256'],r.get('aligned20_action_sha256',r.get('aligned20_actions_sha256'))) for r in old['rows']}
    old_pixels={(r['kind'],r['sha256']) for r in old['rows']};old_states=set(old['states'])
    windows=[];locals_=[];signatures=[];states=[];results=[]
    def write(path,obj):return atomic(RUN/path,obj,base=RUN,ceiling=protocol['limits']['private_bytes'])
    for source in sources:
        budget.check()
        local=reuse.load('rootwise_provisional/'+f'root{source["slot"]:02d}.json')
        require(local['input_identity']==source['arrays'] and local['predicate_contract_sha']==protocol['predicate_contract_sha'] and local['family_qualified'] is False,'Exact input/provisional scope')
        values=load_root(source,'cold',budget,allowed_base=ORIGINAL)
        completeness=complete_local_records(source,values,local,budget)
        result=source_check(source,specs[source['slot']],values,local,context,budget.check)
        result['v13_record_completeness']=completeness
        for w in result['windows']:
            w['ordinal']=len(windows)
            w['window_id']=sha([w['root'],w['source'],w['t'],len(w['coordinates']),w['actions_sha'],w['ordinal']])
            windows.append(w)
        signatures.extend(result['signatures']);states.extend(result['states']);locals_.append({'root':local['root'],'signatures':local['signatures']})
        raw_result={k:v for k,v in result.items() if k!='windows'}
        results.append(raw_result)
        write(Path('cold_root_progress')/f'root{source["slot"]:02d}.json',{'result':raw_result,'source_identity':source['arrays'],
              'scope':'INDEPENDENT_LOCAL_DESCRIPTIVE_VERIFIED_NOT_YET_FAMILY_QUALIFIED','resource_receipt':budget.receipt()})
        print(canonical({'source_slot':source['slot'],'phase':'INDEPENDENT_RAW_LOCAL_CHECKED','windows':len(windows)}),flush=True)
        del values,result
    def pair_claim(index,pair):
        payload=reuse.load('pair_progress/'+f'pair{index:03d}.json')
        require(payload['protocol_sha']==reuse.manifest['old_protocol_sha'] and payload['predicate_contract_sha']==protocol['predicate_contract_sha'],'Pair certificate protocol binding')
        require(payload['result']['root_pair']==pair,'Exact original root-pair identity')
        return payload['result']
    cold_sequence=0
    independently_validated_edges=[]
    def pair_progress(result):
        nonlocal cold_sequence
        write(Path('cold_pair_progress')/f'pair{cold_sequence:03d}.json',{'result':result,'predicate_contract_sha':protocol['predicate_contract_sha'],
              'protocol_sha':seal['protocol_sha'],'independent_source_inventory':True})
        if result.get('witness'):
            independently_validated_edges.append(result['witness'])
            value=monotone_dev_bound(sources,independently_validated_edges)
            value.update(predicate_contract_sha=protocol['predicate_contract_sha'],
                source_array_sha_by_root={s['root_id']:s['arrays']['sha256'] for s in sources},
                source_of_witnesses='COLD_RAW_RECONSTRUCTED_FULL_PREDICATE_NOT_PRIMARY_FLAGS')
            write(Path('partial_monotone_bounds')/f'pair{cold_sequence:03d}.json',value)
        cold_sequence+=1
    matching=verify(windows,[s['root_id'] for s in sources],budget,claimed=reuse.load('MATCHING_PRIMARY_RESULT.json'),
                    claimed_pair_provider=pair_claim,progress=pair_progress,retain_certificates=False)
    require(len(matching['certificates'])==(6 if simulation else 780),'Every original finite new/new root pair certified')
    # Independently cover all exact state/signature equivalence classes and old
    # exposure, then union complete near relations. No producer family helper.
    members={s['root_id']:{s['root_id']} for s in sources};old_matched=set();seen_states={};seen={}
    def union(a,b):
        group=members[a]|members[b]
        for root in group:members[root]=group
    state_byroot=defaultdict(set)
    for rid,state in states:
        state_byroot[rid].add(state)
        if state in old_states:old_matched.add(rid)
        if state in seen_states:union(rid,seen_states[state])
        else:seen_states[state]=rid
    raw_signatures=set(signatures)
    for kind,digest,rid,label,t,action in signatures:
        key=kind,digest,action
        if key in old_keys:old_matched.add(rid)
        if key in seen:union(rid,seen[key])
        else:seen[key]=rid
    for e in matching['edges']:union(e['root'],e['other'])
    exact,adapted_disclosures=adapt_disclosures(reuse.load('EXACT_EXPOSURE_PRIMARY_RESULT.json')['edges'],locals_)
    for e in exact:
        budget.check()
        if e['kind'] in ('INITIAL_FULLSTATE','FULLSTATE'):
            require(e['sha256'] in state_byroot[e['root']],'Reported state witness exists in raw source')
            if e.get('other'):require(e['sha256'] in state_byroot[e['other']],'Both ends of state edge')
            if e.get('old'):require(e['sha256'] in old_states,'Old state witness exists')
        else:
            nw=e.get('new_witness');prior=e.get('earlier')
            require(nw is not None,'Signature witness carries real window identity')
            require((nw['kind'],nw['sha256'],nw['root_id'],nw['source'],nw['t'],nw['aligned20_actions_sha256']) in raw_signatures,'Reported signature source window rederived')
            if e.get('other'):
                require(prior is not None and (prior['kind'],prior['sha256'],prior['root_id'],prior['source'],prior['t'],prior['aligned20_actions_sha256']) in raw_signatures,'Other signature witness rederived')
            if e.get('old'):require((nw['kind'],nw['sha256'],nw['aligned20_actions_sha256']) in old_keys,'Exact old aligned exposure')
            if e['kind']=='OLD_PIXEL_MATCH_DIFFERENT_ACTION_DISCLOSE':require((nw['kind'],nw['sha256']) in old_pixels,'Disclosed unaligned old pixel match')
    families=reuse.load('FAMILY_GRAPH_PROVISIONAL_PENDING_COLD.json')['families'];byroot={s['root_id']:s for s in sources}
    require(len(families)==len(sources),'One final family record for every root')
    for f in families:
        group=members[f['root_id']];cross=len({byroot[x]['role'] for x in group})>1;exposed=bool(group&old_matched)
        require(f['members']==sorted(group) and f['family_id']=='PROSPECTIVE_FINITE_'+sha(sorted(group))[:20],'Independent graph component equivalence')
        require(f['cross_role_quarantine']==cross and f['known_old_exposed']==exposed and f['novel_independent_unit_eligible']==(not cross and not exposed),'Independent entire-component role/old exposure')
        require(f['family_weight']==1/len(group),'Independent conditional-family weight')
    native=Counter()
    for i,row in enumerate(bound_jsonl(ORIGINAL/'NATIVE_CALL_TRACE.jsonl',ident(ORIGINAL/'NATIVE_CALL_TRACE.jsonl'))):
        if i%4096==0:budget.check()
        native[row['category']]+=1
    require(dict(native)==capture['native_counts'] and native['environment_steps']==sum(r['checked_steps'] for r in results)
            and all(v<=context['protocol']['source_caps'][k] for k,v in native.items()),'Original source-step/native denominators and frozen caps')
    checksum=expected_weighted_digest(ReusedLocals(reuse),families)
    write('COLD_VERIFIER_COMPLETENESS_CERTIFICATE.json',{'status':'PASS_INDEPENDENT_EXACT_SOUNDNESS_AND_COMPLETENESS',
          'near_pair_cover':matching,'all780_pairs':not simulation,'exact_state_and_signature_classes_rederived':True,
          'sound_edges':len(matching['edges']),'missed_edges':0,'false_positive_edges':0,'component_equivalence':True,
          'predicate_contract_sha':protocol['predicate_contract_sha'],'original_old_holdout_independence':'NOT_VERIFIED','real_source_claim':not simulation})
    write('PRIMARY_COLD_COMPARISON.json',{'status':'COMPLETE_FROZEN_INDEPENDENT_CHECK','primary_reused_from':reuse.manifest['old_run_id'],'schema_only_disclosure_locations_added':adapted_disclosures,'primary_not_rerun':True})
    write('PRIMARY_REUSE_COLD_READ_LEDGER.json',reuse.receipt())
    write('INDEPENDENT_RAW_SOURCE_CHECK.json',{'status':'PASS_SYNTHETIC_REAL_ENGINE_INDEPENDENT_CHECK' if simulation else 'PASS_INDEPENDENT_SAVED40_RAW_SOURCE_AND_COMPLETE_GRAPH',
          'root_results':results,'source_count':len(sources),'checked_steps':sum(r['checked_steps'] for r in results),
          'checked_tapes':sum(r['checked_tapes'] for r in results),'gallery_cells':sum(r['checked_gallery_cells'] for r in results),
          'expected_weighted_index':checksum,'resource_receipt':budget.receipt(),'producer_acceptance_imported':False,
          'shared_basis':'Historical cold measurement primitives and canonical geometry format; newly independent exact graph prefilter',
          'external_human_validation':False,'old_global_holdout_independence':'NOT_VERIFIED','new_model_native_GPU_FINAL':'NOT_RUN','real_source_claim':not simulation})


class ReusedLocals:
    def __init__(self,reuse):self.reuse=reuse
    def __iter__(self):
        for source in self.reuse.manifest['roots']:
            yield self.reuse.load('rootwise_provisional/'+f'root{source["slot"]:02d}.json')
    def __len__(self):return len(self.reuse.manifest['roots'])

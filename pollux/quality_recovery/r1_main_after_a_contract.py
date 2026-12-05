"""Prospective post-A source contract. Pure functions; no simulator/model IO."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict
import hashlib
import math
from .r1_main_after_a_io import require,sha

NTRAIN=24
NDEV=16
L=2048
P=6
H=32
MEMORY=2*1024**3
DISK=24*1024**3
PHASE_SECONDS={'critical_mock_and_startup':300,'capture':3000,'analysis':3000,'actual_private_review':3600,'cold_verifier':3600,'closure':300,'parent_overhead_and_failure_reserve':600}
POLICIES=('INTERCEPT_MIX','INDEPENDENT_BLOCKS')
STRATA=(('REACHABLE',64,319,2,6),('REACHABLE',320,575,7,16),('BALL_NEGATIVE_OPPORTUNITY',576,831,0,0),
        ('REACHABLE',832,1087,2,6),('REACHABLE',1088,1535,7,16),('BALL_NEGATIVE_OPPORTUNITY',1536,2015,0,0))
MEANINGS=('NOOP','FIRE','RIGHT','LEFT','RIGHTFIRE','LEFTFIRE')

def schedule():
    # Interleave roles to avoid making collection time itself a role-specific policy.
    rows=[];counts=Counter()
    for slot in range(NTRAIN+NDEV):
        role=('TRAIN','DEV','TRAIN','DEV','TRAIN')[slot%5]
        j=counts[role];counts[role]+=1
        rows.append({'slot':slot,'role':role,'role_ordinal':j,'seed':2026112400+slot,
            'policy':POLICIES[j%2],'policy_namespace':[20261123,1 if role=='TRAIN' else 2,j],
            'ancestry':f'NEW_MAIN_V34_RESET_EVENT_{slot:02d}','prior_exposure':'NOT_MEASURED','actual_family':'NOT_MEASURED'})
    require(counts=={'TRAIN':NTRAIN,'DEV':NDEV},'Fixed roles')
    return rows

def caps(n=NTRAIN+NDEV,length=L,parents=P):
    steps=n*(length+parents*3*2*H);q=n*parents;returns=n+steps
    return {'environment_creations':1,'environment_resets':n,'environment_steps':steps,'environment_closes':1,
        'ALEInterface_creations':1,'ALE.setLoggerMode':1,'ALE.setFloat':1,'ALE.setBool':1,'ALE.setInt':2+n,
        'ALE.loadROM':1+n,'ROM_path_resolution':1+n,'ROM_registry_json_reads':1,'ROM_md5_byte_reads':1+n,'ROM_sha256_byte_reads':2,
        'ALE.getMinimalActionSet':1,'ALE.getScreenDims':1,'ALE.getInt':1,'ALE.getFloat':1,'ALE.getBool':1,'action_meanings':1,
        'ALE.reset_game':n,'ALE.getScreenRGB':returns,'ALE.lives':returns,'ALE.getEpisodeFrameNumber':returns,'ALE.getFrameNumber':returns,
        'ALE.act':4*steps,'ALE.game_over':steps,'ALE.game_truncated':steps,'ALE.getRAM':steps,'preprocessing_calls':returns,
        # Natural tape is complete before forks: one parent clone +12 branch
        # start/end clones, with no unnecessary natural-resume clone/restore.
        'ALE.cloneSystemState':13*q+n,'ALE.restoreSystemState':6*q,'ALEState.serialize':13*q+n,'ALEState.mode':q+n,'ALEState.difficulty':q+n}

def storage(n=NTRAIN+NDEV,length=L,parents=P):
    frames=n*(length+parents*6*H+1);steps=frames-n
    raw_rgb=frames*100800;processed=frames*12288
    vectors=steps*(128+8+8+2+3*8)+n*(parents*13+1)*65536
    root_payload=math.ceil((raw_rgb+processed+vectors)/n)
    # Deflate can expand incompressible bytes; this bound does not assume Pong compression.
    zip_source=math.ceil((raw_rgb+processed+vectors)*1.002)+n*1024**2
    pages=n*4*math.ceil(parents/3);gallery=pages*(4+9*164)*1880*3+pages*65536
    index_trace_reserve=2*1024**3
    total=zip_source+root_payload+gallery+index_trace_reserve
    peak_ram=root_payload*3+256*1024**2+256*1024**2
    return {'saved_frame_occurrences_with_initial':frames,'logical_steps':steps,'uncompressed_native_RGB_bytes':raw_rgb,
        'uncompressed_processed64_bytes':processed,'RAM_vectors_states_upper_bytes':vectors,'source_ZIP_upper_bytes':zip_source,
        'one_atomic_root_pending_reserve_bytes':root_payload,'maximum_gallery_pages':pages,'uncompressed_gallery_upper_bytes':gallery,
        'index_trace_overhead_reserve_bytes':index_trace_reserve,'total_private_upper_bytes':total,'peak_RAM_bound_bytes':peak_ram,
        'approved_proposed_disk_bytes':DISK,'approved_proposed_memory_bytes':MEMORY,'no_compression_ratio_assumed':True}

def verify_resources(disk=DISK,memory=MEMORY,**kwargs):
    value=storage(**kwargs);require(disk>=value['total_private_upper_bytes'],'Storage lower bound/source+pending+galleries+trace')
    require(memory>=value['peak_RAM_bound_bytes'],'Transient root copies and buffers')
    return value

def actor(past,kind,draw,block_action,offset):
    require(kind in POLICIES and 0<=draw<1 and block_action in (0,2,3),'Exact actor inputs')
    preferred=0
    if past is not None:
        from .r1_main_policy import PastWindow
        require(type(past) is PastWindow,'Closed observed-past interface');past.validate()
        last=past.observations[-1]
        if last.ball is not None and last.player is not None:
            target=(last.ball[1]+last.ball[3])/2+offset;center=(last.player[1]+last.player[3])/2
            preferred=2 if target<center-4 else 3 if target>center+4 else 0
    probs={a:(.6 if a==preferred else .2) for a in (0,2,3)} if kind=='INTERCEPT_MIX' and past is not None else {a:1/3 for a in (0,2,3)}
    limit=0.
    for action in (0,2,3):
        limit+=probs[action]
        if draw<limit:return action,probs[action]
    return 3,probs[3]

def select_parent(past,stratum):
    from .r1_main_policy import choose_parent
    outcome=choose_parent(past,stratum[0])
    if outcome['eligible'] and stratum[0]=='REACHABLE':
        tau=outcome.get('estimated_arrival')
        # Read the pure helper's actual key rather than assuming a scientific field.
        if tau is None:
            b=past.observations[-1].ball;old=past.observations[-2].ball
            vx=b[0]-old[0];tau=(140-b[2])/vx if vx>0 else float('inf')
        if not stratum[3]<=tau<=stratum[4]:return {'eligible':False,'reason':'OUTSIDE_FROZEN_TIME_TO_CONTACT_STRATUM','past_proxy':outcome}
    return outcome

def branch_actions(pulse,seed,parent_slot):
    """A randomized tail is fixed before arms; identical tail within the parent.

    This changes the old universal-NOOP tail prospectively, not old labels.
    The initial pulse plus NOOP throughh16 preserves the exact direct16 action
    question. Four-step blocks ath17-32 use an independent parent-tail PRNG.
    """
    import numpy as np
    require(pulse in (1,2,4,8),'Finite pulse menu')
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,20261123,parent_slot,713])))
    tail=[0]*(16-pulse);draws=[]
    while len(tail)<H-pulse:
        u=float(rng.random());action=0 if u<.5 else 2 if u<.75 else 3
        draws.append({'draw':u,'action':action,'conditional_probability':.5 if action==0 else .25})
        tail.extend([action]*min(4,H-pulse-len(tail)))
    arms=[{'arm':name,'actions':[action]*pulse+tail,'training_weight':1/3,'proof_repeat_weight':0} for name,action in (('UP',2),('DOWN',3),('NOOP',0))]
    require(all(len(r['actions'])==32 for r in arms),'Exactly32 action/successor pairs')
    return {'arms':arms,'common_tail':tail,'tail_draws':draws,'tail_policy':'PULSE_THEN_NOOP_THROUGH16_THEN4STEP_HALF_NOOP_QUARTER_UP_DOWN',
        'tail_prng_seed':[seed,20261123,parent_slot,713],'prospective_tail_change_requires_owner_protocol_approval':True}

def masks(terminated,truncated,reset,boundary,qualified):
    """True terminal successor is genuine; only its later fabricated joins fail."""
    n=len(terminated);require(len(truncated)==len(reset)==len(qualified)==n,'Aligned source masks')
    video=[];pre=[];dead=False
    for i in range(n):
        require(not reset[i],'Reset frame cannot be a step successor')
        require(not dead,'Post-terminal/truncation successor invented or stitched')
        video.append(True);pre.append(i+1<boundary and bool(qualified[i]))
        dead=bool(terminated[i] or truncated[i])
    return {'valid_video_transition':video,'eligible_pre_score_E1':pre}

def window_index(real_steps,terminal_at=None):
    # A tape of L real transitions owns L+1 real observations, initial separate.
    end=real_steps if terminal_at is None else terminal_at
    require(0<=end<=real_steps,'Observed prefix bounds')
    return [{'start':s,'observations':list(range(s,s+21)),'actions':list(range(s,s+20)),'targets':list(range(s+5,s+21)),
        'source_window_multiplicity':1,'family_weight':'ASSIGNED_AFTER_FROZEN_FAMILY_JOIN','causal_5plus4_16':True} for s in range(max(0,end-19))]

def successor_contract(action_ids,observation_ids,*,terminated=False,truncated=False):
    require(len(action_ids)==len(observation_ids)<=32,'One actual successor per action; at most32')
    require(len(action_ids)==32 or bool(action_ids) and (terminated or truncated),'Uncensored31-target or padded suffix forbidden')
    require(list(action_ids)==list(observation_ids),'Post-step schema h-action matches h-successor, no one-step shift')
    return True

def window_effect_flags(root,parent,arm,start,population,cases,sensors):
    if population=='NATURAL':return {'accepted_pre_score_E1':False,'unconfounded_native64':False,'effect_labels_available':False}
    relevant=lambda r:r['root_id']==root and r['parent']==parent and arm in r['pair'].split('_vs_') and start+1<=r['h']<=start+16
    accepted=any(relevant(r) and r['joint_label']=='E1_PRE_SCORE' for r in cases)
    visible=any(relevant(r) and r['case_kind']=='E1_PRE_SCORE' and r['status']=='NATIVE_BALL_EFFECT_VISIBLE_64' for r in sensors)
    return {'accepted_pre_score_E1':accepted,'unconfounded_native64':visible,'effect_labels_available':True}

def authorize(allocation,resource,protocol_sha,code_sha):
    require(allocation.get('explicit_binary_choice')=='APPROVE_MAIN_ALLOCATION_AFTER_CLOSED_A','Separate exact post-A allocation choice')
    require(allocation.get('allocation_treatment')=='EXPLICIT_NARROW_AMENDMENT_OLD_MAIN20_TO_NEW_MAIN40_AFTER_A','Actual allocation/headcount amendment is explicit')
    require(resource.get('explicit_binary_choice')=='APPROVE_EXACT_MAIN_RESOURCES','Separate exact source/resource choice')
    require(allocation.get('question_id')!=resource.get('question_id'),'Two distinct owner fields')
    require(allocation.get('protocol_sha')==resource.get('protocol_sha')==protocol_sha,'Frozen protocol binding')
    require(resource.get('code_sha')==code_sha and resource.get('caps')==caps(),'Frozen executed code/transitive calls')
    require(resource.get('CPU_seconds')==sum(PHASE_SECONDS.values()) and resource.get('memory_bytes')==MEMORY and resource.get('disk_bytes')==DISK,'Exact resource grant')
    require(resource.get('roles')=={'TRAIN':NTRAIN,'DEV':NDEV,'FINAL_MATERIALIZED':0} and resource.get('retry_resume')==0,'Exact roles/no retry')
    require(not resource.get('old_budget_transferred') and resource.get('ROM_SHA_reads')==2,'No old leftover or implicit ROM permission')
    return True

def safe_stop(*,integrity,granted,distinct_by_role,remaining_by_role,minimum):
    if not granted:return 'BLOCKED_AUTHORIZATION'
    if not integrity:return 'ABORT_INTEGRITY_OR_CAP'
    if any(distinct_by_role.get(role,0)+remaining_by_role.get(role,0)<value for role,value in minimum.items()):return 'UNDERCOVERED_PROVEN_IMPOSSIBLE'
    return 'UNDERPOWERED_CONTINUE_WITHIN_EXACT_MAIN_GRANT'

def final_gate(axes,*,real,cold,granted,resource_ok):
    if not granted:return 'R1_SOURCE_BLOCKED_AUTHORIZATION'
    if not resource_ok:return 'R1_SOURCE_ABORT_INTEGRITY_OR_CAP'
    require(real and cold,'Source GO cannot be inferred from fixtures or manifest')
    requirements={'TRAIN':{'evaluable_families':8,'positive_families':4,'negative_families':4,'visible64_within16_families':4,'unique_natural_transitions':4096},
        'DEV':{'evaluable_families':8,'positive_families':2,'negative_families':2,'visible64_within16_families':2,'unique_natural_transitions':2048}}
    if axes.get('cross_role_collision') or axes.get('missing_provenance'):return 'R1_SOURCE_NO_GO'
    if not axes.get('policy_overlap_ok',False) or not axes.get('natural_diversity_ok',False):return 'R1_SOURCE_UNDERCOVERED'
    if any(axes.get(role,{}).get(k,0)<v for role,req in requirements.items() for k,v in req.items()):return 'R1_SOURCE_UNDERCOVERED'
    return 'R1_SOURCE_GO'

def policy_role_overlap(rows,*,ood_declared=False):
    byrole={role:Counter(r['policy'] for r in rows if r['role']==role) for role in ('TRAIN','DEV')}
    if not ood_declared:require(set(byrole['TRAIN'])==set(byrole['DEV']),'Policy/role shortcut must not be called ordinary independent validation')
    return byrole

def volume(role,roots,length=L,parents=P):
    return {'role':role,'roots':roots,'ordinary_natural_transitions_upper':roots*length,
        'unique_branch_transition_occurrences_upper':roots*parents*3*32,'proof_repeat_occurrences_upper':roots*parents*3*32,
        'natural_plus_nonrepeat_occurrences_upper':roots*(length+parents*3*32),
        'real_causal_20_transition_window_occurrences_upper':roots*((length-19)+parents*3*17),
        'independent_family_upper':roots,'effective_nonduplicate_windows':'NOT_MEASURED_BEFORE_SOURCE',
        'D1_preservation':'NOT_MEASURED','native_positive_yield':'NOT_MEASURED_FOR_NEW_POLICY'}

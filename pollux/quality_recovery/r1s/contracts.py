"""Pure R1-S proposal and temporal accounting; no arrays, simulator or model."""
from collections import Counter
from hashlib import sha256
import json

POLICIES = ('INTERCEPT_MIX', 'INDEPENDENT_BLOCKS')
NATURAL_LIMIT, PARENTS, HORIZON = 1024, 5, 32
STRATA = (('REACHABLE',64,223,2,6), ('REACHABLE',224,383,7,16),
          ('BALL_NEGATIVE_OPPORTUNITY',384,575,0,0), ('REACHABLE',576,799,2,6),
          ('REACHABLE',800,1007,7,16))
OFFSETS = (-28,-20,-12,-4,4,12,20,28)
L, P, H = NATURAL_LIMIT, PARENTS, HORIZON
DISK, MEMORY = 12*1024**3, 2*1024**3
MEANINGS = ('NOOP','FIRE','RIGHT','LEFT','RIGHTFIRE','LEFTFIRE')
SOURCE_OUTCOME = 'SAVED_REVIEW_UNDERCOVERED'
PREDICATE_SHA = 'fc7a5cc32c31205854a6d942bb203b800f31465eb1d58ab4cc05d0558e41a10d'
GATE_SHA = 'c42549270e7d42494e156925d242dd170b0686441d800df449033d82f6f61a8f'


def require(ok, message):
    if not ok:
        raise ValueError('R1-S: '+message)


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def schedule(train=4, dev=12):
    require(train in (2,4) and dev == 12, 'Only costed14/16-root planning alternatives')
    rows=[]
    for slot in range(train+dev):
        role='TRAIN' if slot<train else 'DEV'
        j=slot if role=='TRAIN' else slot-train
        rows.append({'slot':slot,'role':role,'role_ordinal':j,'policy':POLICIES[j%2],
            'seed':2026112480+slot,'policy_namespace':[20261124,101,1 if role=='TRAIN' else 2,j],
            'ancestry':f'R1S_NEW_RESET_{slot:02d}','prior_exposure':'NOT_MEASURED','actual_family':'NOT_MEASURED',
            'policy_revision':'R1S_OFFSET8_PAST_ONLY_V1','offset_support':list(OFFSETS),
            'role_locked_before_source':True})
    return rows


def native_caps(n=16):
    require(n in (14,16), 'Frozen campaign alternatives only')
    q=n*PARENTS
    steps=n*(NATURAL_LIMIT+PARENTS*6*HORIZON)
    returned=n+steps
    return {'environment_creations':1,'environment_resets':n,'environment_steps':steps,'environment_closes':1,
        'ALEInterface_creations':1,'ALE.setLoggerMode':1,'ALE.setFloat':1,'ALE.setBool':1,'ALE.setInt':2+n,
        'ALE.loadROM':1+n,'ROM_path_resolution':1+n,'ROM_registry_json_reads':1,'ROM_md5_byte_reads':1+n,'ROM_sha256_byte_reads':2,
        'ALE.getMinimalActionSet':1,'ALE.getScreenDims':1,'ALE.getInt':1,'ALE.getFloat':1,'ALE.getBool':1,'action_meanings':1,
        'ALE.reset_game':n,'ALE.getScreenRGB':returned,'ALE.lives':returned,'ALE.getEpisodeFrameNumber':returned,
        'ALE.getFrameNumber':returned,'ALE.act':4*steps,'ALE.game_over':steps,'ALE.game_truncated':steps,
        'ALE.getRAM':steps,'preprocessing_calls':returned,'ALE.cloneSystemState':13*q+n,
        'ALE.restoreSystemState':6*q,'ALEState.serialize':13*q+n,'ALEState.mode':q+n,'ALEState.difficulty':q+n}


def pair_inventory(n):
    require(n in (14,16), 'Only committed alternatives')
    return {'old_old_reused':780,'new_old':40*n,'new_new':n*(n-1)//2,
        'new_comparisons':40*n+n*(n-1)//2,'whole_graph_pairs':(40+n)*(39+n)//2}


def sentinel_gate(roots):
    """TRAIN-only safety/futility; no E1 outcome or DEV recipe adaptation."""
    require(all(r['role']=='TRAIN' for r in roots), 'Sentinel cannot inspect DEV')
    classes=Counter(r['policy'] for r in roots if r.get('selected_parents',0)>=2)
    diversity=all(len(set(r.get('natural_action_ids',[])))>=2 for r in roots)
    return {'proceed':bool(roots) and diversity and all(classes[p]>=1 for p in POLICIES),
        'criterion':'Each sentinel has>=2actual natural actions; both policy classes have>=1sentinel with>=2past-only parents',
        'effect_positivity_used':False,'DEV_recipe_mutation_permitted':False}


def token_positions(observation_index, token=0):
    require(0<=observation_index<=20 and 0<=token<16, '21observations/16codes/356positions')
    return 17*observation_index+token


def action_position(action_index):
    require(0<=action_index<20, '20actions only')
    return 17*action_index+16


def reachability(*, context_start=-4, effect_h=None, visible_h=None, pulse=4,
                 history_equal=True, prior_actions_equal=True,parent_history_equal=True,
                 tail_equal=True, boundary=33, valid_until=32):
    """Metadata schema for later TRAIN audit. All times relative to parent o0.

    Context is o[c:c+5], prior actions a[c:c+4]; future targets o[c+5:c+21].
    Branch action a0 gives o1. Returned axes intentionally are NOT synonyms.
    """
    require(pulse in (1,2,4,8), 'Inherited finite pulses')
    future=list(range(context_start+5,context_start+21))
    discriminating=[t for t in range(pulse) if context_start<=t<context_start+20]
    labels=[]
    if not tail_equal:labels.append('WHOLE_POLICY_CONTRAST')
    if not history_equal or not prior_actions_equal:labels.append('CONTEXT_SHIFTED_AFTER_DIVERGENCE')
    if not discriminating:labels.append('ACTION_EXPIRED')
    if effect_h is None or visible_h is None:labels.append('UNKNOWN')
    else:
        if effect_h>=boundary or effect_h>valid_until:labels.append('CENSORED')
        if effect_h>16:labels.append('EFFECT_AFTER_H16')
    direct=(history_equal and prior_actions_equal and effect_h is not None and visible_h is not None and
        effect_h in future and visible_h in future and effect_h<boundary and visible_h<boundary and
        effect_h<=valid_until and visible_h<=valid_until and any(t<effect_h for t in discriminating))
    if direct:labels.append('DIRECT_ACTION_WITHIN_TARGET')
    return {'labels':labels,'source_E1_implied':False,'isolated_pulse_supported':bool(tail_equal and parent_history_equal),
        'source_parent_history_equal':bool(parent_history_equal),'window_images_equal':bool(history_equal),
        'window_prior4_actions_equal':bool(prior_actions_equal),
        'direct_action_target_supported':direct,'future_relative_observations':future,
        'target_positions':[[token_positions(h-context_start,k) for k in range(16)] for h in future],
        'retained_discriminating_action_positions':{str(t):action_position(t-context_start) for t in discriminating},
        'first_physical_effect_h':effect_h,'first_visible64_h':visible_h,
        'not_a_model_learning_measurement':True}


def validate_inheritance(*, old_result, predicate_sha, gate_sha, new_roles_precommitted=True):
    require(old_result==SOURCE_OUTCOME, 'Never relabel the closed MAIN40 result')
    require(predicate_sha==PREDICATE_SHA and gate_sha==GATE_SHA, 'No retrospective predicate/gate drift')
    require(new_roles_precommitted is True, 'No outcome-selected roles')
    return True


def validate_source_schedule(sources,specs):
    require(len(sources)==len(specs),'Exactly the frozen completed schedule; no replacement or extra root')
    for source,spec in zip(sources,specs):
        require(all(source.get(k)==spec.get(k) for k in ('slot','role','seed','policy','ancestry','policy_namespace')),
                'Source roles/policy/lineage cannot depend on observed outcomes')
    return True


def validate_graph_inventory(root_ids,certificates,old_certificates):
    from itertools import combinations
    expected={tuple(sorted(p)) for p in combinations(root_ids,2)}
    got=[tuple(r['root_pair']) for r in certificates]
    require(len(got)==len(set(got)) and set(got)==expected,'No independent-family counts from an incomplete graph')
    by_pair=dict(zip(got,certificates))
    for row in certificates:
        require(row['family_edge_boolean_complete'] is True and row['all_original_match_outputs_complete'] is True,
                'Full first-witness and negative cover required')
    for old in old_certificates:
        require(by_pair[tuple(old['root_pair'])]==old,'Old-old certified output drift without changed inputs/predicate')
    return True


def actor(past,kind,draw,block_action,offset):
    from ..r1_main_after_a_contract import actor as original
    require(offset in OFFSETS, 'Explicit prospective offset8 policy support')
    return original(past,kind,draw,block_action,offset)


def select_parent(past,stratum):
    from ..r1_main_after_a_contract import select_parent as original
    return original(past,stratum)


def branch_actions(pulse,seed,parent_slot):
    from ..r1_main_after_a_contract import branch_actions as original
    value=original(pulse,seed,parent_slot)
    tails=[arm['actions'][pulse:] for arm in value['arms']]
    require(all(tail==tails[0] for tail in tails), 'Identical absolute-time post-pulse controls')
    return value


def successor_contract(action_ids,observation_ids,**kwargs):
    from ..r1_main_after_a_contract import successor_contract as original
    return original(action_ids,observation_ids,**kwargs)

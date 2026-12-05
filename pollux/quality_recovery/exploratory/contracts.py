"""Pure scope, family, ownership and temporal contracts; no neural execution."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json

from . import STUDY_ID, OLD_RESULTS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def component_partition(families, chosen='B'):
    require(chosen in ('A', 'B', 'C'), 'Exactly one named prospective partition')
    extra = {'PROSPECTIVE_FINITE_ddfb79facfa4884a0bf0',
             'PROSPECTIVE_FINITE_fccb8ff2d78290f26b47'}
    groups = defaultdict(list)
    for row in families:
        groups[row['family_id']].append(row)
    roles = {}
    for key, rows in groups.items():
        eligible = all(r['novel_independent_unit_eligible'] for r in rows)
        old_roles = {r['role'] for r in rows}
        if eligible and old_roles == {'DEV'}:
            new_role = 'DEV_DEVELOPMENT_ONLY'
        elif (eligible and old_roles == {'TRAIN'}) or (chosen in ('B', 'C') and key in extra) or chosen == 'C':
            new_role = 'TRAIN_EXPLORATORY'
        else:
            new_role = 'NOT_USED'
        for row in rows:
            roles[row['root_id']] = new_role
    return roles


def check_partition(families, roles, certificates):
    roots = {r['root_id'] for r in families}
    require(set(roles) == roots, 'Keep every archived root as a graph witness')
    require(len(roots) == len(families), 'Unique root identities')
    groups = defaultdict(set)
    for row in families:
        require(roles[row['root_id']] in ('TRAIN_EXPLORATORY', 'DEV_DEVELOPMENT_ONLY', 'NOT_USED'), 'New role namespace')
        groups[row['family_id']].add(roles[row['root_id']])
    require(all(len(v) == 1 for v in groups.values()), 'Whole component must have one prospective role')
    pairs = {}
    for cert in certificates:
        key = tuple(sorted(cert['root_pair']))
        require(key not in pairs, 'Duplicate pair certificate')
        pairs[key] = cert
    require(len(pairs) == len(roots) * (len(roots) - 1) // 2, 'Complete sealed pair inventory')
    cross = []
    for key, cert in pairs.items():
        if {roles[r] for r in key} != {'TRAIN_EXPLORATORY', 'DEV_DEVELOPMENT_ONLY'}:
            continue
        require(cert['status'] == 'CERTIFIED_NO_MATCH', 'An inadmissible pair is not a negative cross-split proof')
        require(cert['family_edge_boolean_complete'] and cert['all_original_match_outputs_complete'], 'Complete cross-split proof')
        cross.append(key)
    return {'roots': len(roots), 'components': len(groups), 'cross_split_negative_pairs': len(cross),
            'finite_graph_disjoint': True, 'global_historical_independence': 'NOT_ESTABLISHED'}


def sampler_contract(families, roles):
    components = sorted({r['family_id'] for r in families if roles[r['root_id']] == 'TRAIN_EXPLORATORY'})
    require(components, 'Nonempty TRAIN pool')
    return {'family_mass': {k: str(Fraction(1, len(components))) for k in components},
            'natural_mass_within_family': '3/4', 'branch_mass_within_family': '1/4',
            'within_natural': 'uniform unique source-owned 21-image/20-action windows',
            'within_branch': 'uniform source-owned parent then unique valid window/arm; duplicate ownership shared',
            'repeat1_weight': 0, 'empty_required_stratum': 'STOP_NO_SILENT_REDISTRIBUTION',
            'normalization': 'per-example valid token mean then family/stratum probability',
            'realized_draw_and_valid_token_gradient_mass': 'NOT_MEASURED_BEFORE_TRAINING',
            'policy_support': 'INTERCEPT_MIX_ONLY' if len(components) <= 10 else 'DISCLOSE_ACTUAL_STRATA'}


def temporal_mask(valid_until, score_boundary, horizon, *, estimand):
    require(horizon in (8, 16, 32), 'Registered horizon')
    require(estimand in ('PRE_SCORE_E1', 'ORDINARY_VIDEO', 'WHOLE_SEQUENCE_PULSE'), 'Separate estimand')
    return [h <= valid_until and (estimand != 'PRE_SCORE_E1' or score_boundary is None or h < score_boundary)
            for h in range(1, horizon + 1)]


def generated_context(history_origins, future_origins, horizon):
    require(horizon in (8, 16, 32), 'Registered generated-only horizon')
    require(history_origins == ['OBSERVED_PAST'] * 5, 'Exactly five observed past images')
    require(future_origins == ['GENERATED'] * horizon, 'No true future cache re-prime')
    return {'positions': 356, 'observed_actions': 4, 'reprime_count': max(0, horizon - 16)}


def compare_token_space(candidate_codec, baseline_codec, metric):
    require(candidate_codec == baseline_codec or metric not in ('NLL', 'TOKEN_ACCURACY'),
            'Cross-codec categorical metrics are incompatible')


def validate_owner_scopes(a, b, binding):
    for obj, scope in ((a, 'EX-A'), (b, 'EX-B')):
        require(obj.get('study_id') == STUDY_ID and obj.get('scope') == scope, 'Fresh named study/scope')
        require(obj.get('raw_reply') and obj.get('explicit_scope_accepted') is True, 'Real owner reply required')
        require(obj.get('binding_sha') == binding, 'Exact current frozen packet')
    require(a.get('partition') == 'B' and a.get('former_DEV_reuse') is True, 'Explicit scientific role reuse')
    require(tuple(a.get('old_results_preserved', ())) == OLD_RESULTS, 'Historical source refusals stay closed')
    require(b.get('device') == 'cpu' and b.get('threads') == 1, 'CPU-only dataset/codec scope')
    for key in ('optimizer_updates', 'GPU_jobs', 'ALE_calls', 'ROM_reads', 'DEV_neural_forwards', 'FINAL_reads', 'retries'):
        require(b.get(key) == 0, 'Forbidden capability: ' + key)
    return True


def preregistered_c1(initial_c0, initial_c1, factor_frozen_before_dev):
    require(initial_c0 == initial_c1, 'C1 starts from the same initial weights as C0')
    require(factor_frozen_before_dev, 'C1 factor/lambda must precede C0 DEV')


def validate_claims(r):
    """Reject unsupported publication/index claims; absence is not evidence."""
    require(tuple(r['old_results']) == OLD_RESULTS, 'Do not relabel historical source outcomes')
    require(r['manifest_frozen_before_model_DEV'], 'Prospective split precedes model DEV')
    require(not r['DEV_is_blind_FINAL'], 'Exposed development data are not blind FINAL')
    require(r['DEV_families'] == 7 and r['DEV_policy_classes'] == ['INTERCEPT_MIX'], 'Actual DEV support')
    require(r['independence'] != 'GLOBAL_VERIFIED', 'Finite graph is not global historical independence')
    require(r['repeat1_training_mass'] == 0 and r['component_mass_not_root_mass'], 'Dependent samples share mass')
    require(not r['UNKNOWN_is_negative'], 'Unknown cannot become a negative control')
    require(r['action_target_positions'] == [84, 101, 118, 135], 'First four actions in actual 356-position block')
    require(not r['isolated_pulse_claim'] or r['post_pulse_tails_equal'], 'Common-tail pulse identifiability')
    require(not r['C0_entry'] or r['D1_paired_TRAIN_gate'] == 'PASS', 'Measured paired D1 gate before C0')
    require(not r['physical_success'] or r['ball_metric_and_negative_controls'], 'Background is not ball physics')
    require(not r['empty_stratum_redistributed'], 'No silent zero-stratum renormalization')
    require(not r['DEV_tuned_candidate'], 'TRAIN-only selection and preregistration')
    require(not r['TF4000_comparable'] or r['TF4000_exposure'] == 'CLEARED_FOR_THIS_DEVELOPMENT_COMPARISON', 'Baseline exposure must be resolved')
    require(not r['C0_complete'] or (r['actual_optimizer_updates'] == r['registered_target_updates'] and r['full_training_receipt']), 'A forward/pilot is not completed C0')
    require(r['ROM_reads'] == r['FINAL_reads'] == 0, 'Exploration grants no ROM/FINAL access')
    require(not r['post_seal_science_mutation'], 'Terminal science payload is immutable')
    require(r['R1S_historical_passes'] == 18 and r['R1S_future_blocked'] == 6, 'Preserve old S ledger')
    require(not r['terminal_claim'] or r['all_registered_family_results_and_limits'], 'Complete positive and negative closure')



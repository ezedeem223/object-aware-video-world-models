"""Exact low-dimensional primary index; original first-witness semantics retained."""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import hashlib
import numpy as np
from .r1_main40_saved_exact_recovery_common import require, sha

NATURAL_KEY = 'ACTION_AGNOSTIC_NATURAL_GEOMETRY64'
PROJECTIONS = {21: ((0,0),(0,1),(10,0),(10,1),(20,0),(20,5)),
               64: ((0,0),(0,1),(31,0),(31,1),(63,0),(63,5))}


def prepare(row):
    c = np.asarray(row['coordinates'])
    require(c.shape in ((21,12),(64,12)) and c.dtype.kind in 'iu', 'Original source integer coordinate schema')
    require(c.size and int(c.min()) >= -999 and int(c.max()) <= 210, 'Source-proven coordinate bounds; reject NaN/overflow inputs')
    require(np.all((c == -999) | (c >= 0)), 'Literal -999 sentinel, never wildcard')
    n = len(c)
    require(isinstance(row['actions_sha'], str) and (row['actions_sha'] == NATURAL_KEY) == (n == 64), 'Separate21/64 action-key domains')
    balls = [tuple(map(int, x[:4])) for x in c if min(x[:4]) >= 0]
    eligible = len(balls) >= (48 if n == 64 else 8) and len(set(balls)) >= (8 if n == 64 else 2)
    out = dict(row)
    out['coordinates'] = c.astype(np.int16, copy=False)
    out['kind'] = 'natural64' if n == 64 else 'near21'
    out['eligible'] = eligible
    out['projection'] = np.asarray([int(c[t,k]) for t,k in PROJECTIONS[n]], np.float64)
    out['window_id'] = row.get('window_id') or sha([row['root'], row['source'], row['t'], n, row['actions_sha'], row['ordinal']])
    return out


def exact(a, b):
    # Source-proven -999..210 range: original int16 subtraction cannot overflow.
    return bool(np.max(np.abs(a['coordinates'] - b['coordinates'])) <= 1)


def witness(current, previous):
    distance = int(np.max(np.abs(current['coordinates'] - previous['coordinates'])))
    return {'root': current['root'], 'other': previous['root'],
            'kind': 'NEAR_NATURAL_OBJECT64_1PX_ACTION_AGNOSTIC' if current['kind']=='natural64' else 'NEAR_OBJECT21_ACTION20_1PX',
            'source': current['source'], 't': current['t'], 'other_source': previous['source'], 'other_t': previous['t'],
            'actions_sha': current['actions_sha'], 'window_id': current['window_id'], 'other_window_id': previous['window_id'],
            'current_ordinal': current['ordinal'], 'previous_ordinal': previous['ordinal'], 'max_coordinate_distance': distance,
            'original_first_witness_rank': [current['ordinal'], int(previous['coordinates'][0,0]), previous['ordinal']]}


def group_scope(rows):
    return sha([[r['window_id'], r['ordinal'], hashlib.sha256(r['coordinates'].tobytes()).hexdigest()] for r in rows])


def coverage_sha(result):
    return sha([result['root_pair'],result['status'],[(p['kind'],p.get('action_sha'),p['status'],p.get('left_scope'),p.get('right_scope'),
               p.get('left_inventory'),p.get('right_inventory'),p.get('witness')) for p in result['subpartitions']]])


def match(windows, root_ids, budget, *, progress=lambda value: None,retain_certificates=True):
    """Certify every action subpartition; true subpartitions use original EXISTS.

    No outcome-specific tuning. cKDTree is only a necessary-condition prefilter.
    Different root blocks must not interleave in the original window order.
    """
    from scipy.spatial import cKDTree
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    first, last = {}, {}
    for raw in windows:
        budget.check()
        r = prepare(raw)
        first[r['root']] = min(first.get(r['root'], r['ordinal']), r['ordinal'])
        last[r['root']] = max(last.get(r['root'], r['ordinal']), r['ordinal'])
        if r['eligible']:
            groups[r['root']][r['kind']][r['actions_sha']].append(r)
    roots = sorted(root_ids, key=lambda r: first.get(r, float('inf')))
    require(len(set(roots)) == len(root_ids), 'Unique finite root IDs')
    for a,b in zip([r for r in roots if r in first], [r for r in roots if r in first][1:]):
        require(last[a] < first[b], 'Original collector root blocks cannot interleave')
    trees, certificates, accepted = {}, [], []
    for earlier, later in combinations(roots,2):
        budget.reserve('root_pair_certificates')
        partitions, found = [], []
        for kind in ('near21','natural64'):
            left, right = groups[earlier][kind], groups[later][kind]
            keys = sorted(set(left) & set(right))
            if not keys:
                if 'subpartition_records' in budget.caps:budget.reserve('subpartition_records')
                partitions.append({'kind': kind, 'status': 'INADMISSIBLE_BY_FROZEN_RULE',
                                   'reason': 'NO_SHARED_ELIGIBLE_ACTION_SHAPE_STRATUM',
                                   'left_inventory': {k: group_scope(v) for k,v in sorted(left.items())},
                                   'right_inventory': {k: group_scope(v) for k,v in sorted(right.items())}})
            for action in keys:
                if 'subpartition_records' in budget.caps:budget.reserve('subpartition_records')
                l, r = sorted(left[action],key=lambda w:w['ordinal']), sorted(right[action],key=lambda w:w['ordinal'])
                cache = earlier,kind,action
                if cache not in trees:
                    trees[cache] = cKDTree(np.stack([w['projection'] for w in l]), compact_nodes=True, balanced_tree=True, copy_data=True)
                tree = trees[cache]
                certificate = {'kind':kind,'action_sha':action,'left_count':len(l),'right_count':len(r),
                               'left_scope':group_scope(l),'right_scope':group_scope(r),'queried_windows':0,
                               'projected_candidates':0,'full_predicate_calls':0,'status':'CERTIFIED_NO_MATCH'}
                dense_matrix = None
                for current in r:
                    budget.reserve('projection_queries')
                    certificate['queried_windows'] += 1
                    size = int(tree.query_ball_point(current['projection'],1,p=np.inf,eps=0,workers=1,return_length=True))
                    budget.reserve('postings_scanned',size)
                    certificate['projected_candidates'] += size
                    indices = tree.query_ball_point(current['projection'],1,p=np.inf,eps=0,workers=1)
                    require(len(indices)==size, 'Exact query length/list equivalence')
                    indices.sort(key=lambda i:(int(l[i]['coordinates'][0,0]),l[i]['ordinal']))
                    chosen = None
                    if len(indices) >= 64:
                        # A dense projection is not evidence of equivalence.
                        # Bound temporary allocation and evaluate every original
                        # coordinate in ordered blocks; never discard a dense bin.
                        if dense_matrix is None:
                            dense_matrix = np.stack([v['coordinates'] for v in l])
                        for start in range(0,len(indices),64):
                            block = indices[start:start+64]
                            budget.reserve('full_predicate_calls',len(block))
                            certificate['full_predicate_calls'] += len(block)
                            delta = np.abs(dense_matrix[block]-current['coordinates'])
                            hits = np.flatnonzero(delta.max(axis=(1,2))<=1)
                            if len(hits):
                                chosen = block[int(hits[0])]
                                break
                    else:
                        for i in indices:
                            budget.reserve('full_predicate_calls')
                            certificate['full_predicate_calls'] += 1
                            if exact(current,l[i]):
                                chosen = i
                                break
                    if chosen is not None:
                        certificate['status'] = 'MATCHED_WITH_FIRST_WITNESS'
                        certificate['witness'] = witness(current,l[chosen])
                        found.append(certificate['witness'])
                    if 'witness' in certificate:
                        break
                certificate['unqueried_after_first_witness'] = len(r)-certificate['queried_windows']
                certificate['all_original_match_outputs_complete'] = True
                certificate['shortcut_basis'] = 'Original one-first-witness per root-pair; no all-window match-count estimand'
                partitions.append(certificate)
        final = min(found,key=lambda w:w['original_first_witness_rank']) if found else None
        if final:
            accepted.append(final)
        result = {'root_pair': sorted([earlier,later]), 'status': 'MATCHED_WITH_WITNESS' if final else 'CERTIFIED_NO_MATCH' if any(p['status']!='INADMISSIBLE_BY_FROZEN_RULE' for p in partitions) else 'INADMISSIBLE_BY_FROZEN_RULE',
                  'subpartitions':partitions,'witness':final,'family_edge_boolean_complete':True,'all_original_match_outputs_complete':True,
                  'coverage_basis':'Every common eligible kind/action partition considered; exact range necessity; original existential first-witness ordering'}
        result['coverage_sha']=coverage_sha(result)
        progress(result)
        certificates.append(result if retain_certificates else {k:result[k] for k in ('root_pair','status','witness','family_edge_boolean_complete','all_original_match_outputs_complete','coverage_sha')})
    require(len(certificates)==len(roots)*(len(roots)-1)//2, 'Every finite root pair accounted')
    return {'edges':sorted(accepted,key=lambda w:w['original_first_witness_rank']), 'certificates':certificates,
            'resource_receipt':budget.receipt(),'algorithm':'SCIPY_EXACT_SIX_COORDINATE_PRIMARY_WITH_ORIGINAL_FIRST_WITNESS'}

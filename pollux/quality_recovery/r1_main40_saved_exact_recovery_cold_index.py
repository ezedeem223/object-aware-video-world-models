"""Independent exact range covering and brute-force oracle; no producer imports.

This checker uses sorted integer interval postings, not the producer KD tree,
and independently implements eligibility, arithmetic and earliest witness rules.
Shared IO/canonical serialization is disclosed; acceptance code is not shared.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import hashlib
import numpy as np
from .r1_main40_saved_exact_recovery_common import require, sha


def _row(raw):
    values = np.asarray(raw['coordinates'])
    require(values.ndim==2 and values.shape[1]==12 and values.shape[0] in (21,64), 'Cold coordinate shape')
    require(values.dtype.kind in ('i','u'), 'Cold source coordinates must be finite integers')
    require(int(values.min())>=-999 and int(values.max())<=210 and bool(np.all((values>=0)|(values==-999))), 'Cold source bounds/sentinel contract')
    length = values.shape[0]
    key = raw['actions_sha']
    require(isinstance(key,str) and (key=='ACTION_AGNOSTIC_NATURAL_GEOMETRY64')==(length==64), 'Cold independent action domains')
    observed = []
    for frame in values:
        box = tuple(int(frame[i]) for i in range(4))
        if all(v>=0 for v in box):
            observed.append(box)
    sufficient = len(observed)>=(48 if length==64 else 8) and len(set(observed))>=(8 if length==64 else 2)
    x = dict(raw)
    x['coordinates'] = values.astype(np.int16,copy=False)
    x['kind'] = 'near21' if length==21 else 'natural64'
    x['eligible'] = sufficient
    x['window_id'] = raw.get('window_id') or sha([raw['root'],raw['source'],raw['t'],length,key,raw['ordinal']])
    # Independent interval algorithm with eight temporal ball/paddle anchors.
    # Player X is constant in Pong and is not a useful density filter. Sharing
    # some mathematical coordinates with the primary is not shared acceptance.
    x['anchors'] = np.asarray([int(values[t,c]) for t,c in ((0,0),(0,1),(length//2,0),(length//2,1),
                                                               (length-1,0),(length-1,1),(0,5),(length-1,5))],np.int32)
    return x


def _full(left,right):
    # Separate implementation and wider arithmetic. Source bounds prove this
    # equals the old int16 maximum, including literal missing sentinels.
    difference = left['coordinates'].astype(np.int32)-right['coordinates'].astype(np.int32)
    return bool(np.all((difference>=-1)&(difference<=1)))


def _witness(new,old):
    return {'root':new['root'],'other':old['root'],
            'kind':'NEAR_OBJECT21_ACTION20_1PX' if len(new['coordinates'])==21 else 'NEAR_NATURAL_OBJECT64_1PX_ACTION_AGNOSTIC',
            'source':new['source'],'t':new['t'],'other_source':old['source'],'other_t':old['t'],
            'actions_sha':new['actions_sha'],'window_id':new['window_id'],'other_window_id':old['window_id'],
            'current_ordinal':new['ordinal'],'previous_ordinal':old['ordinal'],
            'max_coordinate_distance':int(np.abs(new['coordinates'].astype(np.int32)-old['coordinates'].astype(np.int32)).max()),
            'original_first_witness_rank':[new['ordinal'],int(old['coordinates'][0,0]),old['ordinal']]}


def _scope(group):
    h = [[r['window_id'],r['ordinal'],hashlib.sha256(r['coordinates'].tobytes()).hexdigest()] for r in group]
    return sha(h)


def _coverage_hash(result):
    value=[result['root_pair'],result['status'],[(p['kind'],p.get('action_sha'),p['status'],p.get('left_scope'),p.get('right_scope'),
           p.get('left_inventory'),p.get('right_inventory'),p.get('witness')) for p in result['subpartitions']]]
    return sha(value)


def verify(windows, root_ids, budget, *, claimed=None, progress=lambda value:None,retain_certificates=True,claimed_pair_provider=None):
    all_rows = [_row(r) for r in windows]
    positions = defaultdict(list)
    partition = defaultdict(list)
    for r in all_rows:
        positions[r['root']].append(r['ordinal'])
        if r['eligible']:
            partition[r['root'],r['kind'],r['actions_sha']].append(r)
    order = sorted(root_ids,key=lambda x:min(positions[x]) if positions[x] else float('inf'))
    require(len(set(order))==len(order), 'Cold unique roots')
    for a,b in zip([r for r in order if positions[r]],[r for r in order if positions[r]][1:]):
        require(max(positions[a])<min(positions[b]), 'Cold verifies noninterleaved old source blocks')
    keys = defaultdict(set)
    for root,kind,action in partition:
        keys[root,kind].add(action)
        partition[root,kind,action].sort(key=lambda x:x['ordinal'])
    cache,certificates,edges = {},[],[]
    for old_root,new_root in combinations(order,2):
        budget.reserve('root_pair_certificates')
        outcomes,winning = [],[]
        for kind in ('near21','natural64'):
            common = sorted(keys[old_root,kind]&keys[new_root,kind])
            if not common:
                if 'subpartition_records' in budget.caps:budget.reserve('subpartition_records')
                outcomes.append({'kind':kind,'status':'INADMISSIBLE_BY_FROZEN_RULE',
                                 'reason':'NO_SHARED_ELIGIBLE_ACTION_SHAPE_STRATUM',
                                 'left_inventory':{k:_scope(partition[old_root,kind,k]) for k in sorted(keys[old_root,kind])},
                                 'right_inventory':{k:_scope(partition[new_root,kind,k]) for k in sorted(keys[new_root,kind])}})
            for action in common:
                if 'subpartition_records' in budget.caps:budget.reserve('subpartition_records')
                l,r = partition[old_root,kind,action],partition[new_root,kind,action]
                ck = old_root,kind,action
                if ck not in cache:
                    anchor = np.stack([x['anchors'] for x in l])
                    permutations = [np.argsort(anchor[:,j],kind='stable') for j in range(anchor.shape[1])]
                    sorted_values = [anchor[p,j] for j,p in enumerate(permutations)]
                    cache[ck] = anchor,permutations,sorted_values
                anchor,permutations,sorted_values = cache[ck]
                out = {'kind':kind,'action_sha':action,'left_count':len(l),'right_count':len(r),
                       'left_scope':_scope(l),'right_scope':_scope(r),'queried_windows':0,
                       'scanned_interval_postings':0,'projected_candidates':0,'full_predicate_calls':0,'status':'CERTIFIED_NO_MATCH'}
                dense_values = None
                for current in r:
                    budget.reserve('projection_queries')
                    out['queried_windows']+=1
                    bounds = [(int(np.searchsorted(v,int(current['anchors'][j])-1,side='left')),
                               int(np.searchsorted(v,int(current['anchors'][j])+1,side='right'))) for j,v in enumerate(sorted_values)]
                    chosen = min(range(len(bounds)),key=lambda j:bounds[j][1]-bounds[j][0])
                    lo,hi = bounds[chosen]
                    budget.reserve('postings_scanned',hi-lo)
                    out['scanned_interval_postings']+=hi-lo
                    candidates = permutations[chosen][lo:hi]
                    if len(candidates):
                        delta = anchor[candidates]-current['anchors']
                        candidates = candidates[np.all((delta>=-1)&(delta<=1),axis=1)]
                    candidates = sorted(map(int,candidates),key=lambda j:(int(l[j]['coordinates'][0,0]),l[j]['ordinal']))
                    out['projected_candidates']+=len(candidates)
                    winner = None
                    if len(candidates)>=64:
                        if dense_values is None:
                            dense_values=np.asarray([row['coordinates'] for row in l],dtype=np.int32)
                        for offset in range(0,len(candidates),64):
                            subset=candidates[offset:offset+64]
                            budget.reserve('full_predicate_calls',len(subset))
                            out['full_predicate_calls']+=len(subset)
                            differences=dense_values[subset]-current['coordinates'].astype(np.int32)
                            decisions=np.all((differences>=-1)&(differences<=1),axis=(1,2))
                            locations=np.nonzero(decisions)[0]
                            if len(locations):
                                winner=subset[int(locations[0])]
                                break
                    else:
                        for j in candidates:
                            budget.reserve('full_predicate_calls')
                            out['full_predicate_calls']+=1
                            if _full(current,l[j]):
                                winner=j
                                break
                    if winner is not None:
                        out['status']='MATCHED_WITH_FIRST_WITNESS'
                        out['witness']=_witness(current,l[winner])
                        winning.append(out['witness'])
                    if 'witness' in out:
                        break
                out['unqueried_after_first_witness']=len(r)-out['queried_windows']
                out['all_original_match_outputs_complete']=True
                out['shortcut_basis']='Original one-first-witness per root-pair; no all-window match-count estimand'
                outcomes.append(out)
        selected = min(winning,key=lambda w:w['original_first_witness_rank']) if winning else None
        if selected:
            edges.append(selected)
        result={'root_pair':sorted([old_root,new_root]),'status':'MATCHED_WITH_WITNESS' if selected else 'CERTIFIED_NO_MATCH' if any(v['status']!='INADMISSIBLE_BY_FROZEN_RULE' for v in outcomes) else 'INADMISSIBLE_BY_FROZEN_RULE',
                'subpartitions':outcomes,'witness':selected,'family_edge_boolean_complete':True,'all_original_match_outputs_complete':True}
        result['coverage_sha']=_coverage_hash(result)
        if claimed_pair_provider is not None:
            old=claimed_pair_provider(len(certificates),result['root_pair'])
            require(_coverage_hash(old)==result['coverage_sha'],'Independent per-pair full partition cover differs')
        progress(result)
        certificates.append(result if retain_certificates else {k:result[k] for k in ('root_pair','status','witness','family_edge_boolean_complete','all_original_match_outputs_complete','coverage_sha')})
    require(len(certificates)==len(order)*(len(order)-1)//2, 'Cold every pair completeness')
    answer = {'edges':sorted(edges,key=lambda w:w['original_first_witness_rank']),'certificates':certificates,
              'resource_receipt':budget.receipt(),'algorithm':'INDEPENDENT_SORTED_EIGHT_INTEGER_INTERVAL_COVER'}
    if claimed is not None:
        require(answer['edges']==claimed['edges'], 'Independent missed/false/first-witness edges differ')
        # Compare semantic coverage, not performance counters or shared producer flags.
        def coverage(c):
            return [(v['root_pair'],v['status'],[(p['kind'],p.get('action_sha'),p['status'],p.get('left_scope'),p.get('right_scope'),
                                                p.get('left_inventory'),p.get('right_inventory'),p.get('witness')) for p in v['subpartitions']]) for v in c]
        if retain_certificates:
            require(coverage(answer['certificates'])==coverage(claimed['certificates']), 'Independent exhaustive subpartition coverage differs')
        else:
            require([(x['root_pair'],x['status'],x['coverage_sha']) for x in answer['certificates']]==[(x['root_pair'],x['status'],x['coverage_sha']) for x in claimed['certificates']], 'Independent streamed pair coverage summary differs')
    return answer


def brute_force(windows):
    """Independent small-fixture oracle emulating original x-bucket order."""
    rows = [_row(w) for w in windows]
    previous,matched,result = [],set(),[]
    for new in rows:
        if not new['eligible']:
            continue
        for x in (int(new['coordinates'][0,0])-1,int(new['coordinates'][0,0]),int(new['coordinates'][0,0])+1):
            for old in previous:
                if old['root']==new['root'] or old['kind']!=new['kind'] or old['actions_sha']!=new['actions_sha'] or int(old['coordinates'][0,0])!=x:
                    continue
                pair = tuple(sorted([old['root'],new['root']]))
                if pair not in matched and _full(old,new):
                    matched.add(pair)
                    result.append(_witness(new,old))
        previous.append(new)
    return result

"""Completeness checks around the unchanged independent cold primitives.

No primary producer imports, no new physical-event definition. These checks
reject missing/duplicate records and compare complete negative-interval sets;
the old checker separately validates raw pixels, actions, states and metrics.
"""
from collections import Counter,defaultdict
from .r1_main40_cold_v13_common import require,FIELDS
from .ps7_cold_primitives import raw_seq,raw_pair


def validation_caps(sources):
    parents=sum(len(s['parents']) for s in sources)
    index=sum(max(0,s['natural_steps']-19)+sum(max(0,t['steps']+4-19)
        for p in s['parents'] for t in p['tapes'] if t['repeat']==0) for s in sources)
    return {'v13:contract_roots':len(sources),'v13:pair_rows':parents*3*32,
        'v13:control_intervals':parents*3*60,'v13:index_rows':index}


def scheduled_sources(sources,schedule):
    specs={s['slot']:s for s in schedule}
    require(len(specs)==len(schedule)==len(sources),'Exact unique frozen source schedule')
    for source in sources:
        spec=specs[source['slot']]
        require(all(source[k]==spec[k] for k in ('slot','role','seed','policy','ancestry','policy_namespace')),
            'Source role/policy/ancestry vs actual pre-outcome frozen schedule')
    return specs


def negative_inventory(negative,actual,budget):
    expected={(kind,tuple(interval)) for kind,intervals in negative.items() for interval in intervals}
    recorded={(row['kind'],tuple(row['interval'])) for row in actual}
    budget.reserve('v13:control_intervals',len(expected)+len(actual))
    require(len(recorded)==len(actual) and recorded==expected,
        'Both soundness AND completeness of negative-control intervals')
    return len(expected)


def check(source,values,local,budget):
    budget.reserve('v13:contract_roots')
    rid,role=source['root_id'],source['role']
    require(local['role']==local['root']['role']==role and local['root']['root_id']==rid,'Exact local source identity')
    part=lambda prefix:{key:values[prefix+key] for key in FIELDS}
    natural=part('nat__');observed=raw_seq(natural)
    cases=defaultdict(list);controls=defaultdict(list);sensors=defaultdict(list);masks=defaultdict(list);indices=defaultdict(list)
    for row in local['pair_cases']:cases[row['parent'],row['pair']].append(row)
    for row in local['controls']:controls[row['parent'],row['pair']].append(row)
    for row in local['sensors']:sensors[row['parent'],row['pair']].append(row)
    for row in local['masks']:
        if row['stream']=='PAIRED_BRANCH_WINDOW':masks[row['parent'],row['pair']].append(row)
    for row in local['unweighted_index']:indices[row['stream']].append(row)
    budget.reserve('v13:index_rows',len(local['unweighted_index']))
    lengths={'natural':len(natural['actions'])};joint=Counter();groups=set();uncertain=0
    for parent in source['parents']:
        number,at=parent['number'],parent['elapsed']
        arms={a:part(f'p{number}__{a}__r0__') for a in ('UP','DOWN','NOOP')}
        obs={a:raw_seq(data) for a,data in arms.items()}
        for arm,data in arms.items():lengths[f'p{number}:{arm}']=len(data['actions'])+4
        for left,right in (('UP','DOWN'),('UP','NOOP'),('DOWN','NOOP')):
            key=number,left+'_vs_'+right;groups.add(key)
            labels,negative,bound=raw_pair(obs[left],obs[right],observed[at-5:at])
            budget.reserve('v13:pair_rows',len(labels))
            rows=cases[key]
            require(len(rows)==len(labels) and {r['h'] for r in rows}==set(range(1,len(labels)+1)),
                'Complete unique parent/pair/horizon rows, not merely existing records')
            by_h={r['h']:r for r in rows};sensor_expected=set()
            for h,label in enumerate(labels,1):
                row=by_h[h]
                if row['joint_label']=='UNKNOWN_A_B_DISAGREEMENT':
                    require(row['A_label']!=row['B_label'] and label in ('UNKNOWN',row['A_label'],row['B_label']),
                        'Conservative disagreement cannot invent a cold positive')
                    expected='UNKNOWN_A_B_DISAGREEMENT';uncertain+=1
                else:expected=label
                require(row['joint_label']==expected and row['first_boundary_either']==bound,
                    'Independent complete source label/boundary equality')
                require(row['root_id']==rid and row['role']==role and row['accepted_pre_score_E1']==(expected=='E1_PRE_SCORE'),
                    'Case identity and pre-score annotation')
                joint[expected]+=1
                if expected in ('E1_PRE_SCORE','NO_BALL_EFFECT'):sensor_expected.add(h)
            negative_inventory(negative,controls[key],budget)
            require(len(sensors[key])==len(sensor_expected) and {r['h'] for r in sensors[key]}==sensor_expected,
                'Complete native64 sensor population, no omitted positive/negative rows')
            require(len(masks[key])==17 and {r['start'] for r in masks[key]}==set(range(-4,13)),
                'Complete shifted-context ownership inventory')
    require(set(cases)==groups and set(controls)<=groups and set(sensors)<=groups and set(masks)==groups,
        'No fabricated parent/action groups')
    require(dict(joint)==local['root']['joint_classes'],'Counts independently reconstructed, not accepted by total alone')
    require(set(indices)=={stream for stream,n in lengths.items() if n>=20},'Exact source-owned indexed stream inventory')
    for stream,n in lengths.items():
        rows=indices.get(stream,[])
        require(len(rows)==max(0,n-19) and {r['start'] for r in rows}==set(range(max(0,n-19))),
            'Complete unique20-transition video window positions')
        require(all(r['root_id']==rid and r['role']==role and r['source_role']==role for r in rows),'Indexed source roles fixed')
    expected={(p['number'],a) for p in source['parents'] for a in ('UP','DOWN','NOOP')}
    events=local['root']['E2_descriptive_candidates']
    require(len(events)==len(expected) and {(e['parent'],e['arm']) for e in events}==expected,
        'Complete E2 descriptive arm inventory; strict collision truth not promoted')
    return {'status':'PASS_COMPLETE_ROW_INTERVAL_SENSOR_AND_WINDOW_INVENTORIES',
        'source_role_schedule':'BOUND_BEFORE_RAW_OPEN','joint_counts_reconstructed':dict(joint),
        'conservative_A_B_disagreements_retained_not_promoted':uncertain,
        'index_rows':len(local['unweighted_index']),'parent_pair_groups':len(groups),
        'E2_reported_candidates':'SOUNDNESS_CHECKED_BY_UNCHANGED_COLD_BASIS_NOT_INTERNAL_COLLISION_ORACLE'}

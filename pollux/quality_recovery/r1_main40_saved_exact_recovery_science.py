"""Frozen family/weight/source-gate semantics; no model work or implicit GO."""
from __future__ import annotations
from collections import Counter,defaultdict
from .r1_main40_saved_exact_recovery_common import require,sha
from . import r1_main_after_a_contract as C


def exact_exposure(locals_, old):
    """Reconstruct original first-seen state/signature joins without raw old data."""
    seen,states,edges = {},{},[]
    for local in locals_:
        rid = local['root']['root_id']
        # Preserve all original local old-exposure diagnostics and disclosures.
        edges.extend(local['old_edges'])
        for row in local['states']:
            key = row['sha256']
            if key in states and states[key] != rid:
                edges.append({'root':rid,'other':states[key],'kind':row['kind'],'sha256':key})
            states.setdefault(key,rid)
        for row in local['signatures']:
            key = row['kind'],row['sha256'],row['aligned20_actions_sha256']
            if key in seen and seen[key]['root_id'] != rid:
                edges.append({'root':rid,'other':seen[key]['root_id'],'kind':row['kind'],'sha256':key[1],
                              'actions_sha':key[2],'new_witness':row,'earlier':seen[key]})
            seen.setdefault(key,row)
    return edges


def family_rows(roots,edges):
    """Same whole-component union, old exposure and cross-role quarantine."""
    parent={r['root_id']:r['root_id'] for r in roots};byroot={r['root_id']:r for r in roots}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    for edge in edges:
        if edge.get('other'):
            a,b=find(edge['root']),find(edge['other'])
            parent[max(a,b)]=min(a,b)
    groups=defaultdict(list)
    for rid in parent:groups[find(rid)].append(rid)
    answer=[]
    for members in groups.values():
        cross=len({byroot[x]['role'] for x in members})>1
        exposed=any(e.get('old') and e['root'] in members for e in edges)
        for rid in members:
            answer.append({'root_id':rid,'family_id':'PROSPECTIVE_FINITE_'+sha(sorted(members))[:20],
                           'members':sorted(members),'role':byroot[rid]['role'],'known_old_exposed':exposed,
                           'cross_role_quarantine':cross,'novel_independent_unit_eligible':not cross and not exposed,
                           'family_weight':1/len(members),'global_historic_holdout_independence':'NOT_VERIFIED'})
    return answer


def axes(locals_,families):
    byroot={f['root_id']:f for f in families}
    require(len(byroot)==len(locals_), 'No empty-default scientific axes')
    result={'cross_role_collision':False,'missing_provenance':False}
    policies={};diversity={}
    for role in ('TRAIN','DEV'):
        fm={};natural=set();classes=set();direction=set();speed=set();paddle=set();scores=0
        for local in locals_:
            r=local['root'];f=byroot[r['root_id']]
            if r['role']!=role or not f['novel_independent_unit_eligible']:continue
            row=fm.setdefault(f['family_id'],{'evaluable':False,'positive':False,'negative':False,'visible64':False})
            qualified={(x['parent'],x['pair']) for x in local['pair_cases'] if x['joint_label']=='E1_PRE_SCORE'}
            qualified|={(x['parent'],x['pair']) for x in local['controls'] if x['kind']=='PADDLE_ONLY_BALL_NEGATIVE'}
            evaluable=r['H32_evaluable_parent_count']>0 and len(qualified)>=4 and len({p for p,a in qualified})>=2
            row['evaluable']|=evaluable;row['positive']|=r['positive_parent_pairs']>0
            row['negative']|=r['paddle_negative_windows']>0;row['visible64']|=r['visible64_within16']
            natural.update(r['natural_transition_keyset'])
            if evaluable:classes.add(r['policy'])
            cov=r['natural_motion_coverage']
            direction.update(k for k,v in cov['directions'].items() if v)
            speed.update(k for k,v in cov['logical_max_coordinate_speed_bins'].items() if v)
            paddle.update(k for k,v in cov['player_vertical_bands'].items() if v)
            scores+=cov['reward_events']
        result[role]={'evaluable_families':sum(v['evaluable'] for v in fm.values()),
                      'positive_families':sum(v['evaluable'] and v['positive'] for v in fm.values()),
                      'negative_families':sum(v['evaluable'] and v['negative'] for v in fm.values()),
                      'visible64_within16_families':sum(v['evaluable'] and v['visible64'] for v in fm.values()),
                      'unique_natural_transitions':len(natural)}
        policies[role]=sorted(classes)
        diversity[role]={'directions':sorted(direction),'speed_bins':sorted(speed),'paddle_bands':sorted(paddle),
                         'score_reward_events':scores,'minimum_met':{'LEFT','RIGHT'}<=direction and len(speed)>=2 and len(paddle)>=3 and scores>0}
    result.update(actual_evaluable_policy_classes=policies,policy_overlap_ok=all(set(v)==set(C.POLICIES) for v in policies.values()),
                  natural_diversity=diversity,natural_diversity_ok=all(v['minimum_met'] for v in diversity.values()))
    return result


def weighted_index(locals_,families,*,raw_cold_pass,source_gate_pass):
    require(raw_cold_pass is True and source_gate_pass is True, 'No weighted TRAIN index before verified source qualification')
    byroot={r['root_id']:r for r in families};policy={x['root']['root_id']:x['root']['policy'] for x in locals_}
    multiplicity=Counter();populations=defaultdict(set);family_classes=defaultdict(set)
    for local in locals_:
        f=byroot[local['root']['root_id']];rid=f['root_id'];p=policy[rid]
        if f['novel_independent_unit_eligible']:family_classes[f['role'],p].add(f['family_id'])
        for row in local['unweighted_index']:
            k=f['family_id'],p,row['population'],row['source_window_key']
            multiplicity[k]+=1;populations[f['family_id'],p,row['population']].add(row['source_window_key'])
    for local in locals_:
        for raw in local['unweighted_index']:
            row=dict(raw);f=byroot[row['root_id']];fid=f['family_id'];p=policy[row['root_id']];pop=row['population']
            count=multiplicity[fid,p,pop,row['source_window_key']]
            row.update(family_id=fid,family_weight=f['family_weight'],source_window_multiplicity=count,
                       policy_class_weight=.5,family_class_unit_weight=1/max(1,len(family_classes[row['role'],p])),
                       effective_within_family_window_weight=(.75 if pop=='NATURAL' else .25)/(len(populations[fid,p,pop])*count),
                       training_allowed=row['role']=='TRAIN' and f['novel_independent_unit_eligible'],
                       new_independent_evidence_eligible=f['novel_independent_unit_eligible'])
            if pop=='BRANCH':
                label,arm=row['stream'].split(':')
                row.update(C.window_effect_flags(row['root_id'],int(label[1:]),arm,row['start'],'BRANCH',local['pair_cases'],local['sensors']))
            row['effect_annotation_status']='PAIRED_SOURCE_LABELS' if row['effect_labels_available'] else 'NOT_ANNOTATED_UNPAIRED_VIDEO_NOT_A_PHYSICAL_NEGATIVE'
            row['effective_C0_sampling_mass']=.5*row['family_class_unit_weight']*row['effective_within_family_window_weight'] if row['training_allowed'] else 0
            yield row


def source_result(locals_,families,*,cold_pass,synthetic=False):
    require(cold_pass is True, 'No gate evaluation without independent complete raw verification')
    actual=axes(locals_,families)
    if synthetic:
        return {'status':'SYNTHETIC_SOFTWARE_ONLY_NOT_SAVED_REVIEW','axes':actual,'master_recognition':False,'R2_D1_C0_C1_FINAL':'NOT_RUN'}
    old_gate=C.final_gate(actual,real=True,cold=True,granted=True,resource_ok=True)
    status={'R1_SOURCE_GO':'SAVED_REVIEW_QUALIFIED_RECOMMEND_R1_SOURCE_GO',
            'R1_SOURCE_UNDERCOVERED':'SAVED_REVIEW_UNDERCOVERED','R1_SOURCE_NO_GO':'SAVED_REVIEW_SCIENTIFIC_NO_GO'}[old_gate]
    return {'status':status,'axes':actual,'original_unchanged':'R1_SOURCE_ABORT_INTEGRITY_OR_CAP',
            'master_disposition':'R1_SOURCE_NO_GO_STOP_UNTIL_SEPARATE_OWNER_RECOGNITION',
            'master_recognition':False,'R2_D1_C0_C1_FINAL':'NOT_RUN','new_model_improvement':'NOT_MEASURED'}

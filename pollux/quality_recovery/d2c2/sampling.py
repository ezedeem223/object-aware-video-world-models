"""Fixed90/5/5 metadata schedule, lawful matched pairs, no model selection."""
from collections import Counter,defaultdict
import random
from . import runtime as c
from ..exploratory.c0_contracts import ExactSampler


def balanced_pairs(units,count):
    tree=defaultdict(lambda:defaultdict(list))
    for u in units:tree[u['case']['family_id']][(u['case']['root_id'],u['case']['parent'])].append(u)
    families=sorted(tree);fc=Counter();pc=Counter();result=[]
    for i in range(count):
        family=families[i%len(families)];parents=sorted(tree[family]);parent=parents[fc[family]%len(parents)];fc[family]+=1
        contrasts=sorted(tree[family][parent],key=lambda u:u['case']['pair']);unit=contrasts[pc[family,parent]%len(contrasts)];pc[family,parent]+=1
        result.append(unit)
    return result


def freeze(data,rows,units,out):
    rng=random.Random(20261128);base=ExactSampler(rows,20261128).draw(29492)
    pos=balanced_pairs([u for u in units if u['kind']=='positive'],819)
    null=balanced_pairs([u for u in units if u['kind']=='null'],819)
    batches=[dict(rows=base[i:i+4],component=['base']*4) for i in range(0,len(base),4)]
    batches += [dict(rows=a['rows']+b['rows'],component=['positive']*2+['null']*2,
                    units=[dict(kind='positive',case=a['case'],rows=a['rows']),dict(kind='null',case=b['case'],rows=b['rows'])]) for a,b in zip(pos,null)]
    rng.shuffle(batches);schedule=[i for batch in batches for i in batch['rows']]
    counts=Counter(x for b in batches for x in b['component'])
    c.require(len(schedule)==32768 and len(batches)==8192 and counts==dict(base=29492,positive=1638,null=1638),'Exact preregistered integer counts')
    c.require(all(rows[i]['new_role']=='TRAIN_EXPLORATORY' and rows[i]['repeat']==0 and rows[i]['sampling_probability_rational']!='0' for i in schedule),'Lawful nonzero repeat0 schedule')
    result=dict(seed=20261128,effective_batch=4,microbatch=1,accumulation=4,draws=32768,successful_update_target=8192,counts=dict(counts),
                original_base_probability='exact rational original equal-family 75/25 natural/branch; no renormalization',
                positive_pair_occurrences=819,null_pair_occurrences=819,positive_unique_contrasts=len({(u['case']['root_id'],u['case']['parent'],u['case']['pair']) for u in pos}),
                null_unique_contrasts=len({(u['case']['root_id'],u['case']['parent'],u['case']['pair']) for u in null}),
                pair_arms_adjacent_and_complete=True,pair_batches=819,base_batches=7373,batches=batches,schedule=schedule,
                unique_sources_are_not_repeated_sample_count=True)
    path=out/'C2_SCHEDULE.json';c.output(path,result)
    exposure=Counter();by_family=defaultdict(Counter);cached={}
    for i in set(schedule):
        w=data.window(rows[i],include_rgb=False);valid=w['valid'];marked=w['cell_mask'].sum(1)
        cached[i]=dict(valid=int(valid.sum()),native_token_targets=64*int(valid.sum()),forecast_valid=int(valid[4:].sum()),forecast_token_targets=64*int(valid[4:].sum()),marked_frames=int(((marked>0)&valid).sum()),marked_cells=int(marked[valid].sum()),
                       marked_normalized_weight=float((2*marked[valid]*64/(64+marked[valid])).sum()))
    for i in schedule:
        q=cached[i];exposure.update(q);by_family[rows[i]['family_id']].update(q);by_family[rows[i]['family_id']]['draws']+=1
    component_stream=Counter((cat,rows[i]['stream']) for batch in batches for i,cat in zip(batch['rows'],batch['component']))
    receipt=dict(schedule_identity=c.fp(path),counts=dict(counts),planned_exposure=dict(exposure),by_family={k:dict(v) for k,v in sorted(by_family.items())},component_stream_counts={k[0]+'_'+k[1]:v for k,v in sorted(component_stream.items())},
                 repeated_target_occurrences=True,not_independent_parent_sample_size=True,actual_retained_updates=0)
    c.output(out/'C2_EXPOSURE.json',receipt)
    return receipt

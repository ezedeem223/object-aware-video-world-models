"""Pure EX-B2 ownership/sampling contracts; no private inputs or model imports."""
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
import hashlib
import json
from math import lcm
import random


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class ExactSampler:
    """IID exact rational index mass; zero rows never sampled, one fixed seed."""
    def __init__(self, rows, seed):
        self.mass=[Fraction(r['sampling_probability_rational']) for r in rows]
        require(all(q>=0 for q in self.mass) and sum(self.mass)==1,'Exact nonnegative unit index mass')
        require(all(q==0 for q,r in zip(self.mass,rows) if r.get('excluded_cross_component_exact_duplicate')),'Cross-component duplicate has zero mass')
        denominator=lcm(*(q.denominator for q in self.mass))
        cumulative=[];total=0
        for q in self.mass:
            total+=q.numerator*(denominator//q.denominator);cumulative.append(total)
        require(total==denominator,'Exact integer CDF')
        self.denominator=denominator;self.cumulative=cumulative;self.rng=random.Random(seed)

    def draw(self, n):
        require(isinstance(n,int) and n>=0,'Finite draw count')
        return [bisect_right(self.cumulative,self.rng.randrange(self.denominator)) for _ in range(n)]

    def state(self):return self.rng.getstate()

    def restore(self,state):
        def tuples(x):return tuple(tuples(v) for v in x) if isinstance(x,(list,tuple)) else x
        self.rng.setstate(tuples(state))


def identity(row):
    return (row['root_id'],row['stream'],row.get('parent'),row.get('arm'),row['start'])


def owners(row):
    """Exact ownership list, never inferred from equal token grids."""
    result=[row]+list(row.get('duplicate_owners',[]));unique={}
    for item in result:unique.setdefault(identity(item),item)
    return list(unique.values())


def native_valid(terminated,truncated):
    require(len(terminated)==len(truncated)==20,'Exactly20 genuine transitions')
    stopped=False;result=[]
    for term,trunc in zip(terminated,truncated):
        result.append(not stopped);stopped=stopped or bool(term) or bool(trunc)
    return result


def event_intersection(*, owner, anchor_h, pair_actions, pair_codes, valid, reach):
    """Map one source-owned event onto native CE and forecast supervision.

    This reports event-qualified changed tokens, never causal ball-token ownership.
    Branch z[h-1] is observation o_h; a[h-1] produces it. Negative history
    belongs to the common natural prefix, not a negative array index.
    """
    require(owner['stream']=='BRANCH','Only exact branch ownership supplies this event join')
    start=int(owner['start']);frame=int(anchor_h)-start
    if not 1<=frame<=20 or not valid[frame-1]:return None
    a,b=pair_actions;za,zb=pair_codes
    require(anchor_h<=min(len(a),len(b),len(za),len(zb)),'Real event targets exist')
    differences=[t for t,(x,y) in enumerate(zip(a,b)) if x!=y and start<=t<anchor_h]
    if not differences:return None
    changed=[k for k,(x,y) in enumerate(zip(za[anchor_h-1],zb[anchor_h-1])) if x!=y]
    if not changed:return None
    require(len(za[anchor_h-1])==len(zb[anchor_h-1])==16,'Native16-code event targets')
    divergent=[h for h in range(max(1,start),anchor_h) if h<=min(len(za),len(zb)) and list(za[h-1])!=list(zb[h-1])]
    direct=bool(reach and reach['direct_action_target_supported'] and anchor_h in reach['future_relative_observations'] and frame>=5)
    return dict(loss_frame=frame,loss_transition=frame-1,target_token_positions=[17*frame+k for k in changed],
                changed_code_indices=changed,discriminating_action_times=differences,
                discriminating_action_positions=[16+17*(t-start) for t in differences],
                native_teacher_forced_supervision=True,initial_five_forecast_target=frame>=5,
                direct_source_reachability=direct,already_divergent_true_prefix=bool(divergent),
                earlier_divergent_code_frames=divergent,mask_attribution='SOURCE_EVENT_QUALIFIED_NOT_CAUSAL_BALL_OWNERSHIP')


def exposure_summary(rows,event_windows,schedule,batch_size):
    """Reporting planned sample occurrences; not successful retained updates."""
    require(len(schedule)%batch_size==0,'Complete planned batches')
    mass=[Fraction(r['sampling_probability_rational']) for r in rows];counts=Counter(schedule)
    total=len(schedule);result=[];union=set()
    for unit,windows in sorted(event_windows.items()):
        ids=set(windows);union.update(ids);p=sum((mass[i] for i in ids),Fraction(0))
        result.append(dict(unit_id=unit,canonical_windows=sorted(ids),probability_rational=str(p),
                           expected_exposures=float(total*p),planned_draws=sum(counts[i] for i in ids),
                           IID_zero_visit_probability=float((1-float(p))**total),
                           repeated_occurrences_are_not_independent_parents=True))
    return dict(unit_rows=result,union_probability_rational=str(sum((mass[i] for i in union),Fraction(0))),
                union_draws=sum(counts[i] for i in union),planned_draws=total,planned_updates=total//batch_size,
                schedule_sha256=digest(schedule),not_actual_retained_training=True)


def reprime_history(initial,generated,all_actions):
    """v1.2.1: a re-prime contains generated frames only, capped at20."""
    require(generated,'No re-prime on source future')
    frames=list(generated[-20:]);n=len(frames)-1
    actions=list(all_actions[-n:]) if n else []
    require(len(actions)==n and len(frames)<=20,'Generated-only temporal cache alignment')
    return frames,actions


def validate_scientific_amendment(amendment,outline_sha):
    require(amendment.get('explicit_scientific_amendment_accepted') is True,'Explicit prospective C0 exception')
    require(amendment.get('outline_sha256')==outline_sha,'Exact v1.2.1 reference')
    require(amendment.get('original_D1_only') is True and amendment.get('Partition_B_only') is True,'OriginalD1 and existingB only')
    require(amendment.get('original_failed_gates_preserved') is True,'Historical failures remain unchanged')
    return True

"""Stage 1 repair primitives; no source/model IO or execution on import.

The accepted Stage 1 outline is the authority. These primitives do not grant
EX-B1-P/EX-B1, fit any real data, initialize a model or extend the one-repair
allowance. The active handoff's exact full-court/readout/guard contract must
be reconciled before freezing an executable scientific packet.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json

from .contracts import require

FIT_FAMILIES = frozenset((
    'PROSPECTIVE_FINITE_649b0f4491b34df1c719',
    'PROSPECTIVE_FINITE_93e6ca077072fb345e71',
))
REGIONS = ('ball', 'player', 'opponent', 'background')
REGION_WEIGHTS = (.50, .15, .15, .20)
MARGIN = 1 / 255


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def select_fit_targets(fit_rows, diagnostic_rows):
    """Exclude exact target leakage from FIT; never remove DIAG rows.

    Inputs are metadata, with frame and token hashes computed later only under
    the exact data-read grant. Token equality with unequal targets is retained
    as an alias observation, not mistaken for target duplication.
    """
    required = ('family_id', 'frame_sha256', 'token_sha256', 'owner_id')
    for row in list(fit_rows) + list(diagnostic_rows):
        require(all(row.get(k) for k in required), 'Complete frame ownership identity')
        for k in ('frame_sha256', 'token_sha256'):
            require(len(row[k]) == 64 and all(c in '0123456789abcdef' for c in row[k]), 'SHA256 '+k)
    require(all(r['family_id'] in FIT_FAMILIES for r in fit_rows), 'FIT only F02/F03')
    require(all(r['family_id'] not in FIT_FAMILIES for r in diagnostic_rows), 'DIAG must remain separate')
    require(len({r['owner_id'] for r in fit_rows}) == len(fit_rows), 'Unique FIT owner IDs')
    diagnostic_frames = {r['frame_sha256'] for r in diagnostic_rows}
    diagnostic_tokens = defaultdict(set)
    for r in diagnostic_rows:
        diagnostic_tokens[r['token_sha256']].add(r['frame_sha256'])
    kept, excluded, aliases = [], [], []
    for r in fit_rows:
        if r['frame_sha256'] in diagnostic_frames:
            excluded.append(r)
        else:
            kept.append(r)
            if r['token_sha256'] in diagnostic_tokens:
                aliases.append(dict(fit_owner=r['owner_id'], token_sha256=r['token_sha256'],
                    fit_frame_sha256=r['frame_sha256'],
                    diagnostic_frame_sha256=sorted(diagnostic_tokens[r['token_sha256']])))
    return dict(fit_rows=kept, excluded_fit_exact_targets=excluded,
                cross_role_equal_tokens_unequal_targets=aliases,
                diagnostic_rows=list(diagnostic_rows),
                present_fit_families=sorted({r['family_id'] for r in kept}))


def hierarchical_unit_weights(rows, expected_families=FIT_FAMILIES):
    """Exact family -> parent -> unique loss-unit normalization.

    Every source owner is retained for provenance. Repeating an identical
    canonical unit in one parent cannot multiply its gradient mass. A shared
    unit can carry several declared owners and receives the sum of their
    independently normalized masses in one loss evaluation.
    """
    families = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    owners = defaultdict(set)
    for r in rows:
        for k in ('family_id', 'parent_id', 'unit_id'):
            require(r.get(k) is not None, 'Explicit hierarchical unit '+k)
        families[r['family_id']][r['parent_id']][r.get('target_id',r['unit_id'])].add(r['unit_id'])
        owners[r['unit_id']].add((r['family_id'], str(r['parent_id'])))
    require(set(families) == set(expected_families), 'No missing/extra FIT family or silent renormalization')
    mass = defaultdict(Fraction)
    for family, parents in families.items():
        require(parents, 'Nonempty FIT family')
        for parent, targets in parents.items():
            require(targets, 'Nonempty FIT parent')
            for target,units in targets.items():
                for unit in units:
                    mass[unit] += Fraction(1, len(families)*len(parents)*len(targets)*len(units))
    require(sum(mass.values()) == 1, 'Exact total unit probability')
    return dict(unit_weights={k: str(v) for k,v in sorted(mass.items())},
                unique_units=len(mass), owner_count=sum(len(x) for x in owners.values()),
                family_parent_counts={f:len(p) for f,p in sorted(families.items())},
                mass_is_not_independent_sample_count=True)


def configure_decoder_only(model):
    """Enable the actual decoder directly; Phase3 parent.train freezes it.

    Calling this is not an optimizer step. Real model loading/ownership checks
    belong inside the separately approved preflight, never a metadata review.
    """
    model.eval()
    model.requires_grad_(False)
    require(hasattr(model, 'encoder') and hasattr(model, 'decoder') and hasattr(model, 'transformer'), 'Pinned model components')
    model.encoder.eval()
    model.transformer.eval()
    model.decoder.train(True)
    model.decoder.requires_grad_(True)
    named = list(model.named_parameters(remove_duplicate=False))
    train = [(n,p) for n,p in named if n.startswith('decoder.')]
    frozen = [(n,p) for n,p in named if not n.startswith('decoder.')]
    require(train and frozen, 'Actual decoder and frozen parameters exist')
    require(not ({id(p) for _,p in train} & {id(p) for _,p in frozen}), 'No shared parameter object across freeze boundary')
    train_storage = {p.untyped_storage().data_ptr() for _,p in train if p.numel()}
    frozen_storage = {p.untyped_storage().data_ptr() for _,p in frozen if p.numel()}
    frozen_storage.update(b.untyped_storage().data_ptr() for n,b in model.named_buffers(remove_duplicate=False)
                          if not n.startswith('decoder.') and b.numel())
    require(not train_storage.intersection(frozen_storage), 'No trainable/frozen storage alias')
    require(all(p.requires_grad for _,p in train) and all(not p.requires_grad for _,p in frozen), 'Exact decoder gradient ownership')
    if hasattr(model.encoder, 'quantizer'):
        q = model.encoder.quantizer
        require(getattr(q, 'restart_dead_codes_after', 0.) == 0., 'No forward-time dictionary revival')
        require(not q.training, 'Quantizer statistics remain evaluation-only')
    return dict(trainable_names=sorted(n for n,_ in train),
                trainable_parameters=sum(p.numel() for _,p in train),
                frozen_names=sorted(n for n,_ in frozen),
                token_map_must_stay_unchanged=True)


def assert_decoder_optimizer(model, optimizer):
    wanted = {id(p) for n,p in model.named_parameters() if n.startswith('decoder.')}
    actual = [p for g in optimizer.param_groups for p in g['params']]
    require(len(actual) == len({id(p) for p in actual}), 'No duplicate optimizer parameters')
    require({id(p) for p in actual} == wanted, 'Optimizer contains exactly the decoder')
    require(all(p.requires_grad for p in actual), 'Optimizer parameters need gradients')
    require(all(not p.requires_grad and p.grad is None for n,p in model.named_parameters()
                if not n.startswith('decoder.')), 'No frozen gradients')


def assert_frozen_state(before, after):
    import torch
    names = {n for n in before if not n.startswith('decoder.')}
    require(names == {n for n in after if not n.startswith('decoder.')}, 'Frozen state names unchanged')
    require(all(torch.equal(before[n], after[n]) for n in names), 'Frozen tensor or buffer mutated')


def _probabilities(value, size, *, device, dtype, allow_zero=False):
    import torch
    w = torch.as_tensor(value, device=device, dtype=dtype)
    require(w.shape == (size,) and torch.isfinite(w).all().item() and ((w>=0) if allow_zero else (w>0)).all().item(), 'Finite declared unit probabilities')
    require(abs(w.sum().item()-1.) < 1e-6, 'Fixed probability sum; no silent renormalization')
    return w


def _masked_frame_mae(a, b, mask, *, allow_empty=False):
    """Each frame has its own region denominator, before group balancing."""
    import torch
    require(mask.dtype == torch.bool and mask.shape == (len(a), *a.shape[-2:]), 'Boolean spatial mask')
    area = mask.sum((1,2))
    require(allow_empty or (area>0).all().item(), 'Empty/unknown required loss region must stop')
    return (a-b).abs().mul(mask[:,None]).sum((1,2,3))/(3*area.clamp_min(1))


def decoder_repair_loss(prediction, target, masks, reconstruction_weights,
                        positive, negative, *, family_ids):
    """One proposed fixed objective, with explicit externally frozen units.

    `positive`/`negative`: left/right integer vectors, paired ball mask,
    normalized family-parent-unit weights. No DIAG labels or source inputs
    enter the renderer. Pilot/retained callers supply only approved FIT IDs.
    Missing support stops; this function does not change fixed class weights.
    """
    import torch
    require(prediction.shape == target.shape and prediction.ndim==4 and prediction.shape[1]==3 and len(prediction)>0, 'RGB prediction/target shape')
    declared=[{x} if isinstance(x,str) else set(x) for x in family_ids]
    require(len(declared)==len(prediction) and all(x and x<=FIT_FAMILIES for x in declared)
            and set.union(*declared)==set(FIT_FAMILIES), 'Loss FIT families only, both mandatory')
    require(target.requires_grad is False, 'Targets do not receive gradients')
    require(torch.isfinite(prediction).all().item() and torch.isfinite(target).all().item(), 'Finite decoder loss images')
    parts={}
    rec=prediction.new_zeros(())
    for name, coefficient in zip(REGIONS, REGION_WEIGHTS):
        require(name in masks, 'Mandatory region '+name)
        region_probability=reconstruction_weights[name] if isinstance(reconstruction_weights,dict) else reconstruction_weights
        conditional=isinstance(reconstruction_weights,dict)
        weights=_probabilities(region_probability,len(prediction),device=prediction.device,dtype=prediction.dtype,allow_zero=conditional)
        area=masks[name].sum((1,2));require(((area>0)|(weights==0)).all().item(), 'No probability on unknown/empty source region')
        require(set.union(*(declared[i] for i in range(len(prediction)) if weights[i].item()>0))==set(FIT_FAMILIES), 'Required reconstruction family/region stratum missing')
        value=(_masked_frame_mae(prediction,target,masks[name],allow_empty=conditional)*weights).sum()
        parts[name+'_masked_MAE']=value
        rec=rec+coefficient*value
    def pairs(batch, purpose):
        require(all(k in batch for k in ('left','right','mask','weights')), 'Complete '+purpose+' pair ownership')
        left=torch.as_tensor(batch['left'],device=prediction.device,dtype=torch.long)
        right=torch.as_tensor(batch['right'],device=prediction.device,dtype=torch.long)
        require(left.ndim==1 and right.shape==left.shape and len(left)>0, 'Nonempty '+purpose+' stratum')
        require(((left>=0)&(right>=0)&(left<len(prediction))&(right<len(prediction))).all().item(), 'Valid pair indices')
        require(purpose!='positive' or (left!=right).all().item(), 'Positive source pair must remain distinguishable')
        require(all(declared[a]&declared[b] for a,b in zip(left.tolist(),right.tolist())), 'Matched pair has a common declared family owner')
        w=_probabilities(batch['weights'],len(left),device=prediction.device,dtype=prediction.dtype)
        mask=batch['mask'];a,b=prediction[left],prediction[right];x,y=target[left],target[right]
        return a,b,x,y,mask,w
    a,b,x,y,mask,pw=pairs(positive,'positive')
    signed=_masked_frame_mae(a-b,x-y,mask)/2
    matched=(_masked_frame_mae(a,x,mask)+_masked_frame_mae(b,y,mask))/2
    swapped=(_masked_frame_mae(a,y,mask)+_masked_frame_mae(b,x,mask))/2
    hinge=torch.relu(MARGIN-(swapped-matched))/(1+MARGIN)
    pos=((signed+hinge)/2*pw).sum()
    a,b,x,y,mask,nw=pairs(negative,'pure negative')
    require(((x-y).mul(mask[:,None])==0).all().item(), 'Non-null source ROI cannot be a pure negative')
    neg=(_masked_frame_mae(a,b,mask)*nw).sum()
    total=.50*rec+.25*pos+.25*neg
    parts.update(Lrec=rec,Lpos=pos,Lneg=neg,total=total,
                 positive_signed_contrast=(signed*pw).sum(),positive_assignment_hinge=(hinge*pw).sum())
    require(torch.isfinite(total).item(), 'Finite combined repair loss')
    return total,parts


def adjudicate_repair(*, required_gates, gates, retained_updates,
                      decoder_weights_changed, independent_verified,
                      comparability_verified, integrity_ok, data_validity,
                      before, after, metric_directions):
    """Keep genuine improvement distinct from qualification and C0 authority.

    The frozen protocol supplies the COMPLETE required gate set. This helper
    cannot replace missing active-handoff gates with a convenient subset.
    Directional changes are reported numerically; `substantial` is not invented
    from an arbitrary threshold or used to dispatch an ungranted C0 run.
    """
    require(required_gates and set(gates)==set(required_gates), 'All frozen required gates must be present')
    require(all(v is None or type(v) is bool for v in gates.values()), 'Explicit gate verdicts')
    require(data_validity in ('SUFFICIENT','UNDERPOWERED','UNRESOLVED'), 'Explicit evidence validity')
    require(retained_updates>=0, 'Nonnegative retained update receipt')
    changes={}
    for metric,direction in metric_directions.items():
        require(direction in ('higher','lower'), 'Declared improvement direction')
        old,new=before.get(metric),after.get(metric)
        if old is None or new is None:
            changes[metric]=dict(before=old,after=new,change=None,improved=None)
        else:
            import math
            require(math.isfinite(old) and math.isfinite(new), 'Finite comparable scientific scalar')
            changes[metric]=dict(before=old,after=new,change=new-old,
                                 improved=new>old if direction=='higher' else new<old)
    trained=retained_updates>0 and decoder_weights_changed
    if not integrity_ok:status='ABORT'
    elif not trained:status='NOT_TRAINED'
    elif data_validity!='SUFFICIENT':status=data_validity
    elif not independent_verified or not comparability_verified or any(v is None for v in gates.values()):status='UNRESOLVED'
    elif all(gates.values()):status='PASS'
    else:status='NO_GO'
    verified_change=bool(trained and independent_verified and comparability_verified and integrity_ok
                         and any(v['improved'] is True for v in changes.values()))
    return dict(status=status,actual_retained_updates=retained_updates,
        decoder_weights_changed=decoder_weights_changed,metric_changes=changes,
        verified_directional_improvement=verified_change,
        substantial_improvement='NOT_AUTOMATICALLY_ADJUDICATED; report magnitude and precommitted margins',
        failed_gates=sorted(k for k,v in gates.items() if v is False),
        unresolved_gates=sorted(k for k,v in gates.items() if v is None),
        C0_authorized=False,
        partial_improvement_requires_explicit_prospective_C0_amendment=(status!='PASS' and verified_change),
        C0_representation_sufficiency='REQUIRES_RESULT_BASED_SCIENTIFIC_REVIEW; not inferred from partial improvement',
        another_repair_authorized=False,historical_results_preserved=True)

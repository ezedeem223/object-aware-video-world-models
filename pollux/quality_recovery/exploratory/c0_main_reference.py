"""Materialize only registered existing H32 source references before C0.

No retokenization, neural execution, source collection, threshold fitting or
change to the source-defined source/target/mask contract.
"""
from collections import defaultdict
from fractions import Fraction

from . import c0_main_common as c
from .c0_contracts import require,digest


def teacher_indices(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if Fraction(r['sampling_probability_rational'])>0:groups[r['family_id'],r['stream']].append(i)
    result=[]
    for key,indices in sorted(groups.items()):
        require(len(indices)>=4,'Four deterministic evaluation windows per family/stream')
        result.extend(indices[(len(indices)-1)*q//3] for q in range(4))
    require(len(result)==len(set(result))==80 and len(groups)==20,'Fixed80-window native evaluation registry')
    return result


def run(p,started):
    import numpy as np
    from .fullcourt_repair_geometry import reconstruction_masks
    meter=c.Meter(p,'reference',started);data=c.load_tokens(p,meter)
    index=c.read_input(p['index_path'],p,meter);ids=teacher_indices(index['rows'])
    src=c.read_input(p['source_evaluation_path'],p,meter)
    spec=p['geometry_input'];saved=c.load_members(c.ROOT/spec['path'],spec['identity'],p['geometry_cache_members'],meter,'geometry')
    arrays={'past__real':saved['past__real'],'past__decoded':saved['past__decoded']};arms={}
    for name,spec in p['source_reference_archives'].items():
        raw=c.load_members(c.ROOT/name,p['input_identities'][name],spec['members'],meter,'source')
        for arm in spec['arms']:
            rid,parent,label=arm['root_id'],arm['parent'],arm['arm'];prefix=data.branch[rid,parent,label];stem=f'p{parent}__{label}__r0__'
            real=raw[stem+'frames'];native=raw[stem+'native_rgb']
            require(real.shape==(32,3,64,64) and real.dtype==np.uint8 and native.shape==(32,210,160,3) and native.dtype==np.uint8,'Exactly existing32 genuine source frames')
            require(np.array_equal(real[:16],saved[prefix+'__real']) and np.array_equal(native[:16],saved[prefix+'__native_reference']),'Exact existing16-to32 source ownership/time/preprocessing join')
            arrays[prefix+'__real']=real;arrays[prefix+'__native_reference']=native
            arrays[prefix+'__decoded']=saved[prefix+'__decoded']
            masks={name:[] for name in ('ball_original','ball','player','opponent','background')}
            for image in native:
                meter.reserve('source_projection_calls');m=reconstruction_masks(image)
                masks['ball_original'].append(m['ball']);m['ball']=m['ball']&~(m['player']|m['opponent'])
                for name in ('ball','player','opponent','background'):masks[name].append(m[name])
            for name,values in masks.items():arrays[prefix+'__mask_'+name]=np.stack(values)
            arms[rid,parent,label]=True
    require(set(arms)=={(r['root_id'],r['parent'],r['arm']) for r in p['evaluation_arms']},'Every frozen trajectory source, no outcome selection')
    existing={tuple([r['root_id'],r['parent'],r['pair'],r['h']]):r for r in src['rows']}
    cases=[]
    for r in p['case_definitions']:
        rid,parent,pair,h=r['root_id'],r['parent'],r['pair'],r['h'];a,b=pair.split('_vs_');pa=data.branch[rid,parent,a];pb=data.branch[rid,parent,b]
        ball=arrays[pa+'__mask_ball_original'][h-1]|arrays[pb+'__mask_ball_original'][h-1]
        paddles=arrays[pa+'__mask_player'][h-1]|arrays[pb+'__mask_player'][h-1]|arrays[pa+'__mask_opponent'][h-1]|arrays[pb+'__mask_opponent'][h-1]
        clean=ball&~paddles;old=existing[rid,parent,pair,h]
        require(np.flatnonzero(clean).tolist()==old['prospective_source_ball_union_without_source_paddles'],'Same frozen source-only paired mask')
        contrast=float(np.abs(arrays[pa+'__real'][h-1].astype(np.float64)-arrays[pb+'__real'][h-1].astype(np.float64))[:,clean].mean()/255) if clean.any() else None
        require((contrast is None and old['source_ball_only_contrast'] is None) or (contrast is not None and old['source_ball_only_contrast'] is not None and abs(contrast-old['source_ball_only_contrast'])<2e-6),'Same registered clean source effect, no model-result selection')
        cases.append({**r,'source_ball_indices':np.flatnonzero(clean).tolist(),'paddle_overlap_excluded_pixels':int((ball&paddles).sum()),
            'clean_source_ball_contrast':contrast,'clean_source_effect_qualified':bool(contrast is not None and contrast>0)})
    member_names=sorted(arrays);require(member_names==sorted(p['reference_cache_members']),'Exact reference member extent')
    identity=c.save_arrays(c.STUDY/'REFERENCE_DATA.npz',arrays,meter)
    c.output(c.STUDY/'REFERENCE_RECEIPT.json',dict(identity=identity,members=member_names,uncompressed_bytes=sum(a.nbytes for a in arrays.values()),
        source_archive_opens=meter.counts['source_opens'],encoder_forwards=0,optimizer_calls=0,counts=dict(meter.counts),peak_memory=meter.peak))
    registry=dict(cases=cases,teacher_indices=ids,teacher_index_sha=digest(ids),evaluation_arms=p['evaluation_arms'],
        primary_horizon=p['primary_horizon'],source_rule=p['source_rule'],no_result_dependent_selection=True,model_forwards=0)
    c.output(c.STUDY/'FROZEN_EVALUATION_REGISTRY.json',registry)
    c.output(c.STUDY/'REFERENCE_READY.json',dict(status='SOURCE_REFERENCES_FROZEN_BEFORE_C0',registry_sha=digest(registry),case_count=len(cases),arms=len(arms),native_teacher_windows=len(ids)))


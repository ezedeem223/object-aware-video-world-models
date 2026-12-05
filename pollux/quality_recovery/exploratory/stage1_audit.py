"""One authorized saved-output source/ownership/geometry audit for EX-B1-P."""
from collections import Counter,defaultdict
from fractions import Fraction
import copy
import hashlib
import io
import json
import math
import zipfile

from .stage1_preflight_common import ROOT,SOURCE,STUDY,read,fp,output,load_derived,frame_sha,token_sha,Meter
from .contracts import require,digest
from .representation_repair import FIT_FAMILIES,select_fit_targets,hierarchical_unit_weights
from .fullcourt_repair_geometry import native_reference,native_center,image_candidates,image_readout,reconstruction_masks,analyze_saved_contexts


def occupancy(samples):
    import numpy as np
    groups=defaultdict(list)
    for s in samples:groups[(s['family_id'],s['stream'])].append(s)
    result=[]
    for (family,stream),values in sorted(groups.items()):
        codes=np.stack([r['codes'] for r in values]);counts=np.bincount(codes.ravel(),minlength=64);p=counts[counts>0]/counts.sum()
        result.append(dict(family_id=family,stream=stream,frames=len(codes),token_assignments=int(counts.sum()),
            occupancy=counts.tolist(),used_codes=int((counts>0).sum()),dead_entries_on_this_population=int((counts==0).sum()),
            entropy_nats=float(-(p*np.log(p)).sum()),perplexity=float(np.exp(-(p*np.log(p)).sum())),
            unique_grids=len(np.unique(codes,axis=0)),unique_RGB_targets=len({r['frame_sha256'] for r in values}),
            source_ball_observability=dict(Counter(r['native_ref']['status'] for r in values)),
            correlated_ownership_occurrences_not_independent_examples=True,not_spatial_ball_ownership=True))
    return result


def alias_bounds(samples):
    import numpy as np
    groups=defaultdict(list)
    for r in samples:
        c=r['native_ref']['center']
        if c is not None:groups[r['token_sha256']].append((r['owner_id'],c))
    rows=[]
    for token,items in sorted(groups.items()):
        if len(items)<2:continue
        y=np.asarray([c for _,c in items]);median=np.median(y,axis=0)
        error=np.abs(y-median).sum(1)
        rows.append(dict(token_sha256=token,observations=len(items),distinct_targets=len(np.unique(y,axis=0)),
            owner_ids=[x[0] for x in items],coordinate_median=median.tolist(),
            minimum_mean_coordinate_L1_sum=float(error.mean()),
            lower_bound_mean_Euclidean_error=float(error.mean()/math.sqrt(2))))
    return dict(groups=rows,finite_equal_grid_groups=len(rows),
        conflicting_groups=sum(r['distinct_targets']>1 for r in rows),
        not_global_information_sufficiency=True,weak_probe_does_not_establish_absence=True)


def cell_patterns(pairs,owners):
    import numpy as np
    groups=defaultdict(list);matched=Counter()
    def paddle_signature(native):
        result=[]
        for color in ((92,186,92),(213,130,74)):
            mask=np.all(native==np.asarray(color,np.uint8),axis=2);mask[:34]=False;mask[194:]=False
            y,x=np.nonzero(mask);result.append(None if not len(x) else (int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)))
        return result
    for item in pairs:
        r=item['row'];a,b=owners[item['left_owner']],owners[item['right_owner']]
        kind='source_E1' if r['source_label']=='E1_PRE_SCORE' else 'pure_null' if r['source64_ball_contrast']==0 else 'other_source_negative'
        groups[(r['family_id'],kind)].append((a['codes']!=b['codes']).reshape(4,4))
        if paddle_signature(a['native'])==paddle_signature(b['native']):matched[kind]+=1
    return dict(rows=[dict(family_id=f,stratum=k,pairs=len(xs),changed_cell_counts=np.stack(xs).sum(0).tolist(),
                     cell_interpretation='Descriptive grid positions,not measured ball ownership') for (f,k),xs in sorted(groups.items())],
                paddle_geometry_matched_pairs=dict(matched),no_reference_pixels_enter_probe=True)


def quality_baseline(frames,payload):
    import numpy as np
    groups={name:[] for name in ('ball','player','opponent','background','whole_image','ghost_components','oversized_pixels')}
    for i,frame in enumerate(frames):
        old_index=int(payload['old_decoded_index'][i]) if 'old_decoded_index' in payload else i
        if old_index<0:continue
        image=payload['old_decoded'][old_index].astype(np.float64);truth=payload['real'][i].astype(np.float64)/255
        masks=payload['masks'][i];error=np.abs(image-truth).mean(0)
        refs=frame['owners'];readout=image_readout(image)
        native_truth=native_reference(payload['native'][i])
        ghost=None
        if native_truth['status']=='NO_VISIBLE_NATIVE_BALL':ghost=len(readout['centers'])
        elif native_truth['status']=='VISIBLE':
            c=native_truth['center'];distances=[math.hypot(p[0]-c[0],p[1]-c[1]) for p in readout['centers']]
            ghost=len(distances)-int(bool(distances) and min(distances)<=2)
        for name in groups:
            if name in ('ball','player','opponent','background'):
                mask=masks[('ball','player','opponent','background').index(name)]
                if not mask.any():continue
                value=float(error[mask].mean())
            elif name=='whole_image':value=float(error.mean())
            elif name=='ghost_components':
                if ghost is None:continue
                value=float(ghost)
            else:value=float(sum(x['area'] for x in readout['oversized_artifacts']))
            for owner in refs:groups[name].append(dict(family_id=owner['family_id'],parent_id=owner['parent_id'],unit_id=str(i),target_id=frame['frame_sha256'],value=value))
    result={}
    for name,rows in groups.items():
        present={r['family_id'] for r in rows}
        if present!=set(FIT_FAMILIES):result[name]=dict(status='EMPTY_REQUIRED_CAL_STRATUM',baseline=None,margin=None);continue
        w=hierarchical_unit_weights(rows)['unit_weights'];values={r['unit_id']:r['value'] for r in rows}
        value=sum(float(Fraction(probability))*values[unit] for unit,probability in w.items())
        result[name]=dict(status='CAL_BASELINE_MEASURED',baseline=value,
                          margin=0. if name in ('ghost_components','oversized_pixels') else max(1/255,.05*value),
                          rule='No ghost/artifact increase;otherwise max(1/255,5% oldCAL baseline);frozen before candidate')
    return result


def audit(p,started):
    import numpy as np
    meter=Meter(p,'audit',started)
    old_context=read(SOURCE/'PAST_CONTEXT_CONDITIONAL_DIAGNOSTIC.json')
    registry=read(ROOT/p['corrected_case_registry_path'])['rows']
    require(len(registry)==1803 and sum(r['anchor'] for r in registry)==31,'Unchanged1803/31 registry')
    arrays=load_derived('PAST_CONTEXT_ARRAYS.npz',('native','real','codes','decoded'),p,meter)
    require(arrays['native'].shape==(62,5,210,160,3) and arrays['codes'].shape==(62,5,16),'Exact62-context export')
    contexts=copy.deepcopy(old_context['contexts'])
    # Remove old derived features; the same old reduction recomputes them under
    # prospectively corrected geometry. Histories/censor/actions stay fixed.
    contexts=[{k:r[k] for k in ('root_id','family_id','parent','past4_actions','future_reference')} for r in contexts]
    context_index={(r['root_id'],r['parent']):i for i,r in enumerate(contexts)}
    fit=[];by_owner={};diagonal_cached={};raw_code_maps={};natural_expect={};paired_expect={}
    all_sources={s['root_id']:s for s in p['sources']}
    def add_fit(native,real,codes,decoded,*,rid,parent,stream,arm,step):
        require(all_sources[rid]['family_id'] in FIT_FAMILIES,'FIT payload stays inCAL')
        ref=native_reference(native);owner=f'{rid}:p{parent}:{stream}:{arm}:{step}'
        record=dict(owner_id=owner,root_id=rid,family_id=all_sources[rid]['family_id'],parent_id=f'{rid}:p{parent}',
                    parent=parent,stream=stream,arm=arm,step=step,frame_sha256=frame_sha(real),token_sha256=token_sha(codes),
                    native_sha=hashlib.sha256(native.tobytes()).hexdigest(),native_ref=ref)
        record.update(native=native.copy(),real=real.copy(),codes=codes.copy(),old_decoded=None if decoded is None else decoded.copy())
        fit.append(record);by_owner[owner]=record
    for i,r in enumerate(contexts):
        source=all_sources[r['root_id']];parent=next(x for x in source['parents'] if x['number']==r['parent'])
        for k in range(5):
            if r['family_id'] in FIT_FAMILIES:
                add_fit(arrays['native'][i,k],arrays['real'][i,k],arrays['codes'][i,k],arrays['decoded'][i,k],
                    rid=r['root_id'],parent=r['parent'],stream='PAST_NATURAL',arm='HISTORY',step=k-4)
            natural_expect[(r['root_id'],parent['elapsed']-4+k)]=frame_sha(arrays['real'][i,k])
    cal_pairs=[]
    for rid,parent in p['parents']:
        meter.check();ctx=contexts[context_index[(rid,parent)]];family=ctx['family_id'];cal=family in FIT_FAMILIES
        members=('native_reference','real','codes','decoded') if cal else ('native_reference','real','codes')
        arms={}
        for arm in ('UP','DOWN','NOOP'):
            name=f'paired_{rid}_{parent}_{arm}.npz';a=load_derived(name,members,p,meter)
            require(a['real'].shape==(16,3,64,64) and a['codes'].shape==(32,16),'Exact first16 RGB/all32 code export')
            require(a['real'].dtype==np.uint8 and a['native_reference'].dtype==np.uint8 and a['codes'].dtype==np.int64,'Bound array dtypes')
            centers=[native_center(x) for x in a['native_reference']]
            ctx['future_reference'][arm]['centers']=centers
            if cal:
                for h in range(16):add_fit(a['native_reference'][h],a['real'][h],a['codes'][h],a['decoded'][h],rid=rid,parent=parent,stream='BRANCH',arm=arm,step=h+1)
                arms[arm]=a
            else:
                raw_code_maps[(rid,parent,arm)]=a['codes'].copy()
                for h in range(16):paired_expect[(rid,parent,arm,h+1)]=frame_sha(a['real'][h])
        if cal:
            for r in registry:
                if r['root_id']!=rid or r['parent']!=parent:continue
                a,b=r['pair'].split('_vs_');h=r['h'];left=f'{rid}:p{parent}:BRANCH:{a}:{h}';right=f'{rid}:p{parent}:BRANCH:{b}:{h}'
                cal_pairs.append(dict(row=dict(r),left_owner=left,right_owner=right))
    require(len(fit)==583 and len(cal_pairs)==294,'ExactCAL583 occurrences/294 pair rows before exclusions')
    for source in p['sources']:
        name=f'natural_tokens_{source["root_id"]}.npz'
        codes=load_derived(name,('codes',),p,meter)['codes']
        require(codes.shape==(source['natural_steps']+1,16),'Full diagnostic natural code lineage')
        raw_code_maps[(source['root_id'],'NATURAL')]=codes
    cal_source_receipts=[];cal_hashes=[]
    for s in p['calibration_original_sources']:
        rid=s['root_id'];path=ROOT/s['arrays']['path'];meter.reserve('original_source_opens')
        selected=('reset_frames','reset_native_rgb','nat__frames','nat__native_rgb');values={}
        with path.open('rb') as f:
            meter.reserve('original_hash_passes');require(hashlib.file_digest(f,'sha256').hexdigest()==s['arrays']['sha256'],'CAL source before hash')
            f.seek(0)
            with zipfile.ZipFile(f) as archive:
                require(len(archive.namelist())==len(set(archive.namelist())),'CAL unique archive members')
                for member in selected:
                    meter.reserve('original_member_decompressions')
                    with archive.open(member+'.npy') as payload:value=np.load(payload,allow_pickle=False)
                    meter.reserve('original_member_bytes',value.nbytes);require(value.dtype==np.uint8,'CAL natural source uint8')
                    values[member]=value
            f.seek(0);meter.reserve('original_hash_passes');require(hashlib.file_digest(f,'sha256').hexdigest()==s['arrays']['sha256'],'CAL source after hash')
        real=np.concatenate((values['reset_frames'][None],values['nat__frames']))
        native=np.concatenate((values['reset_native_rgb'][None],values['nat__native_rgb']))
        require(real.shape==(s['natural_steps']+1,3,64,64) and native.shape==(s['natural_steps']+1,210,160,3),'CAL natural exact indexed source extent')
        codes=raw_code_maps[(rid,'NATURAL')]
        for h in range(len(real)):
            if h%128==0:meter.check()
            add_fit(native[h],real[h],codes[h],None,rid=rid,parent='NATURAL_EPISODE',stream='NATURAL_EPISODE',arm='NATURAL',step=h)
            r=fit[-1];cal_hashes.append(dict(owner_id=r['owner_id'],frame_sha256=r['frame_sha256'],token_sha256=r['token_sha256'],native_ref=r['native_ref'],
                native_sha=hashlib.sha256(native[h].tobytes()).hexdigest(),raw_root=rid,natural_step=h))
            want=natural_expect.get((rid,h))
            if want is not None:require(want==r['frame_sha256'],'Cached CAL past matches its exact original natural target')
        cal_source_receipts.append(dict(root_id=rid,members=list(selected),target_frames=len(real),source_identity=s['arrays']))
        del values,real,native
    require(len(fit)==3396,'CAL2813 full natural plus583 cached ownership occurrences,not independent frames')
    output(STUDY/'CAL_NATURAL_HASH_CERTIFICATE.json',dict(rows=cal_hashes,source_receipts=cal_source_receipts,
        source_target_frames=2813,source_preprocessing='Original EX-B source identity and checked INTER_AREA route reused;no re-encoding'))
    diagnostic_rows=[];source_receipts=[]
    for s in p['diagnostic_original_sources']:
        rid=s['root_id'];path=ROOT/s['arrays']['path'];meter.reserve('original_source_opens')
        selected=['reset_frames','nat__frames']+[f'p{parent["number"]}__{t["arm"]}__r0__frames' for parent in s['parents'] for t in parent['tapes'] if t['repeat']==0]
        require(len(selected)==2+3*len(s['parents']),'Narrow original RGB members only')
        source_frames=0
        with path.open('rb') as f:
            meter.reserve('original_hash_passes');require(hashlib.file_digest(f,'sha256').hexdigest()==s['arrays']['sha256'],'Original diagnostic source identity before')
            f.seek(0)
            with zipfile.ZipFile(f) as archive:
                require(len(archive.namelist())==len(set(archive.namelist())),'No duplicate ZIP entries')
                for member in selected:
                    meter.reserve('original_member_decompressions')
                    with archive.open(member+'.npy') as payload:value=np.load(payload,allow_pickle=False)
                    meter.reserve('original_member_bytes',value.nbytes)
                    require(value.dtype==np.uint8,'Original selected RGB uint8')
                    if member=='reset_frames':
                        require(value.shape==(3,64,64),'Original reset RGB shape');images=value[None];codes=raw_code_maps[(rid,'NATURAL')][:1];time_ids=[0];label='NATURAL'
                    elif member=='nat__frames':
                        require(value.shape==(s['natural_steps'],3,64,64),'Original natural RGB shape');images=value;codes=raw_code_maps[(rid,'NATURAL')][1:];time_ids=range(1,len(images)+1);label='NATURAL'
                    else:
                        words=member.split('__');parent=int(words[0][1:]);arm=words[1]
                        require(value.shape==(32,3,64,64),'Original branch32 RGB shape')
                        images=value;codes=raw_code_maps[(rid,parent,arm)];time_ids=range(1,33);label=f'p{parent}:{arm}'
                    for image,z,h in zip(images,codes,time_ids):
                        meter.check() if source_frames%256==0 else None
                        frame=frame_sha(image)
                        if label=='NATURAL':
                            want=natural_expect.get((rid,h))
                            if want is not None:require(frame==want,'Cached past matches original diagnostic natural target')
                        else:
                            want=paired_expect.get((rid,parent,arm,h))
                            if want is not None:require(frame==want,'Cached first16 matches original branch target')
                        diagnostic_rows.append(dict(owner_id=f'{rid}:{label}:{h}',family_id=s['family_id'],frame_sha256=frame,token_sha256=token_sha(z)))
                        source_frames+=1
            f.seek(0);meter.reserve('original_hash_passes');require(hashlib.file_digest(f,'sha256').hexdigest()==s['arrays']['sha256'],'Original source unchanged after audit')
        source_receipts.append(dict(root_id=rid,original_role=s['role'],prospective_role='B_TRAIN_REPAIR_DIAG_ONLY',members=selected,target_frames=source_frames))
    require(len(diagnostic_rows)==18474,'Complete diagnostic natural/reset/branch target streams')
    output(STUDY/'DIAG_TARGET_HASH_CERTIFICATE.json',dict(rows=diagnostic_rows,original_source_opens=len(source_receipts),
        source_receipts=source_receipts,numeric_DIAG_payload_returned_to_trainer=False,
        purpose='One bounded exact target overlap audit;not a second dynamic source campaign'))
    stripped=[{k:r[k] for k in ('owner_id','root_id','family_id','parent_id','parent','stream','arm','step','frame_sha256','token_sha256','native_sha','native_ref')} for r in fit]
    selected=select_fit_targets(stripped,diagnostic_rows);keep={r['owner_id'] for r in selected['fit_rows']}
    groups=defaultdict(list)
    for r in fit:
        if r['owner_id'] in keep:groups[(r['frame_sha256'],r['token_sha256'],r['native_sha'])].append(r)
    frames=[];payload={k:[] for k in ('native','real','codes','old_decoded','old_decoded_index','masks','centers')};owner_index={}
    for (frame,code,native_hash),owners in sorted(groups.items()):
        first=sorted(owners,key=lambda r:r['owner_id'])[0];i=len(frames)
        masks=[reconstruction_masks(r['native']) for r in owners]
        merged={name:np.logical_or.reduce([m[name] for m in masks]) for name in ('ball','player','opponent')}
        merged['background']=~(merged['ball']|merged['player']|merged['opponent'])
        positions=[r['native_ref']['center'] for r in owners if r['native_ref']['center'] is not None]
        unique_positions={tuple(c) for c in positions}
        center=list(next(iter(unique_positions))) if len(unique_positions)==1 else [-1.,-1.]
        old_sources=sorted([r for r in owners if r['old_decoded'] is not None],key=lambda r:r['owner_id'])
        old_index=len(payload['old_decoded']) if old_sources else -1
        if old_sources:payload['old_decoded'].append(old_sources[0]['old_decoded'])
        info=dict(index=i,frame_sha256=frame,token_sha256=first['token_sha256'],owners=[{k:r[k] for k in ('owner_id','root_id','family_id','parent_id','parent','stream','arm','step','native_ref')} for r in owners],
                  native_sha=native_hash,
                  unique_native_positions=len(unique_positions),probe_position_valid=len(unique_positions)==1 and all(r['native_ref']['status']=='VISIBLE' for r in owners),
                  old_decoded_owner=old_sources[0]['owner_id'] if old_sources else None,old_decoded_index=old_index)
        frames.append(info)
        for r in owners:owner_index[r['owner_id']]=i
        for k in ('native','real','codes'):payload[k].append(first[k])
        payload['old_decoded_index'].append(np.asarray(old_index,np.int64))
        payload['masks'].append(np.stack([merged[k] for k in ('ball','player','opponent','background')]))
        payload['centers'].append(np.asarray(center,np.float64))
    pairs={'positive':{},'negative':{}};excluded_pairs=[]
    for item in cal_pairs:
        r=item['row'];a=item['left_owner'];b=item['right_owner']
        if a not in owner_index or b not in owner_index:
            excluded_pairs.append(dict(root_id=r['root_id'],parent=r['parent'],pair=r['pair'],h=r['h'],reason='FIT_TARGET_OVERLAP_REMOVED_COHERENTLY'));continue
        if not r['tail_equal']:continue
        kind='positive' if r['source_label']=='E1_PRE_SCORE' and r['source64_ball_contrast']>0 else 'negative' if r['source_label']=='NO_BALL_EFFECT' and r['source64_ball_contrast']==0 else None
        if kind is None:continue
        a,b=owner_index[a],owner_index[b];unit=digest([a,b,r['ball_roi_flat_indices']])
        target_id=digest([frames[a]['frame_sha256'],frames[b]['frame_sha256'],r['ball_roi_flat_indices']])
        entry=pairs[kind].setdefault(unit,dict(unit_id=unit,target_id=target_id,left=a,right=b,mask_flat=r['ball_roi_flat_indices'],owners=[]))
        entry['owners'].append(dict(family_id=r['family_id'],parent_id=f'{r["root_id"]}:p{r["parent"]}',root_id=r['root_id'],parent=r['parent'],pair=r['pair'],h=r['h'],anchor=r['anchor'],target_id=target_id))
    pairs={k:[v for _,v in sorted(vs.items())] for k,vs in pairs.items()}
    if frames:
        with (STUDY/'FIT_DATA.npz').open('xb') as f:np.savez_compressed(f,**{k:np.stack(v) if v else np.empty((0,3,64,64),np.float32) for k,v in payload.items()})
    else:
        with (STUDY/'FIT_DATA.npz').open('xb') as f:np.savez_compressed(f,real=np.empty((0,3,64,64),np.uint8))
    # Correct old D1 past only. No encoder/decoder forward, future-label shortcut
    # or candidate is involved. Original full future M1 registry stays unchanged.
    full_context=analyze_saved_contexts(contexts,arrays,FIT_FAMILIES,check=meter.check)
    output(STUDY/'FULLCOURT_BASELINE_CONTEXT.json',full_context)
    fit_family={r['family_id'] for r in selected['fit_rows']}
    strata={kind:sorted({o['family_id'] for r in rows for o in r['owners']}) for kind,rows in pairs.items()}
    reasons=[]
    if fit_family!=set(FIT_FAMILIES):reasons.append('FIT_FAMILY_EMPTY_AFTER_EXACT_OVERLAP_AUDIT')
    for kind in ('positive','negative'):
        if set(strata[kind])!=set(FIT_FAMILIES):reasons.append(kind.upper()+'_PREVIOUSLY_SUPPORTED_FAMILY_STRATUM_EMPTY')
    for region,name in enumerate(('ball','player','opponent','background')):
        supported={o['family_id'] for i,r in enumerate(frames) if payload['masks'][i][region].any() for o in r['owners']}
        if supported!=set(FIT_FAMILIES):reasons.append('EMPTY_REQUIRED_RECONSTRUCTION_'+name)
    for family in FIT_FAMILIES:
        for stream,minimum in (('NATURAL',3),('BRANCH',1)):
            eligible=[i for i,r in enumerate(frames) if any(o['family_id']==family and (o['stream'] in ('NATURAL_EPISODE','PAST_NATURAL'))==(stream=='NATURAL') for o in r['owners'])]
            if len({frames[i]['frame_sha256'] for i in eligible})<minimum:reasons.append(f'{family}_{stream}_SAMPLER_UNDERPOWERED')
            if not any(all(payload['masks'][i][k].any() for k in range(4)) for i in eligible):reasons.append(f'{family}_{stream}_COMPLETE_SOURCE_MASK_ANCHOR_MISSING')
    if not full_context['source64_detector_calibration']['reliable']:reasons.append('SOURCE_CALIBRATION_DETECTOR_UNQUALIFIED')
    if not payload['old_decoded']:reasons.append('NO_CLEAN_CACHED_D1_PARITY_TARGET')
    support=dict(status='FIT_ROUTE_DEFENSIBLE_WITH_EXPLICIT_UNCERTAINTY' if not reasons else 'PREFLIGHT_FIT_OR_SOURCE_INSUFFICIENT',
        stop_reasons=reasons,fit_occurrences_before=3396,max_unique_RGB_targets_before_exact_dedup=3341,
        unique_fit_targets=len({r['frame_sha256'] for r in frames}),unique_fit_units=len(frames),
        unique_decoder_inputs=len({r['token_sha256'] for r in frames}),kept_fit_occurrences=len(keep),
        excluded_exact_overlap_occurrences=len(selected['excluded_fit_exact_targets']),
        fitting_families=sorted(fit_family),pair_family_support=strata,positive_pair_units=len(pairs['positive']),negative_pair_units=len(pairs['negative']),
        required_positive_parents=sorted({o['parent_id'] for r in pairs['positive'] for o in r['owners']}),
        source_calibration=full_context['source64_detector_calibration'],
        uncertainty='LimitedCAL families/events;weak linear readout never proves information absence;no DIAG tuning or automatic second repair',
        fit_cache=fp(STUDY/'FIT_DATA.npz'))
    support['quality_baseline_and_margins']=quality_baseline(frames,payload) if frames else {}
    output(STUDY/'FIT_OWNERS.json',dict(frames=frames,pairs=pairs,source_fit_occurrences=stripped,kept_owner_ids=sorted(keep),
        excluded_pairs=excluded_pairs,readout_holdout_parents=p['readout_holdout_parents'],
        region_overlap_policy='Explicit source object overlap weights;full remaining image background',
        no_DIAG_targets_or_labels=True))
    output(STUDY/'FIT_SUPPORT.json',support)
    output(STUDY/'AUDIT_RESULT.json',dict(status='AUDIT_COMPLETE',counts=dict(meter.counts),peak_memory=meter.peak,
        source_receipts=source_receipts,diagnostic_target_occurrences=len(diagnostic_rows),
        additional_CAL_natural_receipts=cal_source_receipts,
        fit_ownership=support,cross_role_equal_tokens_unequal_targets=selected['cross_role_equal_tokens_unequal_targets'],
        exact_DIAG_registry_unchanged=True,occupancy_CAL=occupancy(fit),finite_alias_bounds_CAL=alias_bounds(fit),
        occupancy_clean_FIT=occupancy([r for r in fit if r['owner_id'] in keep]),
        finite_alias_bounds_clean_FIT=alias_bounds([r for r in fit if r['owner_id'] in keep]),
        CAL_changed_cell_patterns_and_paddle_controls=cell_patterns(cal_pairs,by_owner),
        fullcourt_context=fp(STUDY/'FULLCOURT_BASELINE_CONTEXT.json'),original_DIAG_native_members_not_read=True,
        native_hash_scope='Native in sealed past/first16 exports plus the two authorized CAL natural streams;uncached DIAG native not needed for RGB-target equality',
        model_forwards=0,optimizer_updates=0,reserved_DEV_FINAL_access=0))

"""Lawful source-owned FIT inventory; no model, detector fit or token cache."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
from . import runtime as c

EXB=c.ROOT/'.cache/quality_recovery/exploratory_20261125_pregrant_v101/EX_B_PROTOCOL.json'
C0=c.ROOT/'configs/quality_recovery/c0_20261127_main_pregrant/PROTOCOL.json'
INDEX=c.ROOT/'.cache/quality_recovery/r1s_closed56_exploratory_video_learning_20261125_r1/exb_data_codec01/EXPLORATORY_MODEL_DATA_INDEX.json'
FIELDS=('actions','rewards','terminated','truncated')


def frame_keys(row, parents):
    rid=row['root_id'];start=int(row['start'])
    if row['stream']=='NATURAL':return [(rid,'NATURAL',None,None,start+j) for j in range(21)]
    p=parents[rid,int(row['parent'])];out=[]
    for j in range(21):
        h=start+j
        out.append((rid,'NATURAL',None,None,p['elapsed']+h) if h<=0 else (rid,'BRANCH',int(row['parent']),row['arm'],h))
    return out


def run_inventory(p,meter,directory):
    meta=c.read(EXB);base=c.read(C0);index=c.read(INDEX)
    sources=meta['sources'];rows=index['rows'];parents={(x['root_id'],x['parent']):x for x in base['parents']}
    c.require(len(sources)==13 and len(rows)==19246, 'Fixed B source/window membership')
    allow={x['root_id']:x for x in p['sources']}
    c.require(set(allow)=={x['root_id'] for x in sources},'No source additions')
    c.require(meter.prior['source_SHA256_passes']+26<=meter.caps['source_SHA256_passes'], 'Full identity-preserving inventory must fit exact remaining SHA cap before source IO')
    c.io_guard([EXB,C0,INDEX,c.ROOT/base['source_evaluation_path']]+[c.ROOT/s['arrays']['path'] for s in sources])
    import numpy as np
    import cv2
    from ..r1s.subset_reader import load_root
    from ..exploratory.fullcourt_repair_geometry import native_reference,reconstruction_masks
    from ..exploratory.c0_contracts import native_valid,owners
    cv2.setNumThreads(1)
    requested=set()
    for row in rows:
        if row['sampling_probability_rational']=='0':continue
        for owner in owners(row):requested.update(frame_keys(owner,parents))
    capacity=len(requested)
    out=c.STUDY/('source_r2' if meter.prior['source_SHA256_passes'] else 'source');out.mkdir()
    rgb=np.lib.format.open_memmap(out/'FIT_RGB.npy',mode='w+',dtype=np.uint8,shape=(capacity,3,64,64))
    packed=np.lib.format.open_memmap(out/'FIT_BALL_MASK_PACKED.npy',mode='w+',dtype=np.uint8,shape=(capacity,512))
    evaluation_masks=np.lib.format.open_memmap(out/'EVAL_OBJECT_MASKS_PACKED.npy',mode='w+',dtype=np.uint8,shape=(capacity,3,512))
    records=[];keymap={};streams={};hashes=Counter();support=Counter();groups=defaultdict(Counter);profile=[];source_receipts=[]
    for source in sources:
        root_begin=len(records)
        rid=source['root_id'];admit=allow[rid]
        c.require(source['arrays']['sha256']==admit['recorded_identity']['sha256'],'Exact source identity')
        wanted=admit['allowed_members']
        values=load_root(source,'stage01',meter,allowed_base=c.ROOT/'.cache/quality_recovery',wanted=wanted)
        family=admit['family_id']
        tapes=[('NATURAL',None,None,np.concatenate([values['reset_native_rgb'][None],values['nat__native_rgb']]),np.concatenate([values['reset_frames'][None],values['nat__frames']]),{f:values['nat__'+f] for f in FIELDS})]
        for parent in source['parents']:
            for arm in ('UP','DOWN','NOOP'):
                prefix=f"p{parent['number']}__{arm}__r0__"
                labels={f:values[prefix+f] for f in FIELDS}
                c.require(labels['actions'].tolist()==parents[rid,parent['number']]['arm_actions'][arm][:len(labels['actions'])],'Actual six-action tape')
                tapes.append(('BRANCH',parent['number'],arm,values[prefix+'native_rgb'],values[prefix+'frames'],labels))
        reserved=sum(1 for stream,parent,arm,natives,images,labels in tapes for j in range(len(images)) if (rid,stream,parent,arm,j if stream=='NATURAL' else j+1) in requested)
        meter.reserve('existing_source_projection_frame_calls',reserved)
        for stream,parent,arm,natives,images,labels in tapes:
            c.require(all(np.isfinite(v).all() for v in labels.values()),'Finite source labels')
            c.require(np.isin(labels['actions'],range(6)).all(),'Actual native action vocabulary six')
            valid=[];ended=False
            for term,trunc in zip(labels['terminated'],labels['truncated']):
                valid.append(not ended);ended=ended or bool(term) or bool(trunc)
            sid='|'.join(map(str,(rid,stream,parent,arm)))
            streams[sid]=dict(root_id=rid,stream=stream,parent=parent,arm=arm,labels={f:v.tolist() for f,v in labels.items()},valid=valid)
            for j,(native,image) in enumerate(zip(natives,images)):
                h=j if stream=='NATURAL' else j+1;key=(rid,stream,parent,arm,h)
                if key not in requested:continue
                is_valid=(j==0 or valid[j-1]) if stream=='NATURAL' else valid[j]
                if not is_valid:
                    support['INVALID_POST_TERMINAL']+=1;continue
                c.require(np.array_equal(cv2.resize(native,(64,64),interpolation=cv2.INTER_AREA).transpose(2,0,1),image),'Original INTER_AREA RGB64 convention')
                ref=native_reference(native);masks=reconstruction_masks(native)
                visible=ref['status']=='VISIBLE' and bool(masks['ball'].any())
                status='VISIBLE' if visible else 'KNOWN_ABSENT_RGB' if ref['status']=='NO_VISIBLE_NATIVE_BALL' else 'UNKNOWN'
                mask=cv2.dilate(masks['ball'].astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool) if visible else np.zeros((64,64),bool)
                i=len(records);rgb[i]=image;packed[i]=np.packbits(mask.reshape(-1));keymap[key]=i
                evaluation_masks[i]=np.stack([np.packbits(masks[k].reshape(-1)) for k in ('ball','player','opponent')])
                rh=hashlib.sha256(image.tobytes()).hexdigest();hashes[rh]+=1
                cell_mask=mask.reshape(8,8,8,8).any(axis=(1,3)) if visible else np.zeros((8,8),bool)
                rec=dict(index=i,key=list(key),root_id=rid,family_id=family,stream=stream,parent=parent,arm=arm,time=h,status=status,
                         rgb_sha256=rh,ball_pixels=int(masks['ball'].sum()) if visible else 0,dilated_pixels=int(mask.sum()),
                         ball_cells=np.flatnonzero(cell_mask).tolist(),training_paddle_overlap=int((mask&(masks['player']|masks['opponent'])).sum()))
                records.append(rec);support[status]+=1;groups[(family,stream,parent)][status]+=1
                if i%64==0:meter.check()
        source_receipts.append(dict(root_id=rid,identity=source['arrays'],status='BEFORE_AND_AFTER_HASH_VERIFIED',selected_members=len(wanted)))
        c.output(out/f'ROOT_CHECKPOINT_{len(source_receipts):02d}.json',dict(source=source_receipts[-1],records=records[root_begin:],streams={k:v for k,v in streams.items() if v['root_id']==rid}))
        del tapes,values
        rgb.flush();packed.flush();evaluation_masks.flush();meter.check()
    first_rid=rows[0]['root_id']
    profile=[keymap[(first_rid,'NATURAL',None,None,i)] for i in range(24)]
    profile += [i for i in np.linspace(24,len(records)-1,80,dtype=np.int64).tolist() if i not in profile][:40]
    c.require(len(set(profile))==64,'Exactly64 distinct actual profile RGB owners')
    meter.reserve('distinct_real_profile_RGB_frames',64)
    c.output(out/'FIT_OWNERS.json',dict(capacity=capacity,count=len(records),rows=records,unused_tail_not_eligible=capacity-len(records)))
    c.output(out/'SOURCE_STREAMS.json',dict(streams=streams,parents=base['parents']))
    np.savez(out/'PROFILE_64.npz',rgb=np.array(rgb[profile]),mask=np.unpackbits(np.array(packed[profile]),axis=1).reshape(64,64,64),indices=np.asarray(profile,np.int64))
    # Validate every canonical positive-mass window and its duplicate owners;
    # future production loader resolves the same ownership, never RGB hashes.
    lawful=[];rejected=[]
    for i,row in enumerate(rows):
        if row['sampling_probability_rational']=='0':continue
        keys=frame_keys(row,parents)
        if all(k in keymap for k in keys):lawful.append(i)
        else:rejected.append(i)
    c.require(not rejected,'No positive-mass source window loses genuine21/20 support')
    # Preserve exact registered event times; both arms must have lawful nonzero
    # row mass, valid final16 target ownership, pre-score support and actions.
    rowmap={(o['root_id'],o['parent'],o['arm'],o['start']):i for i,r in enumerate(rows) if r['sampling_probability_rational']!='0' for o in owners(r) if o['stream']=='BRANCH'}
    units=[]
    for case in base['case_definitions']:
        arm_names=case['pair'].split('_vs_');rid=case['root_id'];parent=case['parent'];h=case['h']
        ids=[rowmap.get((rid,parent,a,-4)) for a in arm_names]
        c.require(all(x is not None for x in ids),'Both event arms have lawful common-prefix window')
        target_index=h+4;transition=target_index-1
        c.require(4<=transition<20 and (case['score_boundary'] is None or h<case['score_boundary']),'Registered event remains final16/pre-score')
        for arm in arm_names:
            sid='|'.join(map(str,(rid,'BRANCH',parent,arm)))
            c.require(streams[sid]['valid'][h-1],'Both registered targets valid')
        units.append(dict(case=case,rows=ids,transition=transition,target_observation=target_index,
                          kind='positive' if case['anchor'] else 'null',same_past5=True))
    c.require(sum(u['kind']=='positive' for u in units)==31 and sum(u['kind']=='null' for u in units)==8,'Fixed31positive8null registry')
    source_registry=c.read(c.ROOT/base['source_evaluation_path'])
    registered={(r['root_id'],r['parent'],r['pair'],r['h']):r for r in source_registry['rows']}
    for unit in units:
        r=unit['case'];a,b=r['pair'].split('_vs_');ia=keymap[r['root_id'],'BRANCH',r['parent'],a,r['h']];ib=keymap[r['root_id'],'BRANCH',r['parent'],b,r['h']]
        ma=np.unpackbits(np.array(evaluation_masks[ia]),axis=-1).reshape(3,64,64).astype(bool)
        mb=np.unpackbits(np.array(evaluation_masks[ib]),axis=-1).reshape(3,64,64).astype(bool)
        clean=(ma[0]|mb[0]) & ~(ma[1]|ma[2]|mb[1]|mb[2])
        old=registered[r['root_id'],r['parent'],r['pair'],r['h']]
        c.require(np.flatnonzero(clean).tolist()==old['prospective_source_ball_union_without_source_paddles'],'Original fixed evaluation mask unchanged')
        unit['evaluation_source_ball_indices']=np.flatnonzero(clean).tolist()
    c.output(out/'EVENT_UNITS.json',dict(units=units,source_registry_identity=c.fp(c.ROOT/base['source_evaluation_path'])))
    receipt=dict(status='SOURCE_SUPPORT_MEASURED_OWNER_ACCEPTANCE_PENDING',eligible_unique_frames=len(records),canonical_requested=capacity,
                 source_status_counts=dict(support),group_rows=[dict(family_id=k[0],stream=k[1],parent=k[2],counts=dict(v)) for k,v in sorted(groups.items(),key=lambda x:str(x[0]))],
                 unique_RGB_hashes=len(hashes),identical_RGB_owner_multiplicities=dict(Counter(hashes.values())),
                 owner_identity_not_pixel_hash=True,meaningful_source_visible_support=support['VISIBLE']>0,
                 canonical_windows=len(rows),positive_mass_windows=len(lawful),lawful_event_units=len(units),profile_indices=profile,
                 sources=source_receipts,mask_policy='Fixed native RGB qualification; existing projected support; one RGB pixel dilation; unknown never absent; no eval mask change',
                 source_absence_is_RGB_visible_only=True,retained_updates=0,token_cache_created=False)
    c.output(out/'SOURCE_SUPPORT.json',receipt)
    c.output(c.STUDY/'SOURCE_ACTIVE.json',dict(path=out.relative_to(c.STUDY).as_posix(),support=c.fp(out/'SOURCE_SUPPORT.json')))
    c.output(directory/'STAGE_DECISION.json',dict(status='INVENTORY_COMPLETE',support=c.fp(out/'SOURCE_SUPPORT.json')))


class Data:
    """Production RGB/label loader; D2 tokens are a separately gated future cache."""
    def __init__(self,path=None):
        import numpy as np
        self.path=Path(path or c.STUDY/c.read(c.STUDY/'SOURCE_ACTIVE.json')['path']);info=c.read(self.path/'FIT_OWNERS.json')
        self.records=info['rows'];self.count=info['count'];self.keymap={tuple(r['key']):r['index'] for r in self.records}
        meta=c.read(self.path/'SOURCE_STREAMS.json');self.streams=meta['streams'];self.parents={(r['root_id'],r['parent']):r for r in meta['parents']}
        self.rgb=np.load(self.path/'FIT_RGB.npy',mmap_mode='r');self.packed=np.load(self.path/'FIT_BALL_MASK_PACKED.npy',mmap_mode='r')
        self.evaluation_masks=np.load(self.path/'EVAL_OBJECT_MASKS_PACKED.npy',mmap_mode='r')
    def frames(self,indices):
        import numpy as np
        return dict(rgb=np.array(self.rgb[indices]),ball_mask=np.unpackbits(np.array(self.packed[indices]),axis=-1).reshape(len(indices),64,64),
                    visible=np.asarray([self.records[i]['status']=='VISIBLE' for i in indices],bool))
    def eval_masks(self,index):
        import numpy as np
        original,player,opponent=np.unpackbits(np.array(self.evaluation_masks[index]),axis=-1).reshape(3,64,64).astype(bool)
        return dict(ball_original=original,ball=original & ~(player|opponent),player=player,opponent=opponent,background=~(original|player|opponent))
    def window(self,row,include_rgb=True):
        import numpy as np
        from ..exploratory.c0_contracts import native_valid
        indices=[self.keymap[k] for k in frame_keys(row,self.parents)]
        rid=row['root_id'];start=row['start'];n=self.streams['|'.join(map(str,(rid,'NATURAL',None,None)))]['labels']
        if row['stream']=='NATURAL':labels={f:np.asarray(n[f][start:start+20]) for f in FIELDS}
        else:
            parent=row['parent'];t=self.parents[rid,parent]['elapsed'];offset=start+4
            branch=self.streams['|'.join(map(str,(rid,'BRANCH',parent,row['arm'])))]['labels']
            labels={f:np.asarray((n[f][t-4:t]+branch[f])[offset:offset+20]) for f in FIELDS}
        valid=np.asarray(native_valid(labels['terminated'],labels['truncated']),bool)
        cell=np.zeros((20,64),bool)
        for j,i in enumerate(indices[1:]):cell[j,self.records[i]['ball_cells']]=True
        result=dict(**labels,valid=valid,cell_mask=cell,owner_indices=np.asarray(indices,np.int64))
        if include_rgb:result.update(self.frames(indices))
        return result

"""Independent saved-only checker for the four new TRAIN roots.

Does not import the acquisition, selector, RGB/RAM producer or aggregation.
Shared pinned cold primitives/legacy-format geometry provenance is explicit.
"""
from __future__ import annotations
import ast
from collections import Counter
from itertools import combinations
from .r1_main_runtime import *
from .ps7_cold_primitives import validate_tape,raw_seq,raw_pair,cold_signatures,rgb_objects,raw_interaction_valid
from .r1_main_cold_policy import observed_past,choose,policy

FIELDS=('native_rgb','frames','ram','actions','rewards','terminated','truncated','clock','ALE_frame_number','ALE_episode_frame_number')
def part(v,prefix):return {k:v[prefix+k] for k in FIELDS}
def lines(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x]

def geometry():
    import numpy as np
    import cv2
    space={'np':np,'cv2':cv2,'OBJECTS':('ball','player','opponent')}
    for path,functions,constants in ((ROOT/'pollux/offline.py',{'object_mask'},{'BACKGROUND','COLORS'}),
        (ROOT/'pollux/phase4/metrics.py',{'reference_masks','reference_render'},set())):
        nodes=[]
        for n in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(n,ast.FunctionDef) and n.name in functions:nodes.append(n)
            elif isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets):nodes.append(n)
        require(len(nodes)==len(functions)+len(constants),'Pinned canonical-format definitions')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),space)
    return space['reference_masks']

def verify(check,*,require_visual_review=True):
    import numpy as np
    import cv2
    from PIL import Image
    require(not {name.rsplit('.',1)[-1] for name in sys.modules}&{'r1_main_capture','r1_main_analysis','r1_main_policy','r1_main_features','pq1_e1v2_r2_rgb','pq1_e1v2_r2_ram'},'Cold process acceptance/selection independence')
    capture=read(RUN/'CAPTURE_RESULT.json');primary=read(RUN/'PRIMARY_RESULT.json')
    require(capture['status']=='CAPTURE_COMPLETE' and len(capture['sources'])==4,'Exactly four genuine pilot reset slots')
    receipts={r['key']:r for r in lines(RUN/'GENUINE_STEP_RETURN_RECEIPTS.jsonl')}
    events=lines(RUN/'SELECTION_AND_POLICY_LEDGER.jsonl')
    policies={(r['slot'],r['h']):r for r in events if r['kind']=='NATURAL_POLICY'}
    selections={(r['slot'],r['h']):r for r in events if r['kind']=='PARENT_SELECTION'}
    cases={(r['root_id'],r['parent'],r['pair'],r['h']):r for r in lines(RUN/'PAIR_FRAME_CASES.jsonl')}
    controls=lines(RUN/'CONTROL_INTERVALS.jsonl');sensors=lines(RUN/'SENSOR_CASES.jsonl');windows=lines(RUN/'WINDOW_OWNERSHIP.jsonl')
    sensor_map={(r['root_id'],r['parent'],r['pair'],r['h']):r for r in sensors}
    time_rows=read(RUN/'TIMING_AND_REPEAT_PROOFS.json')['timing']
    timing={(r['root_id'],r['parent'],r['pair']):r for r in time_rows}
    plan=read(FROZEN/'R1_MAIN_STUDY_PREREG.json')
    registration=read(PREP/'EXECUTION_REGISTRATION.json')
    if not require_visual_review:require(registration.get('synthetic_fixture') is True and 'synthetic' in RUN.name.lower(),'Fixture-only no-viewing mode')
    reviewed=read(RUN/'ACTUAL_VISUAL_REVIEW.json') if require_visual_review else {'opened_images':[]}
    opened={r['file']['path']:r for r in reviewed['opened_images']}
    if require_visual_review:
        require(reviewed.get('review_complete') is True and len(opened)==len(primary['pages']),'Actual whole-cohort visual review required')
        require(all(r.get('tool')=='functions.view_image' and r.get('observed_UTC') and r.get('opening_order') for r in opened.values()),'Actual image tool/time/order receipts')
    index=read(ROOT/read(PREP/'EXECUTION_REGISTRATION.json')['old_exposure_index']['path'])
    old={(r['kind'],r['sha256'],r.get('aligned20_action_sha256')) for r in index['rows']}
    oldstates=set(index['states']);geom=geometry();expected_signatures=[];object_windows=[];state_pairs=[]
    total_steps=0;tapes=0;paired=0;cells=0;counts_by_root={};source_values={}
    for source in capture['sources']:
        check();rid=source['root_id'];slot=source['slot'];v=load_npz(source['arrays']);source_values[rid]=source['arrays']
        nat=part(v,'nat__');require(validate_tape(nat),'Cold natural source schema')
        require(not np.any(nat['terminated'][:-1]|nat['truncated'][:-1]),'Cold no natural reset stitching')
        require(np.array_equal(nat['clock'],np.arange(1,len(nat['actions'])+1)),'Cold natural chronological cursor')
        require(source['role']=='TRAIN' and slot in range(4) and source['seed']==2026112300+slot,'Prospective pilot roles/seeds')
        meta=json.loads(v['metadata_utf8'].tobytes())
        require(all(meta[k]==source[k] for k in meta),'Cold root source/metadata identity')
        require(np.array_equal(cv2.resize(v['reset_native_rgb'],(64,64),interpolation=cv2.INTER_AREA).transpose(2,0,1),v['reset_frames']),'True reset64 provenance')
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([source['seed'],20261122,32])))
        require(rng.bit_generator.state==source['policy_rng_initial'],'Cold natural RNG initial state')
        selected={};block=0
        for j in range(len(nat['actions'])):
            check();h=j+1;prior=observed_past(nat,j-1,rid) if j else None
            if h<=8:act=0;prob=1.;draw=None
            elif source['policy']=='CORRELATED_UNIFORM':
                if (h-9)%4==0:draw=float(rng.random());block,prob=policy(None,source['policy'],draw)
                else:draw=None;prob=1.
                act=block
            else:draw=float(rng.random());act,prob=policy(prior,source['policy'],draw)
            row=policies[slot,h]
            require(int(nat['actions'][j])==act==row['action'] and abs(prob-row['conditional_probability'])<1e-15 and row['draw']==draw,'Cold actual past-only policy/RNG probability')
            if nat['terminated'][j] or nat['truncated'][j]:continue
            spec=next((s for s in plan['parent_slots'] if s['search_elapsed'][0]<=h<=s['search_elapsed'][1]),None)
            if spec is None or spec['slot'] in selected:continue
            past=observed_past(nat,j,rid);eligible,pulse,sha=choose(past,spec['wanted']);sel=selections[slot,h]
            require(bool(sel['proxy']['eligible'])==eligible,'Cold earliest past-only parent eligibility')
            if sha is not None and 'history_sha' in sel['proxy']:require(sel['proxy']['history_sha']==sha,'Cold selector observed-history digest')
            if eligible:
                require(sel['proxy']['pulse_length']==pulse,'Cold finite action-tape pulse choice')
                selected[spec['slot']]=(h,pulse)
        require(rng.bit_generator.state==source['policy_rng_final'],'Cold policy RNG final state; no future branch draws')
        require(selected=={p['parent_slot']:(p['elapsed'],p['pulse']) for p in source['parents']},'Cold no source swap/outcome-based parent selection')
        observed_nat=raw_seq(nat);root_counts=Counter();positive_pairs=negative_windows=strict_windows=0
        streams=[('natural',np.concatenate((v['reset_frames'][None],nat['frames'])),nat['actions'],np.concatenate((v['reset_native_rgb'][None],nat['native_rgb'])))]
        source_data=[('natural',nat,source['reset_info'])]
        for p in source['parents']:
            n=p['number'];at=p['elapsed'];state=v[f'p{n}__parent_state'];require(state.dtype==np.uint8 and 0<len(state)<=65536,'Cold saved SystemState schema')
            require(array_sha(state)==p['state_sha'] and np.array_equal(state,v[f'p{n}__resume_state']),'Cold snapshot/resumed natural state')
            state_pairs.append((rid,p['parent_id'],array_sha(state)))
            require(array_sha(nat['native_rgb'][at-5:at])==p['prefix5_sha'] and nat['actions'][at-4:at].tolist()==p['past4_actions'],'Cold exact common5+4 history')
            data={};obs={}
            for arm,action in (('UP',2),('DOWN',3),('NOOP',0)):
                for repeat in (0,1):
                    prefix=f'p{n}__{arm}__r{repeat}__';t=part(v,prefix);require(validate_tape(t),'Cold complete typed branch source')
                    length=len(t['actions']);require(0<length<=32 and t['actions'].tolist()==([action]*p['pulse']+[0]*(32-p['pulse']))[:length],'Cold actual variable pulse/common tail')
                    require(not np.any(t['terminated'][:-1]|t['truncated'][:-1]) and (length==32 or t['terminated'][-1] or t['truncated'][-1]),'Cold no padded or stitched branch')
                    receipt=next(z for z in p['tapes'] if z['arm']==arm and z['repeat']==repeat)
                    require(receipt['steps']==length and receipt['actions_sha']==array_sha(t['actions']) and receipt['end_sha']==array_sha(v[prefix+'end_state']),'Cold actual tape proof identity/counters')
                    require(np.array_equal(v[prefix+'start_state'],state) and np.array_equal(t['clock'],np.arange(at+1,at+length+1)),'Cold branch fullstate/wrapper start')
                    if repeat:
                        require(all(np.array_equal(t[k],data[arm][k]) for k in FIELDS),'Cold all intermediate repeat pixels/RAM/flags/actions')
                        require(np.array_equal(v[prefix+'end_state'],v[f'p{n}__{arm}__r0__end_state']),'Cold repeat endstate')
                    else:data[arm]=t
                    source_data.append((f'p{n}:{arm}:r{repeat}',t,{'frame_number':int(nat['ALE_frame_number'][at-1]),'episode_frame_number':int(nat['ALE_episode_frame_number'][at-1])}))
                    tapes+=1
                obs[arm]=raw_seq(data[arm])
                streams.append((f'p{n}:{arm}',np.concatenate((nat['frames'][at-1:at],data[arm]['frames'])),data[arm]['actions'],np.concatenate((nat['native_rgb'][at-1:at],data[arm]['native_rgb']))))
            for left,right in (('UP','DOWN'),('UP','NOOP'),('DOWN','NOOP')):
                pair=left+'_vs_'+right;labels,negative,bound=raw_pair(obs[left],obs[right],observed_nat[at-5:at]);first=None
                actual_controls=[r for r in controls if r['root_id']==rid and r['parent']==n and r['pair']==pair]
                require(all(tuple(r['interval']) in set(map(tuple,negative[r['kind']])) for r in actual_controls),'Cold supported strict versus paddle-negative intervals')
                negative_windows+=sum(r['kind']=='PADDLE_ONLY_BALL_NEGATIVE' for r in actual_controls);strict_windows+=sum(r['kind']=='STRICT_NO_EFFECT' for r in actual_controls)
                reward_left=reward_right=0.
                for j,label in enumerate(labels):
                    row=cases[rid,n,pair,j+1];paired+=1
                    require(row['joint_label']==label or row['joint_label']=='UNKNOWN_A_B_DISAGREEMENT','Cold independently reconstructed ball/phase label')
                    require(row['first_boundary_either']==bound,'Cold earliest boundary in either arm')
                    root_counts[row['joint_label']]+=1
                    if row['joint_label']=='E1_PRE_SCORE':first=first or j+1
                    reward_left+=float(data[left]['rewards'][j]);reward_right+=float(data[right]['rewards'][j])
                    require(row['E0_difference']==(reward_left!=reward_right or obs[left][j]['score']!=obs[right][j]['score']),'Cold E0 not a ball-effect shortcut')
                    key=(rid,n,pair,j+1)
                    if key in sensor_map:
                        case=sensor_map[key];mask=np.zeros((210,160),np.float32)
                        for arm in (left,right):
                            box=obs[arm][j]['ball'];require(box is not None,'Cold real qualified sensor ball');mask[box[1]:box[3],box[0]:box[2]]=1
                        smallmask=cv2.resize(mask,(64,64),interpolation=cv2.INTER_AREA)>0
                        full=np.abs(data[left]['native_rgb'][j].astype(np.int16)-data[right]['native_rgb'][j].astype(np.int16))
                        small=np.abs(data[left]['frames'][j].astype(np.int16)-data[right]['frames'][j].astype(np.int16)).transpose(1,2,0)
                        measured={'native_ROI_max_abs':int(full[mask>0].max()),'native_ROI_sum_abs':int(full[mask>0].sum()),
                            'processed64_ROI_max_abs':int(small[smallmask].max()),'processed64_ROI_sum_abs':int(small[smallmask].sum())}
                        require(all(case[k]==v0 for k,v0 in measured.items()),'Cold measured native64 contrast')
                        region=cv2.dilate(smallmask.astype(np.uint8),np.ones((3,3),np.uint8))>0;contaminated=False
                        for arm in (left,right):
                            for object_name in ('player','opponent'):
                                box=obs[arm][j][object_name]
                                if box is not None:
                                    obj=np.zeros((210,160),np.float32);obj[box[1]:box[3],box[0]:box[2]]=1
                                    contaminated|=bool(np.any((cv2.resize(obj,(64,64),interpolation=cv2.INTER_AREA)>0)&region))
                        status='AMBIGUOUS_OTHER_OBJECT' if contaminated else 'NATIVE_BALL_EFFECT_VISIBLE_64' if measured['processed64_ROI_max_abs'] else 'ZERO_64_CONTRAST'
                        require(case['status']==status and case['other_object_in_registered_one64_pixel_neighborhood']==contaminated,'Cold positive specificity versus neighboring paddle')
                positive_pairs+=first is not None
                category='UNKNOWN' if first is None else next(name for limit,name in ((4,'1-4'),(8,'5-8'),(16,'9-16'),(20,'17-20'),(32,'21-32')) if first<=limit)
                if first is None and len(labels)==32 and bound==33 and all(cases[rid,n,pair,h]['joint_label']=='NO_BALL_EFFECT' for h in range(1,33)):category='>32/RIGHT_CENSORED'
                require(timing[rid,n,pair]['first_pre_score_h']==first and timing[rid,n,pair]['bucket']==category and timing[rid,n,pair]['first_boundary_either']==bound,'Cold first-effect timing strata')
                for w in [r for r in windows if r['root_id']==rid and r['parent']==n and r['pair']==pair]:
                    require(w['event_h']==first,'Cold window event target ownership')
                    offset=w['start']+4
                    left_whole=np.concatenate((nat['frames'][at-5:at],data[left]['frames']));right_whole=np.concatenate((nat['frames'][at-5:at],data[right]['frames']))
                    al=np.concatenate((nat['actions'][at-4:at],data[left]['actions']));ar=np.concatenate((nat['actions'][at-4:at],data[right]['actions']))
                    require(w['left_context_sha']==array_sha(left_whole[offset:offset+5]) and w['right_context_sha']==array_sha(right_whole[offset:offset+5]),'Cold conditioning window pixels')
                    require(w['left_future_sha']==array_sha(left_whole[offset+5:offset+21]) and w['right_future_sha']==array_sha(right_whole[offset+5:offset+21]),'Cold actual targets')
                    require(w['left_actions_sha']==array_sha(al[offset:offset+20]) and w['right_actions_sha']==array_sha(ar[offset:offset+20]),'Cold action ownership')
                    equal=np.array_equal(left_whole[offset:offset+5],right_whole[offset:offset+5]);require(w['equal_observed_history']==bool(equal),'Cold common versus divergent prefix')
                    target=first is not None and w['start']+5<=first<=w['start']+20 and first<bound and bool(equal)
                    retained=any(w['start']<a<=w['start']+20 for a in range(1,p['pulse']+1))
                    require(w['direct_16_target_eligibility']==bool(target and retained),'Cold direct16 target, not late source-only event')
            root_primary=next(r for r in primary['roots'] if r['root_id']==rid)
            for report in [e for e in root_primary['E2_descriptive_candidates'] if e['parent']==n]:
                for event in report['A']+report['B']:require(raw_interaction_valid(obs[report['arm']],observed_nat[at-1],event),'Cold descriptive E2 interval, not internal contact truth')
            for page in [x for x in primary['pages'] if x['root_id']==rid]:
                require(record(ROOT/page['file']['path'])==page['file'],'Unchanged original gallery')
        for label,t,initial in source_data:
            frame=int(initial['frame_number']);episode=int(initial['episode_frame_number'])
            for j,image in enumerate(t['native_rgb']):
                check();key=f'r{slot:02d}:{label}:h{j+1}';r=receipts[key];total_steps+=1
                require(r['RGB_sha256']==array_sha(image) and r['RAM_sha256']==array_sha(t['ram'][j]),'Cold true returned RGB/RAM payload')
                require(np.array_equal(cv2.resize(image,(64,64),interpolation=cv2.INTER_AREA).transpose(2,0,1),t['frames'][j]),'Cold exact INTER_AREA source64')
                require(r['action']==int(t['actions'][j]) and r['reward']==float(t['rewards'][j]) and r['clock']==int(t['clock'][j]),'Cold real source action/reward/clock')
                require(r['terminated']==bool(t['terminated'][j]) and r['truncated']==bool(t['truncated'][j]),'Cold true episode boundaries')
                df=int(t['ALE_frame_number'][j])-frame;de=int(t['ALE_episode_frame_number'][j])-episode
                require(df==de and (df==4 or (t['terminated'][j] or t['truncated'][j]) and 0<=df<=4),'Cold four-native-frame alignment')
                frame=int(t['ALE_frame_number'][j]);episode=int(t['ALE_episode_frame_number'][j])
        original=next(r for r in primary['roots'] if r['root_id']==rid)
        require(dict(root_counts)==original['joint_classes'] and positive_pairs==original['positive_parent_pairs'] and negative_windows==original['paddle_negative_windows'] and strict_windows==original['strict_windows'],'Cold all root summary counters')
        counts_by_root[rid]={'classes':dict(root_counts),'positive_parent_pairs':positive_pairs,'paddle_negative_windows':negative_windows,'strict_windows':strict_windows}
        for name,frames,actions,native in streams:
            check();sig=cold_signatures(frames,actions,native,name,rid,geom)
            for kind,sha,root,label,t in sig:expected_signatures.append((kind,sha,root,label,t,array_sha(actions[t:t+20])))
            boxes=[rgb_objects(im) for im in native]
            for t in {r[4] for r in sig if r[0]=='objects'}:
                coordinates=np.asarray([[z for ob in ('ball','player','opponent') for z in (box[ob] if box[ob] is not None else [-999]*4)] for box in boxes[t:t+21]],np.int16)
                object_windows.append((rid,array_sha(actions[t:t+20]),coordinates))
        for page in [x for x in primary['pages'] if x['root_id']==rid]:
            check()
            if require_visual_review:require(page['file']['path'] in opened and opened[page['file']['path']]['file']==page['file'],'Actual image review receipt')
            with Image.open(ROOT/page['file']['path']) as im:canvas=np.asarray(im.convert('RGB'))
            for cell in page['cells']:
                prefix='nat__' if cell['parent'] is None else f'p{cell["parent"]}__{cell["arm"]}__r0__'
                expected=v[prefix+'native_rgb'][cell['h']-1];x,y=cell['x'],cell['y']
                require(np.array_equal(canvas[y:y+210,x:x+160],expected),'Cold reviewed native image cell, no altered pixels');cells+=1
    require(total_steps==len(receipts) and paired==len(cases),'Cold all source-step/pair-frame denominators')
    exposure=read(RUN/'EXPOSURE_RESULTS.json')
    actual={(r['kind'],r['sha256'],r['root_id'],r['source'],r['t'],r['aligned20_actions_sha256']) for r in exposure['signatures']}
    require(actual==set(expected_signatures),'Cold raw canonical finite-exposure signatures')
    members={r['root_id']:{r['root_id']} for r in primary['roots']};old_matched=set();seen={};seen_state={}
    def union(a,b):
        group=members[a]|members[b]
        for r in group:members[r]=group
    for rid,pid,state in state_pairs:
        if state in oldstates:old_matched.add(rid)
        if state in seen_state:union(rid,seen_state[state])
        else:seen_state[state]=rid
    for kind,sha,rid,name,t,action in expected_signatures:
        key=kind,sha,action
        if key in old:old_matched.add(rid)
        if key in seen:union(rid,seen[key])
        else:seen[key]=rid
    grouped={};near=set()
    for rid,action,coords in object_windows:grouped.setdefault(action,[]).append((rid,coords))
    near_comparisons=0
    for group in grouped.values():
        check()
        for (a,ca),(b,cb) in combinations(group,2):
            pair=tuple(sorted((a,b)))
            if a==b or pair in near:continue
            near_comparisons+=1
            if near_comparisons%256==0:check()
            if np.all(np.abs(ca-cb)<=1):near.add(pair);union(a,b)
    for f in exposure['families']:
        require(set(f['members'])==members[f['root_id']],'Cold new-family transitive equivalence')
        require(f['old_exact_aligned_or_state_match']==bool(set(f['members'])&old_matched),'Cold exact old exposure with actual action alignment')
        require(f['new_near_duplicate_quarantine']==any(a in f['members'] or b in f['members'] for a,b in near),'Cold near-duplicate quarantine')
    reservations=lines(RUN/'NATIVE_DISPATCH_LEDGER.jsonl');native=Counter(r['category'] for r in reservations if r['event']=='RESERVED')
    require(dict(native)==capture['native_counts'],'Cold actual public reservation ledger')
    approved=read(PREP/'RESOURCE_AUTHORIZATION.json')['caps'];require(all(native[k]<=approved[k] for k in native),'Cold all35 exact native caps')
    require(native['ALE.act']==4*native['environment_steps'] and native['ALE.getRAM']==native['environment_steps'],'Cold actual per-step native/RAM call ownership')
    require(native['environment_resets']==4 and native['ROM_sha256_byte_reads']==2 and native['ROM_md5_byte_reads']==5 and native['ALE.loadROM']==5,'Cold fixed pilot resets/ROM reads and loads')
    result={'status':'PASS_INDEPENDENT_NEW_TRAIN_RAW_SOURCE_VERIFICATION' if require_visual_review else 'PASS_SYNTHETIC_RAW_CONSISTENCY_NO_ACTUAL_VIEWING','root_results':counts_by_root,'checked_steps':total_steps,'checked_tapes':tapes,
        'dependent_pair_frames':paired,'checked_window_records':len(windows),'checked_sensor_cases':len(sensors),'reviewed_native_cells_verified':cells,
        'producer_acceptance_modules_imported':False,'external_human_validation':False,'canary':'REGIME_A_OWNER_STOP_REQUIRED','main_R1_GO':False,
        'global_holdout_independence':'NOT_VERIFIED','new_model_improvement':False,'actual_visual_review':require_visual_review,'real_source_claim':require_visual_review}
    write(RUN/'INDEPENDENT_RAW_SOURCE_CHECK.json',result);return result

"""Independent cold source reconstruction in a NEW worker namespace.
Source predicates are the disclosed independently derived historical cold basis.
The new edge checker is separately written and never imports the producer.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import hashlib,json
import numpy as np
from .r1_main40_saved_exact_recovery_common import *
from .ps7_cold_primitives import validate_tape,raw_seq,raw_pair,cold_signatures,rgb_objects,raw_interaction_valid
from .r1_main_cold_policy import observed_past,choose

def part(v,prefix):return {k:v[prefix+k] for k in FIELDS}
def ah(x):return hashlib.sha256(x.tobytes()).hexdigest()

def source_check(source,spec,values,local,context,check_time):
    import cv2
    from PIL import Image
    from .r1_main_verify import geometry
    protocol=context['protocol']
    source_receipts=context['source_receipts'];receipt=context['receipt'];positions=context['positions']
    actor_rows=context['actor_rows'];selection_rows=context['selection_rows']
    pair_rows={(r['root_id'],r['parent'],r['pair'],r['h']):r for r in local['pair_cases']}
    controls=local['controls'];sensor={(r['root_id'],r['parent'],r['pair'],r['h']):r for r in local['sensors']}
    timing={(r['root_id'],r['parent'],r['pair']):r for r in local['timing']}
    video_masks=local['masks'];index_rows=local['unweighted_index']
    indexed=defaultdict(list)
    for r in index_rows:indexed[r['root_id'],r['stream']].append(r)
    primary={'pages':local['pages']}
    opened=context['opened'];require_review=context.get('require_review',True)
    expected_sig=[];object_windows=[];states=[];counts={};all_steps=all_tapes=all_pairs=all_cells=0;geom=geometry()
    window_keys=Counter()
    check_time();rid=source['root_id'];slot=source['slot'];v=values;nat=part(v,'nat__');n=len(nat['actions']);statistics=local['root']
    require(all(source[k]==spec[k] for k in ('slot','role','seed','policy','ancestry','policy_namespace')),'Roles/ancestry before outcomes')
    metadata=json.loads(v['metadata_utf8'].tobytes());require(all(metadata[k]==source[k] for k in metadata),'Embedded metadata vs immutable source receipt')
    initial_state=ah(v['initial_system_state']);require(initial_state==source['initial_system_state_sha'] and source['initial_wrapper_elapsed']==0,'Actual initial system-state/clock identity')
    states.append((rid,initial_state))
    require(source['natural_completed_before_branches'] is True and validate_tape(nat),'Natural chronology/schema')
    require(not np.any(nat['terminated'][:-1]|nat['truncated'][:-1]),'Natural source cannot stitch a new episode')
    natural_mask=next(r for r in video_masks if r['root_id']==rid and r['stream']=='natural')
    require(natural_mask['valid_video_transition']==[True]*n and natural_mask['eligible_pre_score_E1']==[False]*n,'Unpaired natural video preserved, not annotated as causal null')
    require(natural_mask['actual_env_terminated']==nat['terminated'].tolist() and natural_mask['actual_env_truncated']==nat['truncated'].tolist() and natural_mask['actual_source_reset']==[False]*n,'Native episode masks are separate from score/E1 masks')
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(spec['policy_namespace'])));require(rng.bit_generator.state==source['policy_rng_initial'],'Policy RNG initial')
    offset=(-24,-8,8,24)[int(rng.integers(4))];require(offset==source['offset'],'Frozen offset distribution');block=0;selected={}
    for j in range(n):
        check_time();past=observed_past(nat,j-1,rid) if j else None
        if past is not None:past['role']=source['role']
        if spec['policy']=='INDEPENDENT_BLOCKS' and j%4:act=block;u=None;prob=1.
        else:
            u=float(rng.random());preferred=0
            if past is not None:
                last=past['observations'][-1]
                if last['ball'] is not None and last['player'] is not None:
                    target=(last['ball'][1]+last['ball'][3])/2+offset;center=(last['player'][1]+last['player'][3])/2
                    preferred=2 if target<center-4 else 3 if target>center+4 else 0
            probabilities=[.6 if a==preferred else .2 for a in (0,2,3)] if spec['policy']=='INTERCEPT_MIX' and past is not None else [1/3]*3
            act=(0,2,3)[min(2,int(np.searchsorted(np.cumsum(probabilities),u,side='right')))];prob=probabilities[(0,2,3).index(act)];block=act
        row=actor_rows[slot,j+1];require(int(nat['actions'][j])==act==row['action'] and row['draw']==u and abs(row['conditional_probability']-prob)<1e-15,'Independent past-only actual actor law')
        if nat['terminated'][j] or nat['truncated'][j]:continue
        current=observed_past(nat,j,rid)
        if current is not None:current['role']=source['role']
        choice=next(((i,s) for i,s in enumerate(protocol['strata']) if s[1]<=j+1<=s[2]),None)
        if choice is None or choice[0] in selected:continue
        k,stratum=choice;eligible,pulse,history_sha=choose(current,stratum[0])
        if eligible and stratum[0]=='REACHABLE':
            b=current['observations'][-3:];vx=(b[-1]['ball'][0]-b[0]['ball'][0])/2;tau=(140-b[-1]['ball'][2])/vx;eligible=stratum[3]<=tau<=stratum[4]
        actual=selection_rows[slot,j+1];require(actual['proxy']['eligible']==eligible,'First eligible within frozen stratum')
        if eligible:selected[k]=(j+1,pulse);require(actual['proxy']['history_sha']==history_sha,'Exact independently reconstructed past hash')
    require(rng.bit_generator.state==source['policy_rng_final'],'Natural-policy RNG ended before branch')
    require(len(selected)==len(source['parents']),'No outcome favorable parent omission')
    native_sequence=raw_seq(nat);counter=Counter();positive_pairs=0;negative_count=strict_count=0;visible64=False;positive_parents=set();h32_parents=0
    direction=Counter();speeds=Counter();paddles=Counter();missing=0
    for j,o in enumerate(native_sequence):
        b=o['ball'];missing+=b is None;p=o['player']
        if p is not None:paddles[str(min(3,max(0,int(((p[1]+p[3])/2-34)//40))))]+=1
        if j and b is not None and native_sequence[j-1]['ball'] is not None and not o['reward'] and o['score']==native_sequence[j-1]['score']:
            old=native_sequence[j-1]['ball'];dx=b[0]-old[0];dy=b[1]-old[1]
            direction['RIGHT' if dx>0 else 'LEFT' if dx<0 else 'STATIONARY']+=1;s=max(abs(dx),abs(dy));speeds['0-4' if s<=4 else '5-8' if s<=8 else '>8']+=1
    cov=statistics['natural_motion_coverage'];require(cov['directions']==dict(direction) and cov['logical_max_coordinate_speed_bins']==dict(speeds) and cov['player_vertical_bands']==dict(paddles) and cov['ball_unavailable_or_discordant_steps']==missing and cov['reward_events']==int(np.count_nonzero(nat['rewards'])),'Natural direction/speed/position/score coverage from raw source')
    selected_times={p['parent_slot']:p['elapsed'] for p in source['parents']};denom=Counter()
    for j in range(n):
        active=next(((i,s) for i,s in enumerate(protocol['strata']) if s[1]<=j+1<=s[2]),None)
        reason='TRUE_EPISODE_BOUNDARY' if nat['terminated'][j] or nat['truncated'][j] else 'OUTSIDE_REGISTERED_STRATA' if active is None else 'SLOT_ALREADY_FILLED' if active[0] in selected_times and j+1>selected_times[active[0]] else 'PAST_ONLY_ATTEMPT';denom[reason]+=1
    actual_den=statistics['opportunity_denominators'];require(all(actual_den.get(k,0)==v for k,v in denom.items()) and actual_den['all_natural_successors']==n and actual_den['eligible_selected']==len(source['parents']),'All selected/ineligible/nonselected opportunity denominators')
    streams=[('natural',np.concatenate((v['reset_frames'][None],nat['frames'])),nat['actions'],np.concatenate((v['reset_native_rgb'][None],nat['native_rgb'])))]
    tapes=[('natural',nat,source['reset_info'])]
    for parent in source['parents']:
        k=parent['number'];at=parent['elapsed'];require(selected[parent['parent_slot']]==(at,parent['pulse']),'Chosen parent and pulse')
        parent_state=v[f'p{k}__parent_state'].tobytes();state=hashlib.sha256(parent_state).hexdigest();require(state==parent['state_sha'],'Real full-state identity');states.append((rid,state))
        require(ah(np.stack(nat['native_rgb'][at-5:at]))==parent['prefix5_sha'] and parent['past4_actions']==nat['actions'][at-4:at].tolist(),'Five actual observed frames/four actual past actions')
        tail_rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([source['seed'],20261123,parent['parent_slot'],713])));tail=[0]*(16-parent['pulse'])
        while len(tail)<32-parent['pulse']:
            u=float(tail_rng.random());act=0 if u<.5 else 2 if u<.75 else 3;tail += [act]*min(4,32-parent['pulse']-len(tail))
        arms={}
        for arm,command in (('UP',2),('DOWN',3),('NOOP',0)):
            expected=[command]*parent['pulse']+tail
            for repeat in (0,1):
                prefix=f'p{k}__{arm}__r{repeat}__';d=part(v,prefix);m=len(d['actions']);all_tapes+=1
                require(validate_tape(d) and m<=32 and (m==32 or m>0 and bool(d['terminated'][-1] or d['truncated'][-1])),'Exact32 or true observed terminal prefix; no31 phantom')
                require(not np.any(d['terminated'][:-1]|d['truncated'][:-1]),'No stitched post-terminal targets')
                require(d['actions'].tolist()==expected[:m] and np.array_equal(d['clock'],np.arange(at+1,at+m+1)),'Correct action→successor order and common tail')
                require(v[prefix+'start_state'].tobytes()==parent_state,'Exact state/RNG restore')
                if repeat:
                    require(all(np.array_equal(d[name],arms[arm][name]) for name in FIELDS),'All intermediate repeat payloads')
                    require(np.array_equal(v[prefix+'end_state'],v[f'p{k}__{arm}__r0__end_state']),'Repeat end state')
                else:arms[arm]=d
                init={'frame_number':int(nat['ALE_frame_number'][at-1]),'episode_frame_number':int(nat['ALE_episode_frame_number'][at-1])};tapes.append((f'p{k}:{arm}:r{repeat}',d,init))
            d=arms[arm];streams.append((f'p{k}:{arm}',np.concatenate((nat['frames'][at-1:at],d['frames'])),d['actions'],np.concatenate((nat['native_rgb'][at-1:at],d['native_rgb']))))
        observed={a:raw_seq(d) for a,d in arms.items()}
        if all(len(d['actions'])==32 for d in arms.values()) and any(sum(o['ball'] is not None for o in observed[a])>=8 for a in observed):h32_parents+=1
        for left,right in (('UP','DOWN'),('UP','NOOP'),('DOWN','NOOP')):
            pair=left+'_vs_'+right;labels,negative,bound=raw_pair(observed[left],observed[right],native_sequence[at-5:at]);first=None;rewardL=rewardR=0.
            actual_controls=[r for r in controls if r['root_id']==rid and r['parent']==k and r['pair']==pair]
            require(all(r['interval'] in negative[r['kind']] for r in actual_controls),'Independent paddle-negative vs strict evidence')
            negative_count+=sum(r['kind']=='PADDLE_ONLY_BALL_NEGATIVE' for r in actual_controls);strict_count+=sum(r['kind']=='STRICT_NO_EFFECT' for r in actual_controls)
            for j,label in enumerate(labels):
                key=rid,k,pair,j+1;r=pair_rows[key];all_pairs+=1;require(r['joint_label']==label or r['joint_label']=='UNKNOWN_A_B_DISAGREEMENT','Independent strict ball class')
                require(r['first_boundary_either']==bound and r['valid_video_transition'] is True,'Video remains genuine across a score')
                require(r['eligible_pre_score_E1']==(r['joint_label'] in ('E1_PRE_SCORE','NO_BALL_EFFECT') and j+1<bound),'E1/video masks disjoint semantics')
                counter[r['joint_label']]+=1
                if r['joint_label']=='E1_PRE_SCORE':first=first or j+1
                rewardL+=float(arms[left]['rewards'][j]);rewardR+=float(arms[right]['rewards'][j])
                require(r['E0_difference']==(rewardL!=rewardR or observed[left][j]['score']!=observed[right][j]['score']),'E0 cannot substitute for E1')
                if key in sensor:
                    s=sensor[key];mask=np.zeros((210,160),np.float32)
                    for a in (left,right):
                        box=observed[a][j]['ball'];require(box is not None,'Real sensor ball');mask[box[1]:box[3],box[0]:box[2]]=1
                    sm=cv2.resize(mask,(64,64),interpolation=cv2.INTER_AREA)>0
                    full=np.abs(arms[left]['native_rgb'][j].astype(np.int16)-arms[right]['native_rgb'][j].astype(np.int16));small=np.abs(arms[left]['frames'][j].astype(np.int16)-arms[right]['frames'][j].astype(np.int16)).transpose(1,2,0)
                    measured={'native_ROI_max_abs':int(full[mask>0].max()),'native_ROI_sum_abs':int(full[mask>0].sum()),'processed64_ROI_max_abs':int(small[sm].max()),'processed64_ROI_sum_abs':int(small[sm].sum())}
                    require(all(s[name]==value for name,value in measured.items()),'Raw native64 numeric contrast')
                    region=cv2.dilate(sm.astype(np.uint8),np.ones((3,3),np.uint8))>0;contaminated=False
                    for a in (left,right):
                        for ob in ('player','opponent'):
                            b=observed[a][j][ob]
                            if b is not None:
                                obj=np.zeros((210,160),np.float32);obj[b[1]:b[3],b[0]:b[2]]=1;contaminated|=bool(np.any((cv2.resize(obj,(64,64),interpolation=cv2.INTER_AREA)>0)&region))
                    status='AMBIGUOUS_OTHER_OBJECT' if contaminated else 'NATIVE_BALL_EFFECT_VISIBLE_64' if measured['processed64_ROI_max_abs'] else 'ZERO_64_CONTRAST'
                    require(s['status']==status,'Independent specificity/ROI contamination')
                    if r['joint_label']=='E1_PRE_SCORE' and j+1<=16 and min(len(arms[left]['actions']),len(arms[right]['actions']))>=16 and status=='NATIVE_BALL_EFFECT_VISIBLE_64':visible64=True
            positive_pairs+=first is not None;require(timing[rid,k,pair]['first_pre_score_h']==first and timing[rid,k,pair]['first_boundary_either']==bound,'First effect and either-arm censor')
            if first is not None:positive_parents.add(k)
            for w in [r for r in video_masks if r.get('pair')==pair and r.get('parent')==k and r['root_id']==rid]:
                offset=w['start']+4;whole={a:np.concatenate((nat['frames'][at-5:at],arms[a]['frames'])) for a in (left,right)}
                equal=bool(np.array_equal(whole[left][offset:offset+5],whole[right][offset:offset+5]));exists=offset+21<=min(map(len,whole.values()))
                require(w['equal_observed_history']==equal and w['all_real_targets_exist']==exists,'Shifted source-owned conditioning')
                target=first is not None and w['start']+5<=first<=w['start']+20 and first<bound and equal
                retained=any(w['start']<a<=w['start']+20 for a in range(1,parent['pulse']+1))
                require(w['direct_16_target_eligibility']==bool(target and retained),'Direct16 vs delayed/out-of-context')
        for event in [x for x in statistics['E2_descriptive_candidates'] if x['parent']==k]:
            for e in event['A']+event['B']:require(raw_interaction_valid(observed[event['arm']],native_sequence[at-1],e),'Descriptive E2 only')
    natural_positions=[positions[r['key']] for r in source_receipts if r['key'].startswith(f'r{slot:02d}:natural:')]
    branch_positions=[positions[r['key']] for r in source_receipts if r['key'].startswith(f'r{slot:02d}:p')]
    require(not branch_positions or max(natural_positions)<min(branch_positions),'Natural acquisition completed before replay')
    for label,tape,initial in tapes:
        m=len(tape['actions']);require(np.array_equal(tape['clock'],np.arange(1,m+1)) if label=='natural' else True,'Natural clock continuity')
        frame=int(initial['frame_number']);episode=int(initial['episode_frame_number'])
        for j,image in enumerate(tape['native_rgb']):
            check_time();r=receipt[f'r{slot:02d}:{label}:h{j+1}'];all_steps+=1
            require(r['RGB_sha256']==ah(image) and r['RAM_sha256']==ah(tape['ram'][j]),'True returned payload')
            require(np.array_equal(cv2.resize(image,(64,64),interpolation=cv2.INTER_AREA).transpose(2,0,1),tape['frames'][j]),'Exact installed preprocessing')
            require(r['action']==int(tape['actions'][j]) and r['clock']==int(tape['clock'][j]) and r['reward']==float(tape['rewards'][j]),'Step receipt vs array')
            require(r['terminated']==bool(tape['terminated'][j]) and r['truncated']==bool(tape['truncated'][j]),'True termination flags vs original step receipt')
            df=int(tape['ALE_frame_number'][j])-frame;de=int(tape['ALE_episode_frame_number'][j])-episode
            require(df==de and (df==4 or bool(tape['terminated'][j] or tape['truncated'][j]) and 0<=df<=4),'Native/logical frame timing')
            frame=int(tape['ALE_frame_number'][j]);episode=int(tape['ALE_episode_frame_number'][j])
    require(dict(counter)==statistics['joint_classes'] and positive_pairs==statistics['positive_parent_pairs'] and negative_count==statistics['paddle_negative_windows'] and strict_count==statistics['strict_windows'],'All source root class/control denominators')
    require(statistics['visible64_within16']==visible64 and statistics['positive_parents']==sorted(positive_parents) and statistics['H32_evaluable_parent_count']==h32_parents,'Independent source-visible/direct16/H32 axes')
    counts[rid]={'classes':dict(counter),'positive_parent_pairs':positive_pairs,'paddle_negative_windows':negative_count,'strict_windows':strict_count,'visible64_within16':visible64,'H32_evaluable_parent_count':h32_parents}
    for label,frames,actions,native in streams:
        check_time();sig=cold_signatures(frames,actions,native,label,rid,geom)
        expected_sig += [(kind,h,root,name,t,ah(actions[t:t+20])) for kind,h,root,name,t in sig]
        boxes=[rgb_objects(image) for image in native]
        for t in sorted({r[4] for r in sig if r[0]=='objects'}):
            coords=np.asarray([[x for name in ('ball','player','opponent') for x in (b[name] if b[name] is not None else [-999]*4)] for b in boxes[t:t+21]],np.int16)
            object_windows.append({'root':rid,'source':label,'t':t,'actions_sha':ah(actions[t:t+20]),'coordinates':coords})
    natural_boxes=[rgb_objects(im) for im in nat['native_rgb']]
    nc=np.asarray([[x for name in ('ball','player','opponent') for x in (b[name] if b[name] is not None else [-999]*4)] for b in natural_boxes],np.int16)
    for t in range(max(0,len(nc)-63)):
        c=nc[t:t+64];balls=[tuple(r[:4]) for r in c if min(r[:4])>=0]
        object_windows.append({'root':rid,'source':'natural_long64','t':t,'actions_sha':'ACTION_AGNOSTIC_NATURAL_GEOMETRY64','coordinates':c})
    video_streams=[('natural',np.concatenate((v['reset_frames'][None],nat['frames'])),nat['actions'])]
    for p in source['parents']:
        at=p['elapsed']
        for a in ('UP','DOWN','NOOP'):
            d=part(v,f'p{p["number"]}__{a}__r0__');video_streams.append((f'p{p["number"]}:{a}',np.concatenate((nat['frames'][at-5:at],d['frames'])),np.concatenate((nat['actions'][at-4:at],d['actions']))))
    for label,frames,actions in video_streams:
        hashes=[ah(im) for im in frames];entries=indexed[rid,label]
        if label=='natural':require(set(statistics['natural_transition_keyset'])=={sha([hashes[i],int(a),hashes[i+1]]) for i,a in enumerate(actions)},'Independent exact natural observed64 transition keyset')
        require(len(entries)==max(0,len(actions)-19),'All source-owned20-transition windows, no proof-repeat training')
        for w in entries:
            s=w['start'];key=sha([hashes[s:s+21],list(map(int,actions[s:s+20]))]);require(key==w['source_window_key'],'Raw indexed input20/actions and16 target ownership')
            require(w['same_state_branch_identifiability']==(label!='natural' and s==0),'Only actual shared conditioning is same-state contrast')
            window_keys[rid,w['population'],key]+=1
    for page in [r for r in primary['pages'] if r['root_id']==rid]:
        require(record(ROOT/page['file']['path'])==page['file'],'Gallery hashes')
        if require_review:require(page['file']['path'] in opened and opened[page['file']['path']]['file']==page['file'] and opened[page['file']['path']]['tool']=='functions.view_image','Actual viewing provenance')
        with Image.open(ROOT/page['file']['path']) as image:canvas=np.asarray(image.convert('RGB'))
        for cell in page['cells']:
            prefix='nat__' if cell['parent'] is None else f'p{cell["parent"]}__{cell["arm"]}__r0__';x,y=cell['x'],cell['y']
            require(np.array_equal(canvas[y:y+210,x:x+160],v[prefix+'native_rgb'][cell['h']-1]),'Every displayed native cell unaltered');all_cells+=1
    del v,nat

    return {'status':'PASS_INDEPENDENT_SOURCE_LOCAL_RAW_CHECK','source_root':source['root_id'],
            'counts':counts,'signatures':expected_sig,'windows':object_windows,'states':states,
            'checked_steps':all_steps,'checked_tapes':all_tapes,'checked_pair_frames':all_pairs,'checked_gallery_cells':all_cells,
            'UNKNOWN_A_B_policy':'Conservative original A/B disagreement retained; never promoted as cold positive',
            'external_human_validation':False,'old_global_holdout_independence':'NOT_VERIFIED'}

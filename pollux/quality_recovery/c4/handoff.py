"""Fixed saved evidence, private figures and factual presentation material.

No new neural requests. Actual image viewing is deliberately a later recorded
action; generating the 48 predetermined images cannot complete that action.
"""
from collections import defaultdict
from pathlib import Path
import html
import json
import os

from ..c3.contract import absolute,fp,read,write
from .verification import macro


def table(rows,columns):
    def cell(value):
        if value is None:return 'UNDEFINED'
        if isinstance(value,float):return format(value,'.17g')
        return str(value).replace('|',' / ').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join('---' for _ in columns)+' |']+
        ['| '+' | '.join(cell(row.get(k)) for k in columns)+' |' for row in rows])


def _directory(resources,root,label):
    return absolute(resources['C3_baseline_evaluation_path']) if label=='initial' else root/'C4_final_evaluation'


def descriptions(resources,bridge,root,output,meter):
    import numpy as np
    root,output=Path(root),Path(output);output.mkdir(exist_ok=False)
    scored=root/'C4_scored'
    ordinary=read(scored/'ORDINARY_METRICS.json')['rows']
    paired=read(scored/'PAIRED_METRICS.json')['rows']
    summary=read(scored/'SUMMARY.json')
    decision=read(scored/'C4_SCIENTIFIC_QUALIFICATION.json')
    metrics=('ball','player','opponent','background','whole_image')
    pair_metrics=('matched_MAE','swapped_MAE','assignment_gain','signed_effect_improvement',
        'generated_contrast','true_contrast','false_effect')
    ordinary_groups=[];pair_groups=[]
    for keys in (('method','h','source_score_regime','family_id'),
                 ('method','h','source_score_regime','family_id','root_id','parent')):
        groups=defaultdict(list)
        for row in ordinary:
            if row['source_valid']:groups[tuple(row[k] for k in keys)].append(row)
        for key,rows in sorted(groups.items()):
            ordinary_groups.append(dict(level='/'.join(keys),**dict(zip(keys,key)),
                n=len(rows),**{m:macro(rows,m) for m in metrics}))
    for keys in (('method','source_kind','family_id'),('method','source_kind','family_id','root_id','parent')):
        groups=defaultdict(list)
        for row in paired:
            if row['source_valid']:groups[tuple(row[k] for k in keys)].append(row)
        for key,rows in sorted(groups.items()):
            pair_groups.append(dict(level='/'.join(keys),**dict(zip(keys,key)),
                n=len(rows),**{m:macro(rows,m) for m in pair_metrics}))
    latency=[];occupancy=[];teacher=[];h1=[]
    for label in ('initial','final'):
        directory=_directory(resources,root,label)
        manifest=read(directory/'CHECKPOINT_EVALUATION.json')
        histogram=np.zeros(512,np.int64)
        teacher.extend(dict(method=label,scope=scope,**values)
            for scope,values in manifest['teacher']['totals'].items())
        for entry in manifest['generated']:
            with np.load(directory/entry['path'],allow_pickle=False) as saved:
                histogram+=np.bincount(saved['tokens'].reshape(-1).astype(np.int64),minlength=512)
                frame=saved['frames'][0,0]
            owner=bridge.source_owners(entry)[0]
            from .verification import pixels
            masks=bridge.data.eval_masks(owner)
            masks={k:masks[k] for k in ('ball','player','opponent','background')}
            h1.append(dict(method=label,root_id=entry['root_id'],parent=entry['parent'],arm=entry['arm'],h=1,
                **pixels(bridge.data.frames([owner])['rgb'][0],frame,masks)))
            for row in entry['trace']:
                latency.append(dict(method=label,root_id=entry['root_id'],parent=entry['parent'],arm=entry['arm'],
                    h=row['h'],reprime=row['reprime'],host_complete_seconds=row['model_plus_host_transfer_seconds'],
                    seconds=row['measured_action_to_decoded_seconds'],
                    KV_capacity_bytes=row['cache_capacity_payload_bytes'],KV_active_bytes=row['active_KV_payload_bytes']))
        p=histogram[histogram>0]/histogram.sum()
        occupancy.append(dict(method=label,grids=1760,IDs=int(histogram.sum()),
            used_symbols=int((histogram>0).sum()),entropy_bits=float(-(p*np.log2(p)).sum()),
            histogram=histogram.tolist(),interpretation='Output occupancy; not source information or mutual information'))
        meter.check()
    latency_summary=[]
    for label in ('initial','final'):
        for kind in ('ALL','REGULAR','REPRIME'):
            values=[r['host_complete_seconds'] for r in latency if r['method']==label and
                (kind=='ALL' or r['reprime']==(kind=='REPRIME'))]
            x=np.asarray(values,np.float64)
            latency_summary.append(dict(method=label,kind=kind,n=len(x),minimum=float(x.min()),median=float(np.median(x)),
                maximum=float(x.max()),p90=float(np.quantile(x,.9)),cross_stage_speedup='NOT_ESTABLISHED_DIFFERENT_COUNTER_OVERHEAD'))
    gradients=[];resource_rows=[]
    for role in ('fit_head','fit_tail'):
        for rank in (0,1):
            directory=root/'workers'/f'{role}_rank{rank}'
            rows=[json.loads(x) for x in (directory/'TRAINING_CURVE.log').read_text('utf-8').splitlines()]
            for paired_type in (False,True):
                group=[r for r in rows if r['paired']==paired_type]
                norms=[r['preclip_gradient_norm'] for r in group]
                gradients.append(dict(role=role,rank=rank,paired=paired_type,n=len(group),
                    clipped=sum(r['clipped'] for r in group),minimum=min(norms),maximum=max(norms),
                    mean=sum(norms)/len(norms),interpretation='Different update states; not causal attribution of loss share'))
            counts=read(directory/'COUNTERS.json')
            resource_rows.extend(dict(role=role,rank=rank,operation=k,actual=v,cap=counts['caps'][k])
                for k,v in counts['counts'].items())
    source=bridge.support
    result=dict(status='C4_SAVED_DESCRIPTIONS_AND_FIXED_FIGURES_COMPLETE_VIEWING_PENDING',
        ordinary_groups=ordinary_groups,paired_groups=pair_groups,H1_saved_object_rows=h1,
        teacher=teacher,output_symbol_occupancy=occupancy,latency=latency,latency_summary=latency_summary,
        gradient_and_clip_by_update_type=gradients,retained_physical_operations=resource_rows,
        direct_registered_pair_exposure='39_OF_39_AUXILIARY_SUPERVISED',
        independent_generalization='NOT_MEASURED',physical_ball_position_direction_velocity='NOT_MEASURED_UNQUALIFIED_DETECTOR',
        population_conditional_mutual_information='NOT_MEASURED',new_model_calls=0)
    write(output/'DESCRIPTIVE_RESULTS.json',result)
    figures(resources,bridge,root,output,meter,paired,latency)
    endpoint=[dict(metric=k,warm_C3=summary['initial'][k],C4=summary['final'][k],
        original_bound=decision['original_A8_bounds'][k],pass_original=decision['original_gate_results'][k],
        warm_guard=decision['prospective_guard_bounds'].get(k))
        for k in (*metrics,'matched_MAE','assignment_gain','signed_effect_improvement','null_false_effect')]
    sections=[('# C4 complete saved scientific evidence\n\n'
        f"Original A8 tier: **{decision['original_A8_tier']}**. Predictive conjunction: "
        f"**{decision['original_predictive_pass']}**. Action conjunction: **{decision['original_action_pass']}**. "
        f"Warm/static guards: **{decision['prospective_guards_pass']}**. Actual viewing and final closure are pending. "
        "C0 remains the presentation default until all adoption requirements are complete.\n\n"
        "This is one warm-start package, not an ablation. Original C3 final weights, new empty AdamW at LR 0.00003, "
        "source-balanced object CE, hard-forward full-BPTT autoregression, signed counterfactual RGB, pairID ranking "
        "and signed temporal residual act together. R4 remains fixed. All 39 evaluation pairs received auxiliary "
        "supervision; results are developmental TRAIN feasibility, not held-out generalization. Exact finite history "
        "modal accuracy of one is uninformative here because unique observable histories did not repeat with different targets.\n\n"
        "Historical negative experiments and provider uncertainty remain unchanged. Ball coordinates, physical velocity, "
        "direction and E1/E2 physical qualification remain unmeasured or unqualified; token changes and visual differences "
        "cannot substitute for those measurements. No model affiliation, rights clearance or public release is implied.\n"),
        '## All original endpoints and separate warm guards\n\n'+table(endpoint,
            ('metric','warm_C3','C4','original_bound','pass_original','warm_guard')),
        '## Every registered ordinary row and comparator\n\n'+table(ordinary,
            ('method','family_id','root_id','parent','arm','h','source_valid','source_score_regime',*metrics)),
        '## Every registered positive and pure-null contrast\n\n'+table(paired,
            ('method','family_id','root_id','parent','pair','h','source_kind','source_valid',*pair_metrics)),
        '## Ordinary family and parent denominators\n\n'+table(ordinary_groups,
            ('level','method','h','source_score_regime','family_id','root_id','parent','n',*metrics)),
        '## Paired family and parent denominators\n\n'+table(pair_groups,
            ('level','method','source_kind','family_id','root_id','parent','n',*pair_metrics)),
        '## H1 saved-frame description; no new gate\n\n'+table(h1,('method','root_id','parent','arm','h',*metrics)),
        '## Teacher logits: separate native20 and forecast16 support\n\n'+table(teacher,
            ('method','scope','tokens','transitions','token_NLL_sum','weighted_NLL_sum','correct','reward_correct','end_correct')),
        '## Actual recorded latency; cross-stage speedup not established\n\n'+table(latency_summary,
            ('method','kind','n','minimum','median','maximum','p90','cross_stage_speedup')),
        '## Actual synchronized gradient norms and clips\n\n'+table(gradients,
            ('role','rank','paired','n','clipped','minimum','mean','maximum','interpretation')),
        '## Every retained physical counter and authorized cap\n\n'+table(resource_rows,('role','rank','operation','actual','cap'))]
    (output/'C4_COMPLETE_SAVED_SCIENTIFIC_REPORT_EN.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    brief=(f"# Private C4 research brief\n\nOriginal A8: {decision['original_A8_tier']}; "
        f"predictive {decision['original_predictive_pass']}; action {decision['original_action_pass']}; "
        f"warm guards {decision['prospective_guards_pass']}. Final adoption remains pending.\n\n"
        "Original 937,221-parameter four-layer dynamics plus the fixed 1,293,254-parameter R4 codec; FP32, "
        "8,192 global updates, batch four, one scheduled full-state continuation at 4,096. Every registered "
        "pair is developmentally supervised. The entire package is the intervention. No independent generalization, "
        "physical simulator qualification, human play test, new architecture authorship or institution affiliation claim. "
        "Use original upstream notices and keep first-party licensing and all historical archival dependencies pending.\n")
    for name in ('MODEL_CARD_AND_RESEARCH_BRIEF_EN.md','SCIENTIFIC_RESEARCH_BRIEF_EN.md'):
        (output/name).write_text(brief,encoding='utf-8')
    (output/'PRIVATE_PRESENTATION_LANGUAGE_DRAFT_EN.md').write_text(
        '# Factual private portfolio wording\n\nBuilt and audited a small action-conditioned autoregressive video world-model pipeline, '
        'including fixed discrete video representations, synchronized two-GPU training, exact checkpoint continuation, '
        'source-aligned counterfactual and temporal objectives, and preregistered qualification on exposed development data. '
        f"C4 original A8 tier: {decision['original_A8_tier']}; prospective preservation guards: {decision['prospective_guards_pass']}. "
        'Final adoption and release remain conditional. Do not imply a new general architecture or independent generalization.\n',encoding='utf-8')
    return dict(status=result['status'],report_identity=fp(output/'C4_COMPLETE_SAVED_SCIENTIFIC_REPORT_EN.md'),
        actual_required_views=48,new_model_calls=0)


def figures(resources,bridge,root,output,meter,paired,latency):
    import numpy as np
    from PIL import Image,ImageDraw
    visual=output/'visuals';visual.mkdir()
    def image(x,scale=3):
        a=np.asarray(x)
        if a.dtype!=np.uint8:a=np.clip(np.rint(a*255),0,255).astype(np.uint8)
        return Image.fromarray(a.transpose(1,2,0)).resize((64*scale,64*scale),Image.Resampling.NEAREST)
    manifests={label:read(_directory(resources,root,label)/'CHECKPOINT_EVALUATION.json') for label in ('initial','final')}
    refs={}
    with np.load(absolute(resources['R4_source_reconstructions_path']),allow_pickle=False) as saved:
        refs={int(i):frame for i,frame in zip(saved['owner_indices'],saved['frames'])}
    def generated(label,rid,parent,arm):
        entry=next(x for x in manifests[label]['generated'] if (x['root_id'],x['parent'],x['arm'])==(rid,parent,arm))
        with np.load(_directory(resources,root,label)/entry['path'],allow_pickle=False) as saved:return saved['frames'][0].copy()
    review=[]
    for i,unit in enumerate(bridge.units):
        c=unit['case'];rid,parent,h=c['root_id'],c['parent'],c['h'];arms=c['pair'].split('_vs_')
        rows=[]
        for arm in arms:
            a=dict(root_id=rid,parent=parent,arm=arm);owner=bridge.source_owners(a)[h-1]
            past=bridge.observed(a)['observed_owner_indices'][-1]
            rows.append([bridge.data.frames([owner])['rgb'][0],refs[owner],
                bridge.data.frames([past])['rgb'][0],refs[past],generated('initial',rid,parent,arm)[h-1],generated('final',rid,parent,arm)[h-1]])
        labels=['Source future: display only','R4 true-code: diagnostic','Raw RGB persistence','R4 persistence','C3 warm-start','C4 final8192']
        board=Image.new('RGB',(720,6*225+55),'white');draw=ImageDraw.Draw(board)
        draw.text((6,6),f'Fixed contrast {i+1}/39 | {rid} | parent{parent} | {c["pair"]} | H{h}',fill='black')
        mask=np.zeros((64,64),bool);mask.reshape(-1)[unit['evaluation_source_ball_indices']]=True
        yy,xx=np.where(mask)
        box=(max(0,int(xx.min())-3),max(0,int(yy.min())-3),min(64,int(xx.max())+4),min(64,int(yy.max())+4)) if len(xx) else None
        for row,label in enumerate(labels):
            y=55+row*225;draw.text((6,y),label,fill='black')
            for col,arm in enumerate(arms):
                im=image(rows[col][row]);x=190+col*265
                board.paste(im,(x,y+18));draw.text((x,y+3),arm,fill='black')
                if box:
                    native=image(rows[col][row],1);crop=native.crop(box).resize((60,60),Image.Resampling.NEAREST)
                    board.paste(crop,(x+196,y+18));draw.text((x+194,y+82),'ROI',fill='black')
        target=visual/f'contrast_{i+1:02d}.png';board.save(target)
        review.append(dict(path=target.relative_to(root).as_posix(),identity=fp(target),kind='ALL_FIXED_CONTRASTS',
            root_id=rid,parent=parent,pair=c['pair'],h=h,anchor=c['anchor'],crop_box_native=box,
            display='Nearest-neighbor full64 plus identical bounded native ROI, originals unchanged'))
        meter.check()
    timeline_cases=[];seen=set()
    for case in bridge.registry['cases']:
        if case['anchor'] and case['family_id'] not in seen:
            timeline_cases.append(case);seen.add(case['family_id'])
    seen=set()
    for case in bridge.registry['cases']:
        if not case['anchor'] and case['family_id'] not in seen and len(seen)<2:
            timeline_cases.append(case);seen.add(case['family_id'])
    for i,case in enumerate(timeline_cases):
        rid,parent=case['root_id'],case['parent'];arms=case['pair'].split('_vs_')
        future=[bridge.source_owners(dict(root_id=rid,parent=parent,arm=a)) for a in arms]
        init=[generated('initial',rid,parent,a) for a in arms];final=[generated('final',rid,parent,a) for a in arms]
        source=[bridge.data.frames(indices)['rgb'] for indices in future]
        board=Image.new('RGB',(4*196,6*218+40),'white');draw=ImageDraw.Draw(board)
        draw.text((5,5),f'Fixed timeline {i+1} | {rid} | parent{parent} | {case["pair"]}',fill='black')
        for col,h in enumerate((4,8,16,32)):
            for arm_index,a in enumerate(arms):
                for method,(name,picture) in enumerate([('Source display only',source[arm_index][h-1]),('C3 warm-start',init[arm_index][h-1]),('C4 final',final[arm_index][h-1])]):
                    x,y=col*196,40+(arm_index*3+method)*218;draw.text((x+3,y),f'{a} {name} H{h}',fill='black');board.paste(image(picture),(x,y+18))
        target=visual/f'timeline_{i+1:02d}.png';board.save(target)
        animation=[]
        for j in range(32):
            frame=Image.new('RGB',(400,304),'white');draw_frame=ImageDraw.Draw(frame)
            draw_frame.text((4,4),f'Fixed{ i+1 } H{j+1} | Source display / C3 warm-start / C4 final',fill='black')
            for arm_index,a in enumerate(arms):
                draw_frame.text((4,20+132*arm_index),a,fill='black')
                for col,picture in enumerate((source[arm_index][j],init[arm_index][j],final[arm_index][j])):
                    frame.paste(image(picture,2),(4+132*col,36+132*arm_index))
            animation.append(frame)
        gif=visual/f'timeline_{i+1:02d}.gif'
        animation[0].save(gif,save_all=True,append_images=animation[1:],duration=70,loop=0,optimize=False)
        with Image.open(gif) as encoded:
            nframes=encoded.n_frames;duration=0
            for n in range(nframes):encoded.seek(n);duration+=encoded.info.get('duration',0)
        if duration!=2240:raise ValueError('All32 fixed timeline timepoints at70ms; coalesced storage is not lost horizon')
        review.append(dict(path=target.relative_to(root).as_posix(),identity=fp(target),kind='NINE_ORIGINAL_FIXED_CONTRAST_TIMELINES',
            root_id=rid,parent=parent,pair=case['pair'],original_case_key=[rid,parent,case['pair'],case['h']],
            all32_timepoint_GIF=gif.relative_to(root).as_posix(),GIF_identity=fp(gif),
            scientific_timepoints=32,encoded_GIF_frames=nframes,total_GIF_duration_ms=duration,
            selection='Original first anchor per positive family plus first two registered null families'))
        meter.check()
    if len(timeline_cases)!=9:raise ValueError('Original seven positive-family and two null-family timelines; no favorable sampling')
    with np.load(root/'C4_ACTION_TAPE_DEMO.npz',allow_pickle=False) as saved:
        frames=[image(x,4) for x in saved['generated_RGB'][0]];actions=saved['future_actions'].tolist()
    frames[0].save(visual/'C4_SCRIPTED_LIVE_PATH_SAVED_REPLAY.gif',save_all=True,append_images=frames[1:],duration=120,loop=0,optimize=False)
    (output/'PRIVATE_REPLAY.html').write_text('<!doctype html><meta charset="utf-8"><title>Private C4 saved replay</title>'+
        '<h1>Saved replay of the actual scripted C4 step/reset smoke</h1><p>This page performs zero model inference. '+
        'Animation speed is playback speed, not measured neural latency. No human play test. C4 experimental output; '+
        'presentation model remains conditional on both A8 conjunctions.</p><img alt="Saved C4 generated frames" '+
        'src="visuals/C4_SCRIPTED_LIVE_PATH_SAVED_REPLAY.gif"><p>Actual native action tape: '+html.escape(str(actions))+'</p>',encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(output/'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for role in ('fit_head','fit_tail'):
        rows=[json.loads(x) for x in (root/'workers'/f'{role}_rank0/TRAINING_CURVE.log').read_text('utf-8').splitlines()]
        numeric=[k for k in rows[0] if 'loss' in k and isinstance(rows[0][k],(int,float))]
        if numeric:axes[0].plot([r['logical_global_update'] for r in rows],[r[numeric[0]] for r in rows],linewidth=.5,label=role+'/'+numeric[0])
    axes[0].set(xlabel='Successful global update',ylabel='Native recorded loss',title='Complete fixed trajectory');axes[0].legend()
    for label in ('initial','final'):
        for re_prime in (False,True):
            values=[r['host_complete_seconds'] for r in latency if r['method']==label and r['reprime']==re_prime]
            axes[1].plot(sorted(values),label=label+(' re-prime' if re_prime else ' regular'))
    axes[1].set(xlabel='Sorted actual step',ylabel='Action to decoded host frame seconds',title='Measured complete path');axes[1].legend()
    fig.tight_layout();fig.savefig(visual/'TRAINING_AND_LATENCY.png',dpi=140);plt.close(fig)
    (output/'ARCHITECTURE_AND_ACCESS.md').write_text('''# Fixed neural path and information access

```mermaid
flowchart LR
    O[Five observed RGB frames] --> E[Frozen R4 encoder and FSQ]
    E --> Z[Five observed ID grids]
    A[Driver: one next native action] --> C[C4 block-causal Transformer]
    Z --> C
    C --> P[New greedy ID grid]
    P --> D[Frozen R4 decoder]
    P --> H[Generated-only history and cache]
    H --> C
    D --> F[New RGB frame]
    T[Future source: scorer and teacher only] --> S[Separate saved-output comparison]
    F --> S
```

Source masks, future RGB, true target IDs and reward/end labels never enter the production generation Session. They supervise separate TRAIN losses in C4 without entering its generative inputs. The teacher branch is a separate native20/forecast16 measurement. Reset removes the complete mutable generated state and returns to the fixed observed prefix.
''',encoding='utf-8')
    write(output/'VISUAL_REVIEW_REQUIRED.json',dict(status='ACTUAL_VIEWING_PENDING',required_images=review,
        fixed_contrast_boards=39,fixed_parent_timelines=9,actual_observations=[],
        no_automatic_visual_pass=True,display_transforms_do_not_modify_native_artifacts=True))



"""Saved-output descriptions, figures and private replay. No neural calls.

All numerical values are derived after the one authorized verification. The
image review remains an actual human/agent viewing step, not an automatic pass.
"""
from collections import defaultdict
from pathlib import Path
import csv
import html
import json
import math
import os
from .contract import read,write,fp,absolute
from .verification import macro


def table(rows,columns):
    def cell(x):
        if x is None:return 'UNDEFINED'
        if isinstance(x,float):return format(x,'.17g')
        return str(x).replace('|',' / ').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join('---' for _ in columns)+' |']+
        ['| '+' | '.join(cell(row.get(k)) for k in columns)+' |' for row in rows])


def descriptions(resources,bridge,root,output,meter):
    """One saved-array reducer; never changes the frozen decision or weights."""
    import numpy as np
    root,output=Path(root),Path(output);output.mkdir(exist_ok=False)
    ordinary=read(root/'C3_scored/ORDINARY_METRICS.json')['rows']
    paired=read(root/'C3_scored/PAIRED_METRICS.json')['rows']
    changes=read(root/'C3_scored/SOURCE_CHANGE_DIAGNOSTICS.json')['rows']
    decision=read(root/'C3_scored/C3_DECISION.json');summary=read(root/'C3_scored/SUMMARY.json')
    ordinary_breakdown=[];paired_breakdown=[];loo=[]
    descriptive_ordinary=ordinary+[dict(r,source_score_regime='ALL_SOURCE_VALID') for r in ordinary if r['source_valid']]
    fields=('ball','player','opponent','background','whole_image')
    for group_fields in [('method','h','source_score_regime'),('method','h','source_score_regime','family_id'),
            ('method','h','source_score_regime','family_id','root_id','parent')]:
        groups=defaultdict(list)
        for row in descriptive_ordinary:
            if row['source_valid']:groups[tuple(row[k] for k in group_fields)].append(row)
        for key,rows in sorted(groups.items()):
            ordinary_breakdown.append(dict(level='/'.join(group_fields),**dict(zip(group_fields,key)),
                rows=len(rows),arms=len({(r['root_id'],r['parent'],r['arm']) for r in rows}),
                **{field:macro(rows,field) for field in fields}))
    pair_fields=('matched_MAE','swapped_MAE','assignment_gain','signed_effect_improvement',
        'generated_contrast','true_contrast','false_effect')
    for group_fields in [('method','source_kind'),('method','source_kind','family_id'),
            ('method','source_kind','family_id','root_id','parent')]:
        groups=defaultdict(list)
        for row in paired:
            if row['source_valid']:groups[tuple(row[k] for k in group_fields)].append(row)
        for key,rows in sorted(groups.items()):
            paired_breakdown.append(dict(level='/'.join(group_fields),**dict(zip(group_fields,key)),
                contrasts=len(rows),**{field:macro(rows,field) for field in pair_fields}))
    families=sorted({r['family_id'] for r in paired})
    for family in families:
        for method in ('initial','final'):
            rows=[r for r in ordinary if r['family_id']!=family and r['method']==method and r['h']==8
                and r['source_valid'] and r['source_score_regime']=='PRE_SCORE']
            ps=[r for r in paired if r['family_id']!=family and r['method']==method and r['source_kind']=='POSITIVE_SOURCE_ANCHOR']
            ns=[r for r in paired if r['family_id']!=family and r['method']==method and r['source_kind']=='PURE_NO_BALL_EFFECT']
            loo.append(dict(excluded_family=family,method=method,ordinary_arms=len(rows),positive=len(ps),null=len(ns),
                ball=macro(rows,'ball'),matched_MAE=macro(ps,'matched_MAE'),assignment_gain=macro(ps,'assignment_gain'),
                signed_effect_improvement=macro(ps,'signed_effect_improvement'),null_false_effect=macro(ns,'false_effect'),
                interpretation='Descriptive only; no requalified gate or selected checkpoint'))
    change_breakdown=[]
    for keys in [('method','h','source_score_regime'),('method','h','source_score_regime','family_id'),
            ('method','h','source_score_regime','family_id','root_id','parent')]:
        groups=defaultdict(list)
        for row in changes:
            if row['source_valid']:groups[tuple(row[k] for k in keys)].append(row)
        for key,rows in sorted(groups.items()):
            total={k:sum(r[k] for r in rows) for k in ('comparable_cells','correct','source_changed','changed_correct',
                'persistent_correct','generated_changed','change_TP','change_FP','change_FN','change_TN','hamming')}
            denom=total['comparable_cells'];changed=total['source_changed'];persistent=denom-changed
            divide=lambda x,n:x/n if n else None
            change_breakdown.append(dict(level='/'.join(keys),**dict(zip(keys,key)),pooled_occurrences=len(rows),**total,
                overall_accuracy=divide(total['correct'],denom),changed_target_accuracy=divide(total['changed_correct'],changed),
                persistent_target_accuracy=divide(total['persistent_correct'],persistent),
                temporal_change_precision=divide(total['change_TP'],total['change_TP']+total['change_FP']),
                temporal_change_recall=divide(total['change_TP'],changed),
                exact_grid_repeats=sum(r['exact_grid_repeat'] for r in rows),macro_A8_reduction=False))
    improvement=[]
    lookup={(r['method'],r['root_id'],r['parent'],r['arm'],r['h']):r for r in ordinary}
    for h in (4,8,16,32):
        for regime in ('PRE_SCORE','AT_OR_AFTER_SCORE','ALL_SOURCE_VALID'):
            for field in fields:
                counts=dict(improved=0,tied=0,regressed=0,unmeasured=0)
                for row in ordinary:
                    if row['method']!='initial' or row['h']!=h or (regime!='ALL_SOURCE_VALID' and row['source_score_regime']!=regime):continue
                    other=lookup['final',row['root_id'],row['parent'],row['arm'],h]
                    if not row['source_valid'] or row[field] is None or other[field] is None:counts['unmeasured']+=1;continue
                    diff=row[field]-other[field]
                    counts['improved' if diff>0 else 'regressed' if diff<0 else 'tied']+=1
                improvement.append(dict(h=h,stratum=regime,metric=field,**counts))
    coverage=[];latency=[]
    for label in ('initial','final'):
        manifest=read(root/('C3_'+label+'_evaluation/CHECKPOINT_EVALUATION.json'))
        histogram=np.zeros(512,np.int64)
        for item in manifest['generated']:
            with np.load(root/('C3_'+label+'_evaluation')/item['path'],allow_pickle=False) as saved:
                histogram+=np.bincount(saved['tokens'].reshape(-1).astype(np.int64),minlength=512)
            for step in item['trace']:
                latency.append(dict(method=label,root_id=item['root_id'],parent=item['parent'],arm=item['arm'],
                    h=step['h'],reprime=step['reprime'],seconds=step['measured_action_to_decoded_seconds'],
                    host_complete_seconds=step['model_plus_host_transfer_seconds'],KV_capacity_bytes=step['cache_capacity_payload_bytes'],
                    KV_active_bytes=step['active_KV_payload_bytes']))
        p=histogram[histogram>0]/histogram.sum()
        coverage.append(dict(method=label,grids=1760,IDs=int(histogram.sum()),used_symbols=int((histogram>0).sum()),
            entropy_bits=float(-(p*np.log2(p)).sum()),histogram=histogram.tolist(),
            information='Output-symbol occupancy, not physical information or mutual information'))
        meter.check()
    latency_summary=[]
    for label in ('initial','final'):
        for kind in ('ALL','REGULAR','REPRIME'):
            values=[r['host_complete_seconds'] for r in latency if r['method']==label and
                (kind=='ALL' or r['reprime']==(kind=='REPRIME'))]
            a=np.asarray(values,np.float64)
            latency_summary.append(dict(method=label,kind=kind,n=len(values),minimum=float(a.min()),median=float(np.median(a)),
                maximum=float(a.max()),p90=float(np.quantile(a,.9)) if len(a)>=10 else None,
                historical_C0_same_device_speedup='NOT_MEASURED_NOT_COMPARABLE'))
    result=dict(status='SAVED_ONLY_C3_DESCRIPTIONS_COMPLETE',ordinary=ordinary_breakdown,paired=paired_breakdown,
        leave_one_family_out=loo,source_change=change_breakdown,generated_ID_coverage=coverage,latency=latency,
        latency_summary=latency_summary,per_arm_improvement_counts=improvement,
        no_extra_gate=True,no_model_calls=True,independent_generalization='NOT_MEASURED',
        physical_ball_position_direction_velocity='NOT_MEASURED_UNQUALIFIED_DETECTOR')
    write(output/'DESCRIPTIVE_RESULTS.json',result)
    figures(resources,bridge,root,output,meter,paired,latency)
    title='# Pollux C3 — complete actual scientific evidence and private handoff\n\n'
    prose=(f"The original fixed candidate reached the native tier **{decision['tier']}**. "
        f"Predictive conjunction: **{decision['prediction_pass']}**. Action conjunction: **{decision['action_pass']}**. "
        f"Presentation default: **{decision['default_presentation_model']}**. This report is computed from the sealed "
        "zero-update and fixed 8,192-update outputs. Qualification is on exposed TRAIN only. "
        "Human image review and terminal documentary closure are still pending when this file is first emitted.\n\n"
        "The candidate uses the unchanged full Transformer and the adopted R4 codec. R4 encoder, FSQ and decoder "
        "are frozen throughout C3; no source future RGB or cached target IDs enters the generation Session. "
        "The driver supplies one recorded action at a time. Teacher forcing is scored separately on the native "
        "20 transitions and forecast 16. Reported source-change and output-symbol statistics are descriptive "
        "saved-array calculations, not new objectives or qualification thresholds.\n\n"
        "The R02 codec passed its ten original A5 and six preservation checks. That is source reconstruction "
        "evidence; it is not prior evidence that C3 predicts controllable futures. Historical D2/R3 failures "
        "and R02 technical stops remain unchanged. Opaque corrected-notebook R02 v2 cost and operations remain "
        "NOT_MEASURED, and its inquiry is closed under C3 M1. No quota refund or extra authority follows.\n\n"
        "Motion, collision, exact ball position/direction/velocity, strict E1/E2 physical qualification, "
        "independent replication, DEV/FINAL generalization and real-time human play remain NOT_MEASURED or "
        "inherited unqualified requirements. Token change is not a physical trajectory. No result authorizes "
        "C4, R5, another candidate, further sources or publication. Source rights, first-party license choice "
        "and missing original archival dependencies retain their inherited status.\n\n")
    sections=[]
    sections.append('## Fixed endpoint scalars and unchanged bounds\n\n'+table([
        dict(metric=k,initial=summary['initial'][k],final=summary['final'][k],raw_RGB=summary['raw_RGB_copy'][k],
            same_R4=summary['same_code_copy'][k],R4_true_code=summary['R4_true_code'][k],bound=decision['bounds'].get(k),
            absolute_gain=(summary['initial'][k]-summary['final'][k] if k not in ('assignment_gain','signed_effect_improvement') else summary['final'][k]-summary['initial'][k])
                if isinstance(summary['initial'][k],(int,float)) and isinstance(summary['final'][k],(int,float)) else None)
        for k in ('ball','player','opponent','background','whole_image','matched_MAE','assignment_gain','signed_effect_improvement','null_false_effect')],
        ('metric','initial','final','raw_RGB','same_R4','R4_true_code','bound','absolute_gain')))
    sections.append('## All registered 55 ordinary arms at H8\n\n'+table([r for r in ordinary if r['h']==8],
        ('method','family_id','root_id','parent','arm','h','source_valid','source_score_regime',*fields)))
    sections.append('## All 31 positive and eight pure-null contrasts, with every comparator\n\n'+table(paired,
        ('method','family_id','root_id','parent','pair','h','source_kind','source_valid',*pair_fields,'generated_to_source_magnitude_ratio')))
    sections.append('## Horizon, stratum, family and parent descriptions\n\n'+table(ordinary_breakdown,
        ('level','method','h','source_score_regime','family_id','root_id','parent','rows','arms',*fields)))
    sections.append('## Family and parent counterfactual descriptions\n\n'+table(paired_breakdown,
        ('level','method','source_kind','family_id','root_id','parent','contrasts',*pair_fields)))
    sections.append('## Leave-one-family-out sensitivity; not a new pass rule\n\n'+table(loo,
        ('excluded_family','method','ordinary_arms','positive','null','ball','matched_MAE','assignment_gain','signed_effect_improvement','null_false_effect')))
    sections.append('## Changing versus persistent source cells; pooled occurrence denominators\n\n'+table(change_breakdown,
        ('level','method','h','source_score_regime','family_id','root_id','parent','pooled_occurrences','comparable_cells',
            'source_changed','generated_changed','overall_accuracy','changed_target_accuracy','persistent_target_accuracy',
            'change_TP','change_FP','change_FN','change_TN','temporal_change_precision','temporal_change_recall','exact_grid_repeats')))
    sections.append('## Native teacher versus forecast teacher\n\n'+table([
        dict(method=label,scope=scope,**values) for label in ('initial','final')
        for scope,values in read(root/('C3_'+label+'_evaluation/CHECKPOINT_EVALUATION.json'))['teacher']['totals'].items()],
        ('method','scope','tokens','transitions','token_NLL_sum','weighted_NLL_sum','correct','marked_tokens','marked_correct',
            'source_changed_tokens','source_changed_correct','source_persistent_tokens','source_persistent_correct','marked_weight_mass')))
    sections.append('## Output-symbol coverage\n\n'+table(coverage,('method','grids','IDs','used_symbols','entropy_bits')))
    sections.append('## Per-arm improvement, ties and regressions\n\n'+table(improvement,('h','stratum','metric','improved','tied','regressed','unmeasured')))
    sections.append('## Measured action-to-decoded-host-frame latency\n\n'+table(latency_summary,
        ('method','kind','n','minimum','median','maximum','p90','historical_C0_same_device_speedup')))
    sections.append('## Exact source-defined sampling and weighted exposure\n\n'+
        'The full one-pass source admission is preserved at `'+resources['bridge_result_path']+'`. '+
        'It records ordered ownership, category overlap, unique windows and owners, source-valid denominators, '+
        'native20/forecast16 marked mass and eligible/absent/unknown status; token tiles do not establish anatomical receptive fields. '+
        'The λ1 frame-normalized marked fraction is 2k/(64+k), not balanced half-weight.\n')
    sections.append('## Actual generation and live API boundary\n\n'+
        'All 110 scientific requests produce H32 regardless of predicted end. A separate precommitted 111th request '+
        'exercises the actual `Session.reset` and `Session.step(action)` path. It is a scripted live-path smoke, '+
        'not human play. `PRIVATE_REPLAY.html` plays only that saved demo and is labelled as replay. '+
        'Measured per-step CUDA synchronization, decoder and host-transfer timings are recorded in DESCRIPTIVE_RESULTS.json; '+
        'playback FPS is not model latency. Twelve generated-only context re-primes per rollout occur at H17 and H22–H32. '+
        'The uncached reference uses the same retained context and reset positions, not unbounded history.\n')
    sections.append('## Native evidence and terminal requirements\n\n'+
        'Actual source, provider readbacks, two role seals, initial/mid/final checkpoints, both rank curves, '+
        'dropout audits, equivalence/replay diagnostics and full saved teacher logits are preserved. '+
        'The independent saved verifier and final terminal supplement must be read with this document. '+
        'The final supplement incorporates actual resource totals, visual observations, model delivery identities, '+
        'complete inherited ledger and claim-to-evidence disposition. Until it exists, this is a verified-output report '+
        'awaiting documentary closure; it is never itself a new execution grant.\n')
    (output/'C3_COMPLETE_SAVED_SCIENTIFIC_REPORT_EN.md').write_text(title+prose+'\n\n'.join(sections)+'\n',encoding='utf-8')
    model_card(resources,root,output,decision)
    (output/'SCIENTIFIC_RESEARCH_BRIEF_EN.md').write_text(
        (output/'MODEL_CARD_AND_RESEARCH_BRIEF_EN.md').read_text('utf-8')+'\n\n'+sections[0]+'\n\n'+
        sections[-1]+'\n\n## Efficiency on the exact generated path\n\n'+table(latency_summary,
        ('method','kind','n','minimum','median','maximum','p90'))+
        '\n\n## Context, source ownership and access\n\n'+(output/'ARCHITECTURE_AND_ACCESS.md').read_text('utf-8')+
        '\n\n## Reproducible finite conclusion\n\nThe full evidence appendix retains all55 arms and31/8 contrasts; '+
        'no checkpoint or favorable example selection was permitted. The inherited source-defined counterfactual ROI '+
        'measures operational signed RGB effect on identical support. It does not supply a calibrated physical detector. '+
        'The exact zero-update comparator, raw RGB and same-R4 persistence controls separate reconstruction improvements '+
        'from future prediction. The final local terminal supplement resolves actual image review, resources and delivery. '+
        'No extra rollout, scientific test or training follows this brief.\n',encoding='utf-8')
    return dict(status=result['status'],report_identity=fp(output/'C3_COMPLETE_SAVED_SCIENTIFIC_REPORT_EN.md'),
        visual_manifest=fp(output/'VISUAL_REVIEW_REQUIRED.json'),new_model_calls=0)


def figures(resources,bridge,root,output,meter,paired,latency):
    import numpy as np
    from PIL import Image,ImageDraw
    visual=output/'visuals';visual.mkdir()
    def image(x,scale=3):
        a=np.asarray(x)
        if a.dtype!=np.uint8:a=np.clip(np.rint(a*255),0,255).astype(np.uint8)
        return Image.fromarray(a.transpose(1,2,0)).resize((64*scale,64*scale),Image.Resampling.NEAREST)
    manifests={label:read(root/('C3_'+label+'_evaluation/CHECKPOINT_EVALUATION.json')) for label in ('initial','final')}
    refs={}
    with np.load(absolute(resources['R4_source_reconstructions_path']),allow_pickle=False) as saved:
        refs={int(i):frame for i,frame in zip(saved['owner_indices'],saved['frames'])}
    def generated(label,rid,parent,arm):
        entry=next(x for x in manifests[label]['generated'] if (x['root_id'],x['parent'],x['arm'])==(rid,parent,arm))
        with np.load(root/('C3_'+label+'_evaluation')/entry['path'],allow_pickle=False) as saved:return saved['frames'][0].copy()
    review=[]
    for i,unit in enumerate(bridge.units):
        c=unit['case'];rid,parent,h=c['root_id'],c['parent'],c['h'];arms=c['pair'].split('_vs_')
        rows=[]
        for arm in arms:
            a=dict(root_id=rid,parent=parent,arm=arm);owner=bridge.source_owners(a)[h-1]
            past=bridge.observed(a)['observed_owner_indices'][-1]
            rows.append([bridge.data.frames([owner])['rgb'][0],refs[owner],
                bridge.data.frames([past])['rgb'][0],refs[past],generated('initial',rid,parent,arm)[h-1],generated('final',rid,parent,arm)[h-1]])
        labels=['Source future: display only','R4 true-code: diagnostic','Raw RGB persistence','R4 persistence','C3 zero-update','C3 final8192']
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
                for method,(name,picture) in enumerate([('Source display only',source[arm_index][h-1]),('C3 initial',init[arm_index][h-1]),('C3 final',final[arm_index][h-1])]):
                    x,y=col*196,40+(arm_index*3+method)*218;draw.text((x+3,y),f'{a} {name} H{h}',fill='black');board.paste(image(picture),(x,y+18))
        target=visual/f'timeline_{i+1:02d}.png';board.save(target)
        animation=[]
        for j in range(32):
            frame=Image.new('RGB',(400,304),'white');draw_frame=ImageDraw.Draw(frame)
            draw_frame.text((4,4),f'Fixed{ i+1 } H{j+1} | Source display / C3 initial / C3 final',fill='black')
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
    with np.load(root/'C3_ACTION_TAPE_DEMO.npz',allow_pickle=False) as saved:
        frames=[image(x,4) for x in saved['generated_RGB'][0]];actions=saved['future_actions'].tolist()
    frames[0].save(visual/'C3_SCRIPTED_LIVE_PATH_SAVED_REPLAY.gif',save_all=True,append_images=frames[1:],duration=120,loop=0,optimize=False)
    (output/'PRIVATE_REPLAY.html').write_text('<!doctype html><meta charset="utf-8"><title>Private C3 saved replay</title>'+
        '<h1>Saved replay of the actual scripted C3 step/reset smoke</h1><p>This page performs zero model inference. '+
        'Animation speed is playback speed, not measured neural latency. No human play test. C3 experimental output; '+
        'presentation model remains conditional on both A8 conjunctions.</p><img alt="Saved C3 generated frames" '+
        'src="visuals/C3_SCRIPTED_LIVE_PATH_SAVED_REPLAY.gif"><p>Actual native action tape: '+html.escape(str(actions))+'</p>',encoding='utf-8')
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
    A[Driver: one next native action] --> C[C3 block-causal Transformer]
    Z --> C
    C --> P[New greedy ID grid]
    P --> D[Frozen R4 decoder]
    P --> H[Generated-only history and cache]
    H --> C
    D --> F[New RGB frame]
    T[Future source: scorer and teacher only] --> S[Separate saved-output comparison]
    F --> S
```

Source masks, future RGB, true target IDs and reward/end labels never enter the generation Session. The teacher branch is a separate native20/forecast16 measurement. Reset removes the complete mutable generated state and returns to the fixed observed prefix.
''',encoding='utf-8')
    write(output/'VISUAL_REVIEW_REQUIRED.json',dict(status='ACTUAL_VIEWING_PENDING',required_images=review,
        fixed_contrast_boards=39,fixed_parent_timelines=9,actual_observations=[],
        no_automatic_visual_pass=True,display_transforms_do_not_modify_native_artifacts=True))


def model_card(resources,root,output,decision):
    text=f'''# Private C3 model card and concise research brief

Candidate: fresh C3, original 937,221-parameter block-causal Transformer, four layers, width128, four heads, FFN512, 512 FSQ symbols. Codec: qualified R4, original 1,293,254 parameters, fully frozen. Precision FP32; training dropout0.1, evaluation dropout0; MATH SDPA, deterministic pinned production runtime. The retained trajectory is fixed at 8,192 global updates, globalbatch4, 32,768 ordered source windows, with one scheduled fresh-process restore at 4,096. No older dynamics initialization or selection is used.

The experiment tests whether actual codec recovery plus the original fixed target-neighborhood emphasis improves action-conditioned prediction. The original native token/reward/end objectives, λ1 binary target-owned cell weighting, frame normalization, valid denominator, optimizer, sampler and qualification thresholds remain unchanged. Teacher forcing observes true past IDs; free-running generation observes five initial frames and its own predictions thereafter. Those information-access regimes are not equivalent.

Scientific disposition: {decision['tier']}; predictive conjunction {decision['prediction_pass']}; action conjunction {decision['action_pass']}. Presentation default: {decision['default_presentation_model']}. Both conjunctions are required to replace C0. A source-codec reconstruction pass does not establish dynamics success. Partial numerical gains do not override a failed gate.

All evidence uses the fixed exposed Partition B TRAIN material, 55 arms, 31 positive contrasts and eight null-ball contrasts. Family and root-qualified parent are grouping units, not independent frame samples. H4/H8/H16/H32 and source strata are separate. All H32 outputs are completed even after predicted end. True-code R4 reconstruction is a display/scorer diagnostic, never an autoregressive prediction bound or model feedback.

The actual demo uses the same step/reset API with one precommitted tape, producing 32 new frames. It is a scripted live-path smoke, not a human play test. The private HTML/GIF is explicitly saved replay. No claim of real-time interactive speed, arbitrary horizon stability, exact ball position/velocity/contact, or physical simulator equivalence follows.

Historical C0/C1/D2/R3/R4 outcomes are retained. Unmeasured corrected-notebook R02v2 operations and cost remain unknown and its investigation remains closed. New C3 source/provenance and quota observations are bound prospectively, without assuming free earlier allocations. The complete prior 1,512-row ledger and original274 obligations remain in force. Missing original archival documents, E1/E2/strict H32 physical qualification, first-party license, third-party attribution/rights, held-out generalization and independent replication are not silently completed.

Delivery is private research only. No official KAUST affiliation, from-scratch architectural authorship, external benchmark or held-out performance claim is authorized. Simulusion MIT notice and upstream provenance remain; no source ROM is distributed. Public rights clearance and publication are separate. No C4, R5, new source, candidate search, threshold revision or additional training follows from this stage.

Use the complete saved scientific report and final terminal supplement for exact measured results, resources, per-case evidence and remaining limitations. Until actual image review and local delivery are sealed, the documentary stage remains pending rather than fully closed.
'''
    (output/'MODEL_CARD_AND_RESEARCH_BRIEF_EN.md').write_text(text,encoding='utf-8')
    claim=('Trained and evaluated a bounded action-conditioned discrete video world model with a qualified frozen codec; '+
        'achieved both preregistered predictive and action-response conjunctions on exposed TRAIN.' if decision['tier']=='BOTH_PASS' else
        'Implemented, trained and audited a bounded action-conditioned video world model; reported its measured negative or partial dynamics outcome and preserved the qualified codec.')
    (output/'PRIVATE_PRESENTATION_LANGUAGE_DRAFT_EN.md').write_text('# Conditional private presentation language\n\n'+claim+
        '\n\nThis is a draft, not an edit to a CV, public README, SOP or repository publication. No independent generalization, official affiliation, architecture invention or third-party authorship claim.\n',encoding='utf-8')

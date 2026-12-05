"""Prospective fixed C4 qualification on sealed forecasts, never a new search.

The untouched C3 producer/Session supply the actual new terminal outputs.
The zero comparator is the actual sealed C3 final, not a rerun. This scorer
keeps C3's original full-precision bounds distinct from C4's new guards.
"""
from pathlib import Path
from ..c3.contract import absolute, fp, read, write


def produce(resources, model, codec, bridge, meter, output):
    from ..c3.evaluation import produce as native
    return native(resources, model, codec, bridge, meter, output, 'final')


def _predictions(bridge, directories):
    import numpy as np
    predictions, ids, manifests = {}, {}, {}
    expected = {(a['root_id'], a['parent'], a['arm']) for a in bridge.registry['evaluation_arms']}
    for label, directory in directories.items():
        manifest = read(directory/'CHECKPOINT_EVALUATION.json')
        if (len(manifest['generated']) != 55
                or {(a['root_id'],a['parent'],a['arm']) for a in manifest['generated']} != expected):
            raise ValueError('All original55 source-defined arms, no substitution')
        for arm in manifest['generated']:
            path = directory/arm['path']
            if fp(path) != arm['identity']:
                raise ValueError('Exact native neural forecast bytes')
            with np.load(path, allow_pickle=False) as data:
                key = (label,arm['root_id'],arm['parent'],arm['arm'])
                predictions[key] = data['frames'][0].copy()
                ids[key] = data['tokens'][0].astype(np.int64)
                if (predictions[key].shape != (32,3,64,64) or ids[key].shape != (32,64)
                        or data['supplied_actions'].tolist() != bridge.action_driver(arm)):
                    raise ValueError('Every H32 frame/ID and exactly supplied native action tape')
        manifests[label] = manifest
    return predictions, ids, manifests


def score(resources, bridge, baseline_directory, final_directory, output):
    import numpy as np
    from ..d2c2.evaluation import ordinary, paired_case, summarize_rows, c2_decision
    from .execution_contracts import qualification
    output = Path(output)
    output.mkdir()
    directories = dict(initial=Path(baseline_directory), final=Path(final_directory))
    predictions, generated_ids, manifests = _predictions(bridge, directories)
    if (manifests['initial']['model_state_sha'] != resources['C3_warm_state_sha256']
            or manifests['initial']['codec_state_sha'] != manifests['final']['codec_state_sha']
            or manifests['final']['codec_state_sha'] != resources['codec_state_sha']):
        raise ValueError('C4 zero comparator is exact actual C3 final with the same frozen R4')
    with np.load(absolute(resources['R4_source_reconstructions_path']), allow_pickle=False) as source:
        true_images = {int(i): x for i,x in zip(source['owner_indices'],source['frames'])}
    ordinary_rows, paired_rows, change_rows, seam_rows, prefix_rows = [], [], [], [], []
    for arm in bridge.registry['evaluation_arms']:
        rid,parent,a = arm['root_id'],arm['parent'],arm['arm']
        past = bridge.observed(arm)['observed_owner_indices']
        future = bridge.source_owners(arm)
        stream = bridge.data.streams['|'.join(map(str,(rid,'BRANCH',parent,a)))]
        raw = bridge.data.frames([past[-1]])['rgb'][0]
        same = true_images[past[-1]]
        boundary = next((j+1 for j,value in enumerate(stream['labels']['rewards']) if value),None)
        for h in (4,8,16,17,22,32):
            owner = future[h-1]
            target = bridge.data.frames([owner])['rgb'][0]
            masks = bridge.data.eval_masks(owner)
            masks = {k:masks[k] for k in ('ball','player','opponent','background')}
            valid = bool(stream['valid'][h-1])
            methods = dict(raw_RGB_copy=raw,same_code_copy=same)
            methods.update({k:predictions[k,rid,parent,a][h-1] for k in directories})
            if h == 8:
                methods['R4_true_code'] = true_images.get(owner)
            for method,image in methods.items():
                values = ordinary(target,image,masks) if valid and image is not None else {
                    k:None for k in (*masks,'whole_image')}
                row = dict(**arm,family_id=bridge.data.records[owner]['family_id'],method=method,h=h,
                    source_valid=valid,source_score_regime='AT_OR_AFTER_SCORE'
                    if boundary is not None and h>=boundary else 'PRE_SCORE',**values)
                (seam_rows if h in (17,22) else ordinary_rows).append(row)
        source_ids = np.asarray(bridge.tokens[future],np.int64)
        past_grid = np.asarray(bridge.tokens[[past[-1]]],np.int64)
        previous_source = np.concatenate((past_grid,source_ids[:-1]))
        for method in directories:
            forecast = generated_ids[method,rid,parent,a]
            previous_generated = np.concatenate((past_grid,forecast[:-1]))
            for j in range(32):
                h = j+1
                valid = bool(stream['valid'][j]) and (j==0 or bool(stream['valid'][j-1]))
                changed, generated = source_ids[j]!=previous_source[j],forecast[j]!=previous_generated[j]
                hit = forecast[j] == source_ids[j]
                row = dict(**arm,family_id=bridge.data.records[future[j]]['family_id'],method=method,h=h,
                    source_valid=valid,source_score_regime='AT_OR_AFTER_SCORE'
                    if boundary is not None and h>=boundary else 'PRE_SCORE',
                    comparable_cells=64 if valid else 0,correct=int(hit.sum()) if valid else None,
                    source_changed=int(changed.sum()) if valid else None,
                    changed_correct=int((hit&changed).sum()) if valid else None,
                    persistent_correct=int((hit&~changed).sum()) if valid else None,
                    generated_changed=int(generated.sum()) if valid else None,
                    change_TP=int((generated&changed).sum()) if valid else None,
                    change_FP=int((generated&~changed).sum()) if valid else None,
                    change_FN=int((~generated&changed).sum()) if valid else None,
                    change_TN=int((~generated&~changed).sum()) if valid else None,
                    exact_grid_repeat=bool(np.array_equal(forecast[j],previous_generated[j])),
                    hamming=int((forecast[j]!=source_ids[j]).sum()) if valid else None)
                change_rows.append(row)
    for unit in bridge.units:
        case = unit['case']
        rid,parent,h = case['root_id'],case['parent'],case['h']
        names = case['pair'].split('_vs_')
        arms = [dict(root_id=rid,parent=parent,arm=a) for a in names]
        observed = [bridge.observed(a) for a in arms]
        future = [bridge.source_owners(a) for a in arms]
        source_a,source_b = bridge.data.frames([future[0][h-1],future[1][h-1]])['rgb']
        roi = np.zeros((64,64),bool)
        roi.flat[unit['evaluation_source_ball_indices']] = True
        streams = [bridge.data.streams['|'.join(map(str,(rid,'BRANCH',parent,a)))] for a in names]
        valid = bool(streams[0]['valid'][h-1] and streams[1]['valid'][h-1]
            and (case['score_boundary'] is None or h<case['score_boundary']))
        methods = dict(raw_RGB_copy=tuple(bridge.data.frames([a['observed_owner_indices'][-1]])['rgb'][0]
            for a in observed),same_code_copy=tuple(true_images[a['observed_owner_indices'][-1]] for a in observed),
            R4_true_code=(true_images[future[0][h-1]],true_images[future[1][h-1]]))
        methods.update({k:tuple(predictions[k,rid,parent,a][h-1] for a in names) for k in directories})
        for method,(a,b) in methods.items():
            row = dict(**paired_case(source_a,source_b,a,b,case,roi,valid),method=method)
            row['generated_to_source_magnitude_ratio'] = (row['generated_contrast']/row['true_contrast']
                if row.get('true_contrast') else None)
            paired_rows.append(row)
        actions = [bridge.action_driver(a) for a in arms]
        d = next((j+1 for j,(a,b) in enumerate(zip(*actions)) if a!=b),None)
        shared = (observed[0]['observed_owner_indices']==observed[1]['observed_owner_indices']
            and observed[0]['historical_actions']==observed[1]['historical_actions'])
        before = 32 if d is None else d-1
        for method in directories:
            same_ids = np.array_equal(generated_ids[method,rid,parent,names[0]][:before],
                generated_ids[method,rid,parent,names[1]][:before])
            same_pixels = np.array_equal(predictions[method,rid,parent,names[0]][:before],
                predictions[method,rid,parent,names[1]][:before])
            prefix_rows.append(dict(**case,method=method,same_observed_history=shared,
                first_differing_supplied_action_h=d,prefix_compared_frames=before,
                exact_generated_prefix_IDs=bool(same_ids),exact_decoded_prefix_RGB=bool(same_pixels),
                registered_event_h=h,native_target_observation=h+4,native_action_index=h+3,
                no_learned_controllability_claim=True))
            if shared and before and (not same_ids or not same_pixels):
                raise ValueError('Deterministic common-history same-action prefix violated')
    summaries = {k:summarize_rows(ordinary_rows,paired_rows,k) for k in
        ('raw_RGB_copy','same_code_copy','R4_true_code','initial','final')}
    membership = True
    for method in directories:
        n = sum(r['method']==method and r['h']==8 and r['source_valid']
            and r['source_score_regime']=='PRE_SCORE' and r['ball'] is not None for r in ordinary_rows)
        p = sum(r['method']==method and r['source_kind']=='POSITIVE_SOURCE_ANCHOR'
            and r.get('matched_MAE') is not None for r in paired_rows)
        q = sum(r['method']==method and r['source_kind']=='PURE_NO_BALL_EFFECT'
            and r.get('false_effect') is not None for r in paired_rows)
        membership &= n==55 and p==31 and q==8
    historical = read(absolute(resources['C3_original_summary_path']))
    for method in ('raw_RGB_copy','same_code_copy','R4_true_code'):
        for key in ('ball','player','opponent','background','whole_image','matched_MAE',
                    'assignment_gain','signed_effect_improvement','null_false_effect'):
            if summaries[method][key] != historical[method][key]:
                raise ValueError('Original source/control endpoint changed: '+method+'/'+key)
    for key in ('ball','player','opponent','background','whole_image','matched_MAE',
                'assignment_gain','signed_effect_improvement','null_false_effect'):
        if summaries['initial'][key] != historical['final'][key]:
            raise ValueError('Reused zero comparator is not the actual exact C3 terminal endpoint: '+key)
    core = read(absolute(resources['core_path']))
    original_bounds = read(absolute(resources['C3_original_bounds_path']))['bounds']
    native_tier = c2_decision(summaries['final'],historical['initial'],
        summaries['raw_RGB_copy'],summaries['same_code_copy'],core['references']['final'],
        membership_verified=membership,technical_complete=True)
    gate = qualification(summaries['final'],original_bounds,historical['final'],
        support_complete=bool(membership),integrity_complete=True,full_fit=True,
        delivery_complete=False,c0_reference=core['references']['final'])
    if (gate['original_A8_tier'] != native_tier['tier']
            or gate['original_predictive_pass'] != native_tier['prediction_pass']
            or gate['original_action_pass'] != native_tier['action_pass']):
        raise ValueError('C4 must preserve the exact original A8 formulas, supports and seven-tier classification')
    gate.update(candidate='C4', codec='R4', original_native_A8=native_tier,
        original_A8_bounds=original_bounds, reused_C3_baseline=True,
        new_terminal_H32_requests=55, new_teacher_windows=80,
        pending_actual_demo_saved_verifier_and_visual_delivery=True,
        actual_default_presentation_model='C0', result_not_yet_final_adoption=True)
    for name,value in [('ORDINARY_METRICS',dict(rows=ordinary_rows)),
        ('PAIRED_METRICS',dict(rows=paired_rows)),('SOURCE_CHANGE_DIAGNOSTICS',dict(rows=change_rows)),
        ('REPRIME_SEAM_METRICS',dict(rows=seam_rows)),('COMMON_PREFIX_AND_ACTION_CLOCK',dict(rows=prefix_rows)),
        ('SUMMARY',summaries),('C4_SCIENTIFIC_QUALIFICATION',gate)]:
        write(output/(name+'.json'),value)
    return gate

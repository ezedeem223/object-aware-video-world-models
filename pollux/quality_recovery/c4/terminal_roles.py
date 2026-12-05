"""Exactly one C4 terminal evaluation and real scripted step/reset demo.

Native immutable C3 inference is reused. No new zero, C0, true-code or static
reference is generated. The already sealed C3 final supplies the comparator.
"""
from pathlib import Path
import time

from ..c3.contract import absolute,fp,read,write


def _model(resources,meter,device,root,*,safe):
    import torch
    from ..d2c2.training import state_digest
    from .runtime import build_dynamics,load_codec,assert_partition
    model=build_dynamics(resources,meter,device,warm_start=False)
    name='C4_FINAL_WEIGHTS_ONLY.pt' if safe else 'C4_FINAL.pt'
    path=Path(root)/name
    receipt=read(path.with_suffix('.receipt.json'))
    if fp(path)!=receipt['identity'] or receipt['successful_global_updates']!=8192:
        raise PermissionError('Exact completed C4 endpoint, never selected by quality')
    meter.reserve('C4_weights_only_loads' if safe else 'C4_full_checkpoint_loads')
    value=torch.load(path,map_location='cpu',weights_only=safe)
    model.load_state_dict(value if safe else value['model'],strict=True)
    model.eval()
    if state_digest(model)!=receipt['state_sha']:raise ValueError('Actual fixed terminal tensor identity')
    codec=load_codec(resources,meter,device)
    assert_partition(model,codec)
    return model,codec


def evaluation(resources,meter,bridge,device,root,output):
    from .evaluation import produce,score
    began=time.perf_counter()
    root,output=Path(root),Path(output)
    model,codec=_model(resources,meter,device,root,safe=False)
    cold=time.perf_counter()-began
    produce(resources,model,codec,bridge,meter,root/'C4_final_evaluation')
    gate=score(resources,bridge,absolute(resources['C3_baseline_evaluation_path']),
        root/'C4_final_evaluation',root/'C4_scored')
    write(output/'COLD_MODEL_LOAD.json',dict(seconds=cold,
        includes='Both full-capacity constructors, exact state loads, CUDA transfer and identities',
        cross_stage_latency_comparison='NOT_ESTABLISHED; C4 counters differ from historical C3'))
    return dict(status='C4_FIXED_8192_TERMINAL_A8_AND_WARM_GUARDS_MEASURED',
        original_A8_tier=gate['original_A8_tier'],new_H32_requests=55,new_frames=1760,
        teacher_windows=80,new_initial_requests=0,presentation_default='C0',
        actual_visual_delivery_and_saved_verification='PENDING',cold_load_seconds=cold)


def demo(resources,meter,bridge,device,root,output):
    import numpy as np
    import torch
    from ..c3.generation import Session
    from ..d2c2.training import state_digest
    root,output=Path(root),Path(output)
    model,codec=_model(resources,meter,device,root,safe=True)
    arm=bridge.registry['evaluation_arms'][0]
    observed=bridge.observed(arm);actions=bridge.action_driver(arm)
    owners=observed['observed_owner_indices']
    rgb=bridge.data.frames(owners)['rgb']
    meter.reserve('demo_H32_requests')
    with torch.no_grad():
        groups={}
        for j,owner in enumerate(owners):groups.setdefault(owner//4,[]).append((j,owner%4))
        if len(groups)>2:raise ValueError('Only the same precommitted two observed encoding calls')
        encoded={}
        for group,entries in sorted(groups.items()):
            size=min(4,22343-group*4)
            batch=np.repeat(rgb[:1],size,axis=0)
            for j,slot in entries:batch[slot]=rgb[j]
            _,ids=codec.encode(torch.as_tensor(batch,device=device,dtype=torch.float32)/255.)
            for j,slot in entries:encoded[j]=ids.reshape(size,64)[slot]
        ids=torch.stack([encoded[j] for j in range(5)])[None].to(torch.int64)
        if not np.array_equal(ids.cpu().numpy()[0],observed['ids']):
            raise ValueError('Actual live RGB prefix encoding equals the exact qualified cache')
        history=torch.tensor([observed['historical_actions']],device=device,dtype=torch.int64)
        session=Session(model,codec,ids,history,meter=meter)
        session.reset()
        if session.step_index or session.generated or session.cache.length:
            raise ValueError('Live reset actually clears all generation state before the one request')
        images,tokens=[],[]
        for action in actions:
            tick=time.perf_counter();value=session.step(int(action))
            images.append(value['frame'].cpu().numpy());tokens.append(value['tokens'].cpu().numpy())
            value['trace']['model_plus_host_transfer_seconds']=time.perf_counter()-tick
    archive=root/'C4_ACTION_TAPE_DEMO.npz'
    np.savez(archive,initial_RGB=rgb,past_actions=np.asarray(observed['historical_actions'],np.int64),
        future_actions=np.asarray(actions,np.int64),tokens=np.stack(tokens,axis=1).astype(np.uint16),
        generated_RGB=np.stack(images,axis=1))
    result=dict(status='ACTUAL_SCRIPTED_LIVE_STEP_RESET_PATH_COMPLETE',
        human_play_test=False,saved_replay_only=False,source_arm=arm,
        selection='First original fixed registered arm, no quality-based choice',
        model_state_sha=state_digest(model),codec_state_sha=state_digest(codec),
        requests=1,new_frames=32,trace=session.trace,observed_encoding_calls=len(groups),
        source_future_feedback=False,default_presentation_model='C0',
        final_adoption='PENDING_SAVED_VERIFIER_AND_ACTUAL_VISUAL_REVIEW',identity=fp(archive))
    write(root/'C4_ACTION_TAPE_DEMO.json',result)
    return result

"""Separate, unvalidated repair prototype after completed C1 failure.

Native object geometry replaces contaminated color masks. Balanced positive and
cross-frame negative ROIs target input dependence; per-frame GroupNorm preserves
feature scale. Historical C1 code and gates are not modified.
"""
import numpy as np
import torch
from torch.nn import functional as F
from pollux.offline import object_mask

CLASSES = ("ball", "player", "opponent")


def masks_from_native_boxes(rows):
    masks = []
    for row in rows:
        parts = []
        for name in CLASSES:
            box = row[name]
            if box is not None:
                if len(box) != 4 or any(type(v) is not int for v in box):
                    raise ValueError("Native object box must contain four integers")
                x0,y0,x1,y1 = box
                if not (0 <= x0 < x1 <= 160 and 34 <= y0 < y1 <= 194):
                    raise ValueError("Native object box leaves the registered Pong court")
            parts.append(object_mask(box, padding=0))
        masks.append(np.stack(parts))
    return torch.as_tensor(np.stack(masks),dtype=torch.bool)


class TrainMaskBank:
    def __init__(self, metadata):
        self.objects = {e["episode_id"]:e["raw_objects"] for e in metadata["episodes"] if e["split"] == "train"}
        self.cache = {}

    def get(self, ids, device="cpu"):
        output = []
        for episode,t in ids:
            if episode not in self.objects or type(t) is not int or not 0 <= t < len(self.objects[episode]):
                raise ValueError("Native training masks reject unknown/held-out sample IDs")
            key = (episode,t)
            if key not in self.cache:
                self.cache[key] = masks_from_native_boxes([self.objects[episode][t]])[0]
            output.append(self.cache[key])
        return torch.stack(output).to(device)


def encode_normalized(encoder, frames):
    h = frames
    for index,(conv,residual) in enumerate(zip(encoder.conv_blocks,encoder.layer_residuals)):
        h = residual(conv(h))
        # Per-frame normalization; no running statistics or added trainable state.
        h = F.group_norm(h,32,eps=1e-6)
        attention = encoder.attention_at_layer.get(index)
        if attention is not None:
            h = encoder.attentions[attention](h)
    return encoder.projection(h)


def hard_negative_masks(masks):
    if masks.dtype != torch.bool or masks.ndim != 4 or masks.shape[1] != 3:
        raise ValueError("Expected boolean native masks [B,3,H,W]")
    candidates = masks.any(0,keepdim=True).expand_as(masks)
    occupied = masks.any(1,keepdim=True)
    return candidates & ~masks & ~occupied


def class_means(error, masks):
    area = masks.sum((2,3))
    per_frame = (error[:,None]*masks).sum((2,3))/area.clamp_min(1)
    present = area > 0
    means = (per_frame*present).sum(0)/present.sum(0).clamp_min(1)
    return means,present.any(0)


def reconstruction_objective(prediction, target, masks):
    if prediction.shape != target.shape or masks.shape != (len(target),3,*target.shape[2:]):
        raise ValueError("Reconstruction/native-mask shape mismatch")
    error = (prediction-target).abs().mean(1)
    positive,present = class_means(error,masks)
    negative,_ = class_means(error,hard_negative_masks(masks))
    groups = present.sum().clamp_min(1)
    roi = ((positive+negative)*present).sum()/groups
    loss = error.mean()+roi
    return loss,{"global_l1":error.mean(),"positive_object_l1":(positive*present).sum()/groups,
                 "cross_frame_negative_l1":(negative*present).sum()/groups,
                 **{name+"_positive_l1":positive[i] for i,name in enumerate(CLASSES)}}


def load_recipe(path):
    import copy,json
    from pathlib import Path
    from pollux import ROOT
    from pollux.continuous import load_config
    base=load_config(ROOT/'configs/continuous_ae_control.json')
    expected=copy.deepcopy(base)
    expected.update(run_id='native_objective_repair_20261118_r1',variant='native_masks_balanced_negatives_groupnorm_v1',
                    foreground_schedule=[{'first_update':1,'last_update':768,'alpha':1.0}],
                    encoder_stage_groupnorm={'groups':32,'eps':1e-6,'affine':False},
                    reconstruction_objective='global L1 + equal native-object positive and cross-frame hard-negative L1 from update1',
                    primary_failure_reference='c1_continuous_20261118_r1: user-run version5 completed CONTINUOUS_CONTROL_FAIL')
    actual=json.loads(Path(path).read_text(encoding='utf-8'))
    if actual!=expected:raise ValueError('Native-objective frozen repair recipe differs')
    return actual


def experiment_identity(data,config,contract,trace):
    from pathlib import Path
    import hashlib
    from pollux import ROOT,UPSTREAM_SHA
    from pollux.checkpoint import sha256
    cfg=load_recipe(config)
    if (sha256(data)!=cfg['dataset_sha256'] or sha256(contract)!=cfg['validation_contract_sha256']
            or sha256(trace)!=cfg['reference_trace_sha256']):raise ValueError('Native repair data/contract/trace mismatch')
    files=[*ROOT.glob('pollux/*.py'),*ROOT.glob('pollux/continuous/*.py'),*ROOT.glob('pollux/objective_repair/*.py'),
           ROOT/'scripts/native_objective_control_gpu.py',ROOT/'scripts/readiness_evaluation.py']
    normalized=lambda p:hashlib.sha256(Path(p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    return {'stage':'continuous_ae_control','variant':cfg['variant'],'upstream_sha':UPSTREAM_SHA,
            'dataset_sha256':sha256(data),'initial_checkpoint_sha256':cfg['initial_checkpoint_sha256'],
            'config_sha256_lf':normalized(config),'base_config_sha256_lf':normalized(ROOT/'configs/continuous_ae_control.json'),
            'validation_contract_sha256':sha256(contract),'reference_trace_sha256':sha256(trace),
            'source_sha256_lf':{p.relative_to(ROOT).as_posix():normalized(p) for p in sorted(files)}}


def update_native(model,optimizer,batch,step,cfg,mask_bank):
    from pollux.continuous import active_named_parameters
    optimizer.zero_grad(set_to_none=True)
    masks=mask_bank.get(batch['sample_ids'],model.device)
    z=encode_normalized(model.encoder,batch['observations'][:,0])
    prediction=model.decoder(z)
    loss,parts=reconstruction_objective(prediction,batch['observations'][:,0],masks)
    parameters=[p for _,p in active_named_parameters(model)]
    if [id(p) for g in optimizer.param_groups for p in g['params']]!=[id(p) for p in parameters]:raise ValueError('Native repair optimizer ownership differs')
    if not torch.isfinite(loss):raise ValueError('Native repair nonfinite loss')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(parameters,10,error_if_nonfinite=True)
    if not torch.isfinite(norm) or norm<=0:raise ValueError('Native repair invalid gradient')
    optimizer.step()
    if not torch.stack([torch.isfinite(p).all() for p in parameters]).all():raise ValueError('Native repair nonfinite parameters')
    return {'update':step,'loss':float(loss.detach()),'gradient_norm':float(norm),'lr':optimizer.param_groups[0]['lr'],
            'foreground_alpha':1.0,'latent_variance':float(z.detach().var(0).mean()),'output_variance':float(prediction.detach().var(0).mean()),
            **{k:float(v.detach()) for k,v in parts.items()}}


@torch.inference_mode()
def evaluate_native(model,data,contract_path,preview=None):
    import cv2
    from pathlib import Path
    from pollux.capacity import selected_validation,_object_metrics
    from pollux.continuous import rng_state,restore_rng,state_hash,BlockedEvaluator
    before,random_before=state_hash(model.state_dict()),rng_state()
    _,metadata,selected,contract=selected_validation(data,contract_path)
    frames=torch.as_tensor(np.stack([ep.observations[t] for ep,t,_ in selected]),device=model.device).float()/255
    try:
        with model.evaluating():
            z=encode_normalized(model.encoder,frames);raw=model.decoder(z);decoded=raw.clamp(0,1)
            shuffled=model.decoder(encode_normalized(model.encoder,frames.roll(1,0))).clamp(0,1)
            try:torch.testing.assert_close(shuffled,decoded.roll(1,0),rtol=1e-5,atol=1e-7)
            except AssertionError as e:raise BlockedEvaluator('Native repair changed-input evaluator parity failed') from e
        if before!=state_hash(model.state_dict()):raise BlockedEvaluator('Native repair evaluation mutated model')
        actual,predicted=frames.cpu().numpy(),decoded.cpu().numpy()
        masks={name:np.stack([object_mask(obj[name],0) for _,_,obj in selected]) for name in ('ball','player')}
        metrics=_object_metrics(actual,predicted,masks)
        metrics.update(encoder_variance_across_frames=float(z.var(0).mean()),decoded_variance_across_frames=float(raw.var(0).mean()),
                       clamped_decoded_variance_across_frames=float(decoded.var(0).mean()),unique_latent_frames=len(torch.unique(z.reshape(len(frames),-1),dim=0)),
                       sample_ids=contract['primary_sample_ids'],forward_route='native_objective_groupnorm_pre_vq',vq_metrics='N/A',shuffled_input_path_verified=True)
        family_of={e['episode_id']:e['family_id'] for e in metadata['episodes']};families={}
        for family in contract['validation_families']:
            subset=[i for i,(ep,_,_) in enumerate(selected) if family_of[ep.episode_id]==family]
            item=_object_metrics(actual[subset],predicted[subset],{k:v[subset] for k,v in masks.items()})
            item['unique_latent_frames']=len(torch.unique(z[subset].reshape(len(subset),-1),dim=0))
            item['sample_ids']=[contract['primary_sample_ids'][i] for i in subset]
            item['descriptive_concerns']=[k for k,flag in {'constant_reconstruction':item['unique_reconstructed_frames']<=1,
                  'constant_latent':item['unique_latent_frames']<=1,'zero_ball_signal':item['ball_signal_recovery']<=0,
                  'no_matched_ball_advantage':item['ball_signal_matched_minus_shuffled']<=0}.items() if flag]
            families[family]=item
        if preview:
            rows=[]
            for i,(ep,t,obj) in enumerate(selected):
                a,p=[(v[i].transpose(1,2,0)*255).astype(np.uint8) for v in (actual,predicted)]
                x0,y0,x1,y1=obj['ball'];x,y=int((x0+x1)*.2),int((y0+y1)*64/420)
                tiles=[a,p,a[max(0,y-4):y+5,max(0,x-4):x+5],p[max(0,y-4):y+5,max(0,x-4):x+5]]
                row=np.concatenate([cv2.resize(v,(128,128),interpolation=cv2.INTER_NEAREST) for v in tiles],axis=1)
                label=np.zeros((22,512,3),dtype=np.uint8);cv2.putText(label,f'{ep.episode_id} t={t}',(4,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
                rows.append(np.concatenate((label,row)))
            Path(preview).parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(preview),cv2.cvtColor(np.concatenate(rows),cv2.COLOR_RGB2BGR)):raise OSError('Native repair preview write failed')
        return metrics,{'families':families,'primary_frames':24,'optional_secondary_audit':'NOT_RUN_OPTIONAL'}
    finally:restore_rng(random_before)


def repair_decision(*args,**kwargs):
    from pollux.continuous import decision
    outcome=decision(*args,**kwargs)
    outcome['status']=outcome['status'].replace('CONTINUOUS_CONTROL_','NATIVE_OBJECTIVE_CONTROL_')
    outcome['variant']='native_masks_balanced_negatives_groupnorm_v1'
    return outcome

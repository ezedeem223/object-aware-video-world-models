"""One frozen D1 tokenizer and the pinned causal Transformer; no policy network."""
import copy
import hashlib
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from pollux import ROOT,UPSTREAM_SHA
from pollux.checkpoint import assert_equal,cpu_tree,sha256
from pollux.continuous import state_hash
from pollux.discrete_transfer import NativeDiscreteAdapter


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode());temp.replace(path)


def load_config(path):
    cfg=json.loads(Path(path).read_text(encoding='utf-8'))
    selected=json.loads((ROOT/'configs/phase3_selected_recipe_d1.json').read_text())
    if (cfg['stage']!='phase3_tf' or cfg['execution_allowed'] or cfg['approved_training_budget_seconds'] is not None
        or cfg['model']!=selected['model'] or cfg['selected_tokenizer_sha256']!=selected['tokenizer']['quality_checkpoint_sha256']
        or cfg['upstream_sha']!=UPSTREAM_SHA or cfg['seed']!=20261117 or cfg['target_updates']!=4000
        or cfg['batch_size']!=8 or cfg['context_transitions']!=20 or cfg['positions']!=356
        or cfg['world_size']!=1 or cfg['precision']!='FP32' or cfg['autoencoder_optimizer_updates']!=0
        or cfg['use_amp'] or cfg['compile'] or cfg['locked_test_access'] or cfg['action_size']!=6):
        raise ValueError('Phase3 fixed recipe or selected native tokenizer mismatch')
    if cfg['validation_updates']!=[0,250,500,1000,2000,3000,4000] or cfg['loss_weights']!={'token':1.,'reward':1.,'termination':1.}:
        raise ValueError('Phase3 declared endpoint, objective or selection schedule differs')
    expected={'name':'AdamW','lr':1e-4,'matrix_weight_decay':.01,'other_weight_decay':0.,'betas':[.9,.999],
              'eps':1e-8,'amsgrad':False,'foreach':None,'maximize':False,'capturable':False,'differentiable':False,'fused':None}
    if cfg['optimizer']!=expected or cfg['scheduler'] is not None or cfg['scaler'] is not None:
        raise ValueError('Phase3 effective AdamW options differ')
    return cfg


def tf_hash(model):
    return state_hash({'transformer.'+name:value for name,value in model.transformer.state_dict().items()})


def codec_hash(model):
    return state_hash({name:value for name,value in model.state_dict().items() if not name.startswith('transformer.')})


class Phase3Model(NativeDiscreteAdapter):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.encoder.requires_grad_(False);self.decoder.requires_grad_(False)
        self.transformer.requires_grad_(True)
        self.train(True)

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval();self.decoder.eval()
        self.encoder.requires_grad_(False);self.decoder.requires_grad_(False)
        return self

    def assert_frozen_mode(self):
        if any(m.training for root in (self.encoder,self.decoder) for m in root.modules()):
            raise ValueError('Phase3 tokenizer must stay in eval after parent.train')
        if any(p.requires_grad or p.grad is not None for root in (self.encoder,self.decoder) for p in root.parameters()):
            raise ValueError('Phase3 tokenizer received trainable parameters/gradients')
        if self.encoder.quantizer.restart_dead_codes_after!=0.0:raise ValueError('Phase3 hidden codebook revival')


def load_model(checkpoint,cfg,device='cpu'):
    if sha256(checkpoint)!=cfg['selected_tokenizer_sha256']:raise ValueError('Phase3 requires accepted D1/768, never recovery770')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['progress']!={'discrete_ae':768,'prior_continuous_ae':768,'transformer':0} or saved['config']['model']!=cfg['model']:
        raise ValueError('Phase3 wrong D1 stage, shape or progress')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed']);model=Phase3Model(cfg['model'])
    model.load_state_dict(saved['model'],strict=True);assert_equal(cpu_tree(model.state_dict()),saved['model'])
    if tf_hash(model)!=cfg['TF0_prefixed_state_sha256']:raise ValueError('Phase3 random TF0 provenance differs')
    model.to(device);model.assert_frozen_mode()
    return model


def new_optimizer(model,cfg):
    from simulusion.models.iris_agent import IRISAgent
    groups=IRISAgent._decay_param_groups(model.transformer,cfg['optimizer']['matrix_weight_decay'])
    names={id(p):n for n,p in model.transformer.named_parameters()}
    for group in groups:
        group['name']='matrix_decay' if group['weight_decay'] else 'no_decay'
        group['params']=sorted(group['params'],key=lambda p:names[id(p)])
    ids=[id(p) for group in groups for p in group['params']]
    if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in model.transformer.parameters()}:
        raise ValueError('Phase3 TF-only optimizer membership is not exact-once')
    options={k:v for k,v in cfg['optimizer'].items() if k not in ('name','matrix_weight_decay','other_weight_decay')}
    options['betas']=tuple(options['betas'])
    return torch.optim.AdamW(groups,**options)


def optimizer_contract(model,opt):
    names={id(p):n for n,p in model.transformer.named_parameters()}
    return [{'name':g['name'],'lr':g['lr'],'weight_decay':g['weight_decay'],'betas':list(g['betas']),'eps':g['eps'],
             'parameters':[{'name':names[id(p)],'shape':list(p.shape)} for p in g['params']]} for g in opt.param_groups]


def valid_mask(batch):
    boundary=batch['terminated'].bool()|batch['truncated'].bool()
    before=F.pad(boundary.long().cumsum(1)[:,:-1],(1,0))
    mask=before==0
    if 'padding_mask' in batch:mask=mask&batch['padding_mask'].bool()
    if not mask.any():raise ValueError('Phase3 batch has no valid transition')
    return mask


def losses(model,batch,cfg):
    model.assert_frozen_mode();tokens=batch['tokens'];actions=batch['actions']
    if tokens.dtype!=torch.long or actions.dtype!=torch.long or tokens.shape[1:]!=(21,16) or actions.shape[1:]!=(20,):
        raise ValueError('Phase3 expects long tokens[B,21,16] and actions[B,20]')
    logits,reward,end=model.transformer(tokens,actions)
    if logits.shape!=(len(tokens),20,16,64):raise ValueError('Phase3 wrong causal output shape')
    targets=tokens[:,1:];valid=valid_mask(batch)
    ce=F.cross_entropy(logits.reshape(-1,64),targets.reshape(-1),reduction='none').reshape_as(targets)
    reward_labels=batch['rewards'].sign().long()+1
    reward_ce=F.cross_entropy(reward.reshape(-1,3),reward_labels.reshape(-1),reduction='none').reshape_as(actions)
    end_ce=F.cross_entropy(end.reshape(-1,2),batch['terminated'].long().reshape(-1),reduction='none').reshape_as(actions)
    token_sum=(ce*valid[:,:,None]).sum();n=valid.sum();token_mean=token_sum/(n*16)
    r=(reward_ce*valid).sum()/n;e=(end_ce*valid).sum()/n
    total=token_mean+r+e
    return total,{'token_NLL':token_mean,'reward_CE':r,'termination_CE':e,'token_NLL_sum':token_sum,
                  'valid_tokens':n*16,'valid_transitions':n,'correct_tokens':((logits.argmax(-1)==targets)&valid[:,:,None]).sum(),
                  'logits':logits,'token_CE':ce,'valid':valid}


def update(model,opt,batch,cfg,step):
    model.train();before=codec_hash(model);opt.zero_grad(set_to_none=True)
    loss,parts=losses(model,batch,cfg)
    if not torch.isfinite(loss):raise ValueError('Phase3 nonfinite objective')
    loss.backward();params=list(model.transformer.parameters())
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):raise ValueError('Phase3 invalid TF gradients')
    norm=torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'],error_if_nonfinite=True)
    if norm<=0:raise ValueError('Phase3 zero gradient norm')
    opt.step();model.assert_frozen_mode()
    if codec_hash(model)!=before:raise ValueError('Phase3 frozen tokenizer weights/buffers mutated')
    if any(not torch.isfinite(p).all() for p in params):raise ValueError('Phase3 nonfinite TF parameters')
    return {'global_optimizer_step':step,'loss':float(loss.detach()),'token_NLL':float(parts['token_NLL'].detach()),
            'reward_CE':float(parts['reward_CE'].detach()),'termination_CE':float(parts['termination_CE'].detach()),
            'valid_tokens':int(parts['valid_tokens']),'gradient_norm':float(norm),'tokenizer_unchanged':True}

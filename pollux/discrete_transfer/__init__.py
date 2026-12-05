"""D1 normalized discrete adapter and one frozen staged optimization recipe."""
import json
from pathlib import Path
import numpy as np
import torch
from pollux import ROOT,UPSTREAM_SHA
from pollux.model import VideoWorldModel
from pollux.checkpoint import sha256,cpu_tree,assert_equal,atomic_json
from pollux.continuous import state_hash,rng_state,restore_rng
from pollux.objective_repair import encode_normalized,reconstruction_objective

STAGE='native_discrete_transfer'
FORMAT='pollux.discrete_transfer.v1'


def load_config(path):
    cfg=json.loads(Path(path).read_text(encoding='utf-8'))
    base=json.loads((ROOT/'configs/native_objective_control.json').read_text())
    if (cfg['stage']!=STAGE or cfg['execution_allowed'] or cfg['approved_training_budget_seconds'] is not None
            or cfg['main_training'] or cfg['phase3_execution_allowed'] or cfg['transformer_updates']!=0
            or cfg['precision']!='FP32' or cfg['world_size']!=1 or cfg['batch_size']!=32
            or cfg['target_updates']!=768 or cfg['primary_endpoint_update']!=768 or cfg['model']!=base['model']
            or cfg['seed']!=20261117 or cfg['upstream_sha']!=UPSTREAM_SHA
            or cfg['commitment_beta']!=1.0 or cfg['revival_threshold']!=0.0 or cfg['gradient_clip']!=10):
        raise ValueError('D1 frozen recipe/interlock mismatch')
    expected=[{'name':'A','first_update':1,'last_update':128,'encoder_lr':0,'decoder_lr':1e-4,'codebook_lr':1e-4},
              {'name':'B','first_update':129,'last_update':768,'encoder_lr':1e-5,'decoder_lr':1e-4,'codebook_lr':1e-4}]
    if cfg['schedule']!=expected or cfg['optimizer']!={'betas':[.9,.999],'eps':1e-8,'weight_decay':0,'amsgrad':False}:
        raise ValueError('D1 staged Adam recipe differs')
    if cfg['fit']!={'n_clusters':64,'init':'k-means++','n_init':3,'random_state':20261118,'batch_size':4096,'max_iter':100,'reassignment_ratio':0.0}:
        raise ValueError('D1 single fit recipe differs')
    if cfg['encoder_normalization']!={'groups':32,'eps':1e-6,'affine':False,'stages':4}:
        raise ValueError('D1 normalization differs')
    return cfg


class NativeDiscreteAdapter(VideoWorldModel):
    """Same state_dict schema; legacy callers explicitly dispatch to native GN."""
    def __init__(self,config):
        super().__init__(config,action_size=6)
        self.encoder.quantizer.restart_dead_codes_after=0.0
        for p in self.transformer.parameters():p.requires_grad_(False)

    def native_features(self,frames):
        return encode_normalized(self.encoder,frames)

    encode_features_native=native_features

    def quantize(self,features):
        if self.encoder.quantizer.restart_dead_codes_after!=0.0:
            raise ValueError('D1 refuses hidden forward-time codebook revival')
        return self.encoder.quantizer(features)

    def encode_discrete(self,frames):
        return self.quantize(self.native_features(frames))[1]

    def decode_discrete(self,indices):
        if indices.dtype!=torch.long or indices.ndim!=3 or indices.shape[1:]!=(4,4):
            raise ValueError('D1 indices must be long [B,4,4]')
        if indices.numel()==0 or indices.min()<0 or indices.max()>=64:raise ValueError('D1 invalid index')
        return self.decoder(self.encoder.quantizer.decode_indices(indices)).clamp(0,1)

    def reconstruct_discrete(self,frames):
        features=self.native_features(frames)
        quantized,indices,losses=self.quantize(features)
        return self.decoder(quantized),indices,dict(losses,latent=features,quantized=quantized)

    @torch.no_grad()
    def encode(self,frames):
        with self.evaluating():return self.encode_discrete(frames).reshape(len(frames),16)

    def decode(self,tokens):
        return self.decode_discrete(tokens.reshape(len(tokens),4,4))

    def autoencoder_loss(self,*args,**kwargs):
        raise RuntimeError('D1 requires native TRAIN-mask batch loss; legacy AE loss is disabled')


def load_model(initial,cfg,centers=None,device='cpu'):
    if sha256(initial)!=cfg['initial_checkpoint_sha256']:raise ValueError('D1 continuous checkpoint SHA differs')
    saved=torch.load(initial,map_location='cpu',weights_only=True)
    if (saved['stage']!='continuous_ae_control' or saved['progress']!={'continuous_ae':768,'transformer':0}
            or saved['config'].get('variant')!='native_masks_balanced_negatives_groupnorm_v1'
            or saved['config']['model']!=cfg['model']):raise ValueError('D1 requires final successful native continuous weights')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed']);model=NativeDiscreteAdapter(cfg['model'])
    model.load_state_dict(saved['model'],strict=True)
    assert_equal(cpu_tree(model.state_dict()),saved['model'])
    if model.encoder.quantizer.commitment_weight!=cfg['commitment_beta']:raise ValueError('D1 effective beta differs')
    if centers is not None:
        value=torch.as_tensor(centers,dtype=torch.float32)
        if value.shape!=(64,64) or not torch.isfinite(value).all() or len(torch.unique(value,dim=0))!=64:
            raise ValueError('D1 invalid centroids')
        with torch.no_grad():model.encoder.quantizer.codebook.weight.copy_(value)
        assert torch.equal(model.encoder.quantizer.codebook.weight,value)
    return model.to(device)


def parameter_groups(model):
    groups={name:[] for name in ('encoder','decoder','codebook')}
    for name,p in model.named_parameters():
        if name.startswith('encoder.quantizer.'):
            if name!='encoder.quantizer.codebook.weight':raise ValueError('D1 unexpected quantizer parameters')
            groups['codebook'].append((name,p))
        elif name.startswith('encoder.'):groups['encoder'].append((name,p))
        elif name.startswith('decoder.'):groups['decoder'].append((name,p))
    return groups


def apply_stage(model,optimizer,next_update):
    if not 1<=next_update<=770:raise ValueError('D1 counter outside declared trajectory/recovery')
    stage='A' if next_update<=128 else 'B'
    model.train();model.transformer.eval()
    for p in model.transformer.parameters():p.requires_grad_(False);p.grad=None
    groups=parameter_groups(model)
    if len(optimizer.param_groups)!=3:raise ValueError('D1 expected exactly three Adam groups')
    for g in optimizer.param_groups:
        name=g['name']
        if [id(p) for p in g['params']]!=[id(p) for _,p in groups[name]]:raise ValueError('D1 optimizer ownership differs')
        g['lr']=0.0 if name=='encoder' and stage=='A' else (1e-5 if name=='encoder' else 1e-4)
        for _,p in groups[name]:
            p.requires_grad_(name!='encoder' or stage=='B')
            if not p.requires_grad:p.grad=None
    return stage


def new_optimizer(model,cfg):
    params=[{'name':name,'params':[p for _,p in values],'lr':0.0 if name=='encoder' else 1e-4}
            for name,values in parameter_groups(model).items()]
    options=dict(cfg['optimizer']);options['betas']=tuple(options['betas'])
    optimizer=torch.optim.Adam(params,**options);apply_stage(model,optimizer,1)
    return optimizer


def load_centers(path,receipt,cfg):
    record=json.loads(Path(receipt).read_text(encoding='utf-8'))
    if record['centroids_sha256']!=sha256(path) or record['dataset_sha256']!=cfg['dataset_sha256'] or record['continuous_checkpoint_sha256']!=cfg['initial_checkpoint_sha256']:
        raise ValueError('D1 centroid fit provenance mismatch')
    value=torch.load(path,map_location='cpu',weights_only=True)
    if (value['format']!='pollux.d1.centroids.v1' or value['data_sha256']!=cfg['dataset_sha256']
            or value['continuous_checkpoint_sha256']!=cfg['initial_checkpoint_sha256']
            or value['train_frame_ids_sha256']!=record['train_frame_ids_sha256']
            or record['frames']!=6144 or record['vectors']!=98304):
        raise ValueError('D1 centroid payload/recipe mismatch')
    if any(record['fit']['parameters'][key]!=expected for key,expected in cfg['fit'].items()):
        raise ValueError('D1 fitted algorithm parameters differ')
    return value['centroids']


def optimizer_contract(model,optimizer):
    names={id(p):name for name,p in model.named_parameters()}
    return [{'name':g['name'],'lr':g['lr'],'betas':list(g['betas']),'eps':g['eps'],'weight_decay':g['weight_decay'],
             'amsgrad':g['amsgrad'],'parameters':[{'name':names[id(p)],'shape':list(p.shape)} for p in g['params']]}
            for g in optimizer.param_groups]


def update(model,optimizer,batch,step,cfg,bank):
    stage=apply_stage(model,optimizer,step);optimizer.zero_grad(set_to_none=True)
    frames=batch['observations'][:,0];masks=bank.get(batch['sample_ids'],model.device)
    book=model.encoder.quantizer.codebook.weight
    before=book.detach().clone()
    reconstruction,indices,parts=model.reconstruct_discrete(frames)
    if not torch.equal(before,book):raise ValueError('D1 quantizer forward mutated book weights')
    recon,objects=reconstruction_objective(reconstruction,frames,masks)
    loss=recon+parts['vq_loss']
    if not torch.isfinite(loss):raise ValueError('D1 nonfinite loss')
    loss.backward()
    active=[p for g in optimizer.param_groups for p in g['params'] if p.requires_grad]
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in active):raise ValueError('D1 missing/nonfinite active gradient')
    norm=torch.nn.utils.clip_grad_norm_(active,10,error_if_nonfinite=True)
    if norm<=0:raise ValueError('D1 zero gradient norm')
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in active):raise ValueError('D1 nonfinite optimizer result')
    if torch.equal(before,book):raise ValueError('D1 optimizer did not change codebook')
    return {'update':step,'stage':stage,'loss':float(loss.detach()),'reconstruction_loss':float(recon.detach()),
            'vq_loss':float(parts['vq_loss'].detach()),'gradient_norm':float(norm),
            'used_codes':int(indices.unique().numel()),'quantization_mse':float((parts['latent']-parts['quantized']).detach().square().mean()),
            'codebook_optimizer_delta_rms':float((book.detach()-before).square().mean().sqrt()),
            'lrs':{g['name']:g['lr'] for g in optimizer.param_groups},**{k:float(v.detach()) for k,v in objects.items()}}


def identity(data,config,contract,trace,centers,fit_receipt):
    import hashlib
    cfg=load_config(config)
    for path,key in ((data,'dataset_sha256'),(contract,'validation_contract_sha256'),(trace,'reference_trace_sha256')):
        if sha256(path)!=cfg[key]:raise ValueError('D1 input contract differs: '+key)
    files=[*ROOT.glob('pollux/*.py'),*ROOT.glob('pollux/continuous/*.py'),*ROOT.glob('pollux/objective_repair/*.py'),
           *ROOT.glob('pollux/discrete_transfer/*.py'),ROOT/'scripts/d1_transfer_gpu.py',ROOT/'scripts/readiness_evaluation.py']
    normalized=lambda p:hashlib.sha256(Path(p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    return {'stage':STAGE,'dataset_sha256':sha256(data),'initial_checkpoint_sha256':cfg['initial_checkpoint_sha256'],
            'config_sha256_lf':normalized(config),'validation_contract_sha256':sha256(contract),'reference_trace_sha256':sha256(trace),
            'centroids_sha256':sha256(centers),'fit_receipt_sha256':sha256(fit_receipt),'upstream_sha':UPSTREAM_SHA,
            'source_sha256_lf':{p.relative_to(ROOT).as_posix():normalized(p) for p in sorted(files)}}


def save(directory,model,optimizer,cfg,sampler,count,trace,ident,details):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    target=directory/f'checkpoint_d1_ae{count}_tf0.pt'
    if target.exists():raise FileExistsError('D1 immutable checkpoint already exists')
    value={'format':FORMAT,'stage':STAGE,'config':cfg,'identity':ident,'model':model.state_dict(),
           'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'device_type':model.device.type},
           'optimizer':optimizer.state_dict(),'optimizer_contract':optimizer_contract(model,optimizer),
           'progress':{'discrete_ae':count,'prior_continuous_ae':768,'transformer':0},
           'optimizer_stage':'A' if count<=128 else 'B','sampler_rng':sampler.bit_generator.state,
           'sampler_cursor_frames':count*32,'sample_chain_sha256':trace,'rng':rng_state(),'details':details,'main_training':False}
    temporary=target.with_suffix('.pt.tmp');torch.save(cpu_tree(value),temporary);temporary.replace(target)
    pointer={'file':target.name,'sha256':sha256(target),'bytes':target.stat().st_size,'stage':STAGE,'updates':count,
             'user_budget_seconds':details.get('user_budget_seconds'),'elapsed_active_stage_seconds':details.get('elapsed_active_stage_seconds'),
             'terminal':details.get('terminal',False)}
    atomic_json(directory/'latest.json',pointer);return pointer


def restore(saved,model,optimizer,cfg,ident,states,reference):
    if saved.get('format')!=FORMAT or saved.get('stage')!=STAGE:raise ValueError('D1 stage/format mismatch')
    if saved['config']!=cfg or saved['identity']!=ident or saved['main_training']:raise ValueError('D1 identity/config mismatch')
    if saved['runtime']!={'torch':str(torch.__version__),'cuda':torch.version.cuda,'device_type':model.device.type}:
        raise ValueError('D1 exact resume runtime/device differs; inspect without claiming continuation')
    count=saved['progress'].get('discrete_ae')
    if type(count) is not int or not 0<=count<=770 or saved['progress']!={'discrete_ae':count,'prior_continuous_ae':768,'transformer':0}:
        raise ValueError('D1 invalid progress')
    if count>=len(states):raise ValueError('D1 missing registered continuation sampler states')
    expected=reference[count-1]['chain_sha256'] if count else '0'*64
    if saved['sampler_rng']!=states[count] or saved['sample_chain_sha256']!=expected or saved['sampler_cursor_frames']!=count*32:
        raise ValueError('D1 sampler/counter/chain mismatch')
    stage='A' if count<=128 else 'B'
    if saved['optimizer_stage']!=stage:raise ValueError('D1 optimizer stage mismatch')
    apply_stage(model,optimizer,max(1,count))
    if optimizer_contract(model,optimizer)!=saved['optimizer_contract']:raise ValueError('D1 optimizer contract mismatch')
    groups=parameter_groups(model);opt=saved['optimizer']
    expected_states=0
    for group in opt['param_groups']:
        steps=max(0,count-128) if group['name']=='encoder' else count
        for slot in group['params']:
            if steps:
                expected_states+=1
                if slot not in opt['state'] or float(opt['state'][slot]['step'])!=steps:raise ValueError('D1 Adam step mismatch')
            elif slot in opt['state']:raise ValueError('D1 inactive Adam state unexpectedly present')
    if len(opt['state'])!=expected_states:raise ValueError('D1 unexpected Adam state')
    tf=lambda weights:{n:t for n,t in weights.items() if n.startswith('transformer.')}
    if state_hash(tf(saved['model']))!=state_hash(tf(model.state_dict())):raise ValueError('D1 frozen TF differs')
    model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(opt)
    assert_equal(cpu_tree(model.state_dict()),saved['model']);assert_equal(cpu_tree(optimizer.state_dict()),opt)
    restore_rng(saved['rng'])
    sampler=np.random.Generator(np.random.PCG64());sampler.bit_generator.state=saved['sampler_rng']
    return sampler

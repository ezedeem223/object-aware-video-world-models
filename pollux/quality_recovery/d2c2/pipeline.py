"""Actual downstream entrypoints; Stage01 setup/profile grants cannot fit weights.

Only standard-library imports precede authority validation. The same fixed
production loader/steps/checkpoint/evaluator are used after a later exact
conditional grant and an explicit owner direction of Stage02. No fit runs as
part of preparing or checking this module.
"""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT=Path(__file__).resolve().parents[3]
MASTER_SHA='d492e38f48500561a8e21cf8442687b632fc3b3604cfa20584431b077a738608'
STAGE_SHA='88d0b619cd2d7120471164d35fdd423285d379c82824d28dbc4c95fb2254dc0f'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def fp(path):
    p=Path(path)
    with p.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(bytes=p.stat().st_size,sha256=sha)
def absolute(path):
    p=Path(path);return p.resolve() if p.is_absolute() else (ROOT/p).resolve()
def require(value,message):
    if not value:raise PermissionError(message)
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def validate_authority(grant,resource,phase,core_identity):
    """Pure authority checks; actual setup grants are rejected, not repurposed."""
    require(grant.get('kind')=='CONDITIONAL_RETAINED_D2_C2','Stage01 setup/GPU-profile grants do not authorize retained fitting')
    require(not grant.get('synthetic_fixture') and grant.get('status')=='GRANTED' and grant.get('raw_reply'),'Actual future owner grant required')
    require(grant.get('master_sha256')==MASTER_SHA and grant.get('stage_sha256')==STAGE_SHA,'Unchanged adopted master/stage')
    require(grant.get('Stage01_closed_accepted') is True and grant.get('owner_directed_Stage02') is True,'Owner must close Stage01 and direct Stage02')
    require(resource.get('status')=='FROZEN_COMPLETE_ACTUAL_GPU_PROFILE','Actual GPU profile and complete resource freeze are pending')
    require(grant.get('core_identity')==core_identity and resource.get('core_identity')==core_identity,'Exact core configuration identity')
    require(grant.get('accepted_source_support_identity')==resource.get('source_support_identity') and grant.get('source_support_accepted') is True,'Owner acceptance of actual source-mask support')
    require(grant.get('phases')==['stage02','stage03'] and phase in ('stage02','stage03'),'One exact conditional pipeline, not another stage')
    require(grant.get('D2_updates')==5586 and grant.get('C2_updates')==8192,'No smaller fit, additional candidate or unregistered extension')
    require(grant.get('reserved_DEV_reads')==grant.get('FINAL_reads')==grant.get('new_sources')==0,'TRAIN-only retained scope')
    require(grant.get('no_automatic_retry') is True and grant.get('D2_GO_required_before_C2') is True,'Original scientific/technical stop conditions')
    require(resource.get('device')=='cuda:0' and resource.get('precision')=='FP32' and resource.get('architecture')=='PRIMARY_FRAME_PARALLEL_FSQ','No precision/architecture fallback')
    require(resource.get('generation_budget',{}).get('demonstration_requests')==1 and grant.get('demonstration_requests')==1,'The one Master A10 demonstration must be budgeted before any retained update')


def preflight(core_path,resources_path,grant_path,phase,*,verify_inputs=False):
    for path,label in [(core_path,'core configuration'),(resources_path,'measured resource freeze'),(grant_path,'future retained grant')]:
        require(Path(path).is_file(),'Missing '+label+': '+str(path))
    core=read(core_path);resource=read(resources_path);grant=read(grant_path)
    validate_authority(grant,resource,phase,fp(core_path))
    require(grant['resource_identity']==fp(resources_path),'Exact future resource decision')
    require(core['D2_fit']['frames']==89372 and core['D2_fit']['successful_update_target']==5586 and core['C2_fit']['draws']==32768 and core['C2_fit']['successful_update_target']==8192,'Full frozen meaningful data/update budgets')
    require(core['D2']['levels']==[8,8,8] and core['C2']['input_positions']==1300 and core['C2']['width']==128 and core['C2']['layers']==4,'Full primary capacity')
    binding=read(absolute(resource['code_binding_path']))
    require(fp(absolute(resource['code_binding_path']))==resource['code_binding_identity'],'Frozen production code binding')
    for name,want in binding['files'].items():require(fp(absolute(name))==want,'Bound production code drift: '+name)
    if verify_inputs:
        for name,want in resource['input_identities'].items():require(fp(absolute(name))==want,'Admitted TRAIN input drift: '+name)
    require(resource['source_support_identity']==fp(absolute(resource['source_dir'])/'SOURCE_SUPPORT.json'),'Exact accepted support bytes')
    return core,resource,grant


class Meter:
    def __init__(self,resource,stage,out,started):
        from collections import Counter
        self.resource=resource;self.spec=resource['stages'][stage];self.out=out;self.started=started
        self.caps=self.spec['caps'];self.counts=Counter();self.log=(out/(stage+'_COUNTERS.log')).open('xb',buffering=0)
        self.allow_d2_terminal=stage=='stage02';self.allow_cache_build=stage=='stage02'
        self.allow_c2_evaluation=stage in ('stage03_head','stage03_tail');self.allow_scientific_inference=self.allow_c2_evaluation
    def check(self):
        import torch
        from scripts.d2c2_stage01_gpu import rss
        require(time.monotonic()-self.started<self.spec['wall_seconds']-self.spec['terminal_reserve_seconds'],'Retained stage deadline with shutdown reserve')
        require(rss(os.getpid())<=self.resource['host_RSS_bytes'] and torch.cuda.memory_reserved()<=self.resource['VRAM_reserved_bytes'],'Retained host/VRAM limit')
        require(sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())<=self.resource['output_bytes'],'Aggregate retained private output limit')
    def reserve(self,key,n=1):
        require(key in self.caps and self.counts[key]+n<=self.caps[key],'Exact retained operation cap '+key)
        self.counts[key]+=n;self.log.write((json.dumps(dict(counts=dict(self.counts),seconds=time.monotonic()-self.started))+'\n').encode());self.check()
    def optimizer_step(self,kind,opt):
        self.reserve(kind+'_optimizer_attempts');opt.step();self.reserve(kind+'_optimizer_successes')
    def close(self):
        self.log.close()


def configure(resource):
    # The parent checks authority before this CUDA-capable import.
    import torch
    require(os.name=='posix' and torch.cuda.is_available() and torch.cuda.device_count()==1,'One admitted Linux CUDA device; no local CPU fit fallback')
    prop=torch.cuda.get_device_properties(0)
    require('T4' in prop.name and torch.__version__==resource['runtime']['torch'] and torch.version.cuda==resource['runtime']['CUDA'],'Material profile/runtime mismatch; no implicit new profiling')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.set_per_process_memory_fraction(min(resource['VRAM_reserved_bytes']/prop.total_memory,1.),0)
    # Keep control/scalar factories on CPU, as native non-capturable AdamW
    # expects. CUDA placement is explicit for models, batches and caches.
    torch.set_default_device('cpu');torch.set_default_dtype(torch.float32)
    return torch.device('cuda:0')


def model_on_device(factory,meter,device):
    import torch
    # Preserve the registered CUDA model-initialization stream without making
    # lazy optimizer scalar creation inherit a global CUDA default.
    with torch.device(device):return factory(meter)


def run_worker(core_path,resources_path,grant_path,stage,out,started):
    phase='stage02' if stage=='stage02' else 'stage03'
    core,resource,grant=preflight(core_path,resources_path,grant_path,phase,verify_inputs=True)
    require(Path(out).resolve()==absolute(resource['output_root']),'Exact approved output namespace')
    allowed={absolute(x) for x in resource['input_identities']};output=Path(out).resolve()
    from .host_policy import verified_null_device
    import sys
    null=verified_null_device()
    def audit(event,args):
        if event.startswith('socket.') or event in ('subprocess.Popen','os.fork','os.posix_spawn'):raise PermissionError('No network or nested numerical process')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] if len(args)>2 else 0
        writes=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        require(not writes or path.is_relative_to(output) or path==null,'Bounded output plus verified null device')
        require(path.name not in ('.env','kaggle.json'),'No credentials in retained worker')
        if not writes and (path.is_relative_to(Path('/kaggle/input')) or path.is_relative_to(ROOT/'.cache')) and not path.is_relative_to(output):require(path in allowed,'No undeclared source/DEV/FINAL input')
    sys.addaudithook(audit)
    device=configure(resource)
    import random
    import numpy as np
    import torch
    from .source import Data
    from .codec import D2
    from .dynamics import C2
    from . import training as tr
    from .production import d2_terminal,build_cache,CacheData
    from .c2_evaluation import produce_checkpoint,score_saved
    out=Path(out);data=Data(absolute(resource['source_dir']));rows=read(absolute(resource['index_path']))['rows']
    registry=read(absolute(resource['evaluation_registry_path']));units=read(data.path/'EVENT_UNITS.json')['units']
    meter=Meter(resource,stage,out,started);events=(out/(stage+'_TRAINING_CURVE.log')).open('xb',buffering=0)
    hooks=[];diagnostic={};id_hist=np.zeros(512,np.int64);pending_windows=[];c2_record=None
    def on_step(cursor,value):
        success=meter.counts[('D2' if stage=='stage02' else 'C2')+'_optimizer_successes']
        row=dict(cursor=cursor,successful_updates_in_segment=success,**value,**diagnostic)
        if stage=='stage02':
            used=id_hist[id_hist>0];prob=used/used.sum() if len(used) else np.array([])
            row.update(observed_IDs=int(len(used)),cumulative_token_count=int(id_hist.sum()),entropy_bits=float(-(prob*np.log2(prob)).sum()) if len(prob) else None)
        else:
            require(not pending_windows,'Every production microbatch must consume its own metadata')
            row['draw_components']=c2_record['batches'][cursor//4-1]['component']
            row['registered_pair_units']=c2_record['batches'][cursor//4-1].get('units',[])
        events.write((json.dumps(row)+'\n').encode());diagnostic.clear();meter.check()
    try:
        torch.manual_seed(core['seed']);np.random.seed(core['seed']);random.seed(core['seed'])
        if stage=='stage02':
            require(not (out/'D2_FINAL.pt').exists(),'Exactly one retained D2 trajectory')
            model=model_on_device(D2,meter,device).train();opt=tr.optimizer(model);schedule=read(absolute(resource['D2_schedule_path']))['schedule']
            require(len(schedule)==89372 and set(schedule)==set(range(data.count)),'Exact four complete lawful FIT passes')
            def codec_observed(module,args,value):
                z=value[1].detach().cpu().numpy().reshape(-1);id_hist[:]+=np.bincount(z.astype(np.int64),minlength=512)
                digits=np.stack([(z//base)%8 for base in (1,8,64)],axis=1)
                diagnostic['end_level_scalar_observations']=diagnostic.get('end_level_scalar_observations',0)+int(((digits==0)|(digits==7)).sum())
                diagnostic['scalar_observations']=diagnostic.get('scalar_observations',0)+int(digits.size)
                return None
            hooks.append(model.register_forward_hook(codec_observed))
            cursor=tr.fit_d2(model,opt,data,schedule,meter,on_step=on_step)
            hooks.pop().remove()
            require(cursor==89372 and meter.counts['D2_optimizer_successes']==5586,'Exact retained D2 endpoint')
            tr.checkpoint(out/'D2_FINAL.pt',model,opt,cursor,'D2',dict(resource_identity=fp(resources_path),source_support_identity=resource['source_support_identity']))
            write(out/'D2_FINAL_RECEIPT.json',dict(identity=fp(out/'D2_FINAL.pt'),state_sha=tr.state_digest(model),retained_updates=5586,frames=cursor))
            gate=d2_terminal(model,data,registry,units,core['references']['true_code_reconstruction_reference'],out/'D2_terminal',meter)
            if gate['status']=='GO':build_cache(model,data,gate,out/'D2_B_cache',meter,fp(out/'D2_FINAL.pt'))
            return dict(status=gate['status'],retained_D2_updates=5586,C2_allowed=gate['status']=='GO')
        gate=read(out/'D2_terminal/D2_GATE.json');final=read(out/'D2_FINAL_RECEIPT.json')
        require(gate['status']=='GO' and fp(out/'D2_FINAL.pt')==final['identity'],'Actual fixed D2 GO before any C2 operation')
        saved=torch.load(out/'D2_FINAL.pt',map_location='cpu',weights_only=False);codec=model_on_device(D2,meter,device);codec.load_state_dict(saved['model']);codec.eval().requires_grad_(False)
        require(tr.state_digest(codec)==gate['codec_state_sha'],'Same GO D2 weights')
        cache=CacheData(data,out/'D2_B_cache',gate['codec_state_sha']);c2_record=read(absolute(resource['C2_schedule_path']));schedule=c2_record['schedule']
        require(len(schedule)==32768,'Exact frozen C2 schedule')
        torch.manual_seed(core['seed']);np.random.seed(core['seed']);random.seed(core['seed']);model=model_on_device(C2,meter,device);opt=tr.optimizer(model)
        def load_window(index):
            value=cache.window(rows[index]);pending_windows.append(value);return value
        def observe_teacher(module,args,value):
            from .losses import token_weights
            from .c2_evaluation import teacher_terms
            with torch.no_grad():
                tokens,actions,valid=args;require(tokens.shape[0]==1 and pending_windows,'Exact frozen micro1 diagnostic ownership')
                owned=pending_windows.pop(0);owned={k:v.to(device)[None] for k,v in owned.items()}
                _,ce,rc,ec=teacher_terms(value,owned);mask=owned['cell_mask']
                diagnostic['native_NLL_sum']=diagnostic.get('native_NLL_sum',0.)+float((ce*valid[...,None]).sum())
                weights=token_weights(mask,valid)
                diagnostic['weighted_NLL_sum']=diagnostic.get('weighted_NLL_sum',0.)+float((ce*weights).sum())
                diagnostic['native_valid_tokens']=diagnostic.get('native_valid_tokens',0)+64*int(valid.sum())
                diagnostic['forecast_NLL_sum']=diagnostic.get('forecast_NLL_sum',0.)+float((ce[:,4:]*valid[:,4:,None]).sum())
                diagnostic['forecast_valid_tokens']=diagnostic.get('forecast_valid_tokens',0)+64*int(valid[:,4:].sum())
                diagnostic['marked_frames']=diagnostic.get('marked_frames',0)+int((mask.any(-1)&valid).sum())
                diagnostic['marked_cells']=diagnostic.get('marked_cells',0)+int((mask&valid[...,None]).sum())
                diagnostic['marked_weight_mass']=diagnostic.get('marked_weight_mass',0.)+float((weights*mask).sum())
                diagnostic['native_reward_CE_sum']=diagnostic.get('native_reward_CE_sum',0.)+float((rc*valid).sum())
                diagnostic['native_end_CE_sum']=diagnostic.get('native_end_CE_sum',0.)+float((ec*valid).sum())
            return None
        if stage=='stage03_head':
            require(not (out/'C2_INITIAL.pt').exists(),'One exact zero-update initialization')
            tr.checkpoint(out/'C2_INITIAL.pt',model,opt,0,'C2',dict(codec_state_sha=gate['codec_state_sha'],resource_identity=fp(resources_path)))
            produce_checkpoint(model,codec,cache,rows,registry,out/'C2_initial_evaluation',meter,'initial');model.train()
            hooks.append(model.register_forward_hook(observe_teacher))
            cursor=tr.fit_c2(model,opt,load_window,schedule[:16384],meter,on_step=on_step)
            hooks.pop().remove()
            require(cursor==16384 and meter.counts['C2_optimizer_successes']==4096,'Registered C2 midpoint only')
            tr.checkpoint(out/'C2_MIDPOINT.pt',model,opt,cursor,'C2',dict(codec_state_sha=gate['codec_state_sha'],resource_identity=fp(resources_path)))
            write(out/'C2_MIDPOINT_RECEIPT.json',dict(identity=fp(out/'C2_MIDPOINT.pt'),state_sha=tr.state_digest(model),cursor=cursor,retained_updates=4096))
            return dict(status='SCHEDULED_FRESH_PROCESS_RESTORE_REQUIRED',retained_C2_updates=4096)
        mid=read(out/'C2_MIDPOINT_RECEIPT.json');require(fp(out/'C2_MIDPOINT.pt')==mid['identity'],'Exact scheduled checkpoint')
        cursor=tr.restore(out/'C2_MIDPOINT.pt',model,opt,'C2');require(cursor==16384 and tr.state_digest(model)==mid['state_sha'],'Fresh-process midpoint restoration')
        model.train();hooks.append(model.register_forward_hook(observe_teacher))
        cursor=tr.fit_c2(model,opt,load_window,schedule,meter,cursor=cursor,on_step=on_step)
        hooks.pop().remove()
        require(cursor==32768 and meter.counts['C2_optimizer_successes']==4096,'Exactly8192 total retained C2 updates')
        tr.checkpoint(out/'C2_FINAL.pt',model,opt,cursor,'C2',dict(codec_state_sha=gate['codec_state_sha'],resource_identity=fp(resources_path)))
        write(out/'C2_FINAL_RECEIPT.json',dict(identity=fp(out/'C2_FINAL.pt'),state_sha=tr.state_digest(model),retained_updates=8192,draws=32768))
        produce_checkpoint(model,codec,cache,rows,registry,out/'C2_final_evaluation',meter,'final')
        decision=score_saved(data,registry,units,out/'C2_initial_evaluation',out/'C2_final_evaluation',out/'D2_terminal',core['references']['final'],out/'C2_scored')
        # Master A10: one separately costed action-tape demonstration. This is
        # not a 56th evaluation arm or another scientific score. Its additional
        # H32/32frames/2048IDs must be explicit in the later exact grant.
        require(resource['generation_budget']['demonstration_requests']==1 and grant.get('demonstration_requests')==1,'One prospectively granted demonstration')
        from .generation import generate
        from .production import arm_ids
        arm=registry['evaluation_arms'][0];past,_,stream=arm_ids(data,arm['root_id'],arm['parent'],arm['arm'])
        initial_RGB=torch.as_tensor(data.frames(past)['rgb'])[None]
        historical=torch.tensor(data.parents[arm['root_id'],arm['parent']]['past4_actions'],dtype=torch.int64)[None]
        future=torch.tensor(stream['labels']['actions'],dtype=torch.int64)[None]
        before_demo=tr.state_digest(model)
        demo=generate(model,codec,initial_RGB,historical,future,meter,kind='scientific')
        np.savez(out/'C2_ACTION_TAPE_DEMO.npz',initial_RGB=initial_RGB.cpu().numpy(),past_actions=historical.cpu().numpy(),future_actions=future.cpu().numpy(),
                 tokens=demo['tokens'].cpu().numpy().astype(np.uint16),generated_RGB=demo['frames'].cpu().numpy())
        require(tr.state_digest(model)==before_demo,'Demonstration cannot mutate the retained final model')
        write(out/'C2_ACTION_TAPE_DEMO.json',dict(source_arm=arm,selection='first preregistered arm; never chosen by output score',
              input_RGB_frames=5,given_historical_actions=4,given_future_actions=32,new_generated_frames=32,new_IDs=2048,
              source_future_images_used=0,generated_RGB_reencoded=0,trace=demo['trace'],milestone_seconds=demo['milestone_seconds'],
              total_seconds=demo['total_seconds'],artifact_identity=fp(out/'C2_ACTION_TAPE_DEMO.npz'),separate_from_fixed_evaluation=True))
        return dict(status=decision['tier'],retained_C2_updates=8192,demonstration_requests=1,scientific_scope='TRAIN_FEASIBILITY_ONLY')
    finally:
        for hook in hooks:hook.remove()
        events.close();meter.close()

"""Existing T01-T12 runner and one disposable primary-pair profile."""
from pathlib import Path
import copy
import importlib.util
import io
import json
import random
import time
import unittest
from . import runtime as c


class Context:
    def __init__(self,meter,directory):
        import numpy as np
        import torch
        from .codec import D2
        from .dynamics import C2
        self.meter=meter;self.directory=directory;self.evidence={};self.bridge_optimizers={}
        torch.manual_seed(20261128);np.random.seed(20261128);random.seed(20261128)
        self.d2=D2(meter);self.c2=C2(meter)
        self.initial_d2=copy.deepcopy(self.d2.state_dict());self.initial_c2=copy.deepcopy(self.c2.state_dict())
        self.synthetic_rgb=torch.rand(16,3,64,64)
        self.synthetic_tokens=torch.randint(0,512,(4,21,64));self.synthetic_actions=torch.randint(0,6,(4,20))
        self.data=None;self.rows=None;self.bridge=None
        if (c.STUDY/'SOURCE_ACTIVE.json').exists():
            from .source import Data,INDEX
            self.data=Data();self.rows=c.read(INDEX)['rows']
        from . import training as tr
        self.initial_rng=tr.rng_state()
        c.output(directory/'INITIAL_SCRATCH_IDENTITIES.json',dict(D2=tr.state_digest(self.d2),C2=tr.state_digest(self.c2),seed=20261128,
                 D2_parameters=sum(x.numel() for x in self.d2.parameters()),C2_parameters=sum(x.numel() for x in self.c2.parameters()),D2_config=self.d2.config,C2_config=self.c2.config))
    def synthetic_batch(self,n):
        import torch
        return dict(tokens=self.synthetic_tokens[:n].clone(),actions=self.synthetic_actions[:n].clone(),reward_labels=torch.ones(n,20,dtype=torch.long),
                    terminated=torch.zeros(n,20,dtype=torch.long),valid=torch.ones(n,20,dtype=torch.bool),cell_mask=torch.arange(64).remainder(7).eq(0).expand(n,20,64).clone())
    def real_windows(self):
        from . import training as tr
        import torch
        from .source import frame_keys
        if self.data is None:raise ValueError('Actual permitted source inventory pending')
        rid=self.rows[0]['root_id'];selected=[r for r in self.rows if r['root_id']==rid and r['stream']=='NATURAL' and r['start'] in range(4)]
        selected=sorted(selected,key=lambda r:r['start'])
        c.require(len(selected)==4,'Four genuine overlapping native windows')
        windows=[self.data.window(r) for r in selected]
        unique=sorted({int(i) for w in windows for i in w['owner_indices']})
        allowed=set(c.read(self.data.path/'SOURCE_SUPPORT.json')['profile_indices'])
        c.require(set(unique)<=allowed and len(unique)==24,'No additional real profile inputs')
        tokens={};self.d2.eval()
        with torch.no_grad():
            for start in range(0,len(unique),4):
                ids=unique[start:start+4];_,z=self.d2.encode(torch.from_numpy(self.data.frames(ids)['rgb']).float()/255)
                for i,value in zip(ids,z.reshape(-1,64)):tokens[i]=value
        result=[tr.tensor_window(w,torch.stack([tokens[int(i)] for i in w['owner_indices']])) for w in windows]
        return windows,tr.stack_windows(result)
    def real_bridge(self):
        import torch
        from . import training as tr
        from .dynamics import C2
        c.require(self.data is not None,'Real loader required')
        profile=c.read(self.data.path/'SOURCE_SUPPORT.json')['profile_indices']
        ids=[i for i in profile if self.data.records[i]['status']=='VISIBLE'][:2]+[i for i in profile if self.data.records[i]['status']=='KNOWN_ABSENT_RGB'][:2]
        c.require(len(ids)==4,'Source fixture includes actual visible and absent masks before any model-output selection')
        raw=self.data.frames(ids)
        batch={k:torch.as_tensor(v) for k,v in raw.items()};self.d2.train();opt=tr.optimizer(self.d2)
        enc_before={k:v.clone() for k,v in self.d2.encoder.state_dict().items()};dec_before={k:v.clone() for k,v in self.d2.decoder.state_dict().items()}
        d2_receipt=tr.d2_step(self.d2,opt,batch,4,self.meter);self.bridge_optimizers['D2']=opt
        encoder_changed=any(not torch.equal(v,self.d2.encoder.state_dict()[k]) for k,v in enc_before.items())
        decoder_changed=any(not torch.equal(v,self.d2.decoder.state_dict()[k]) for k,v in dec_before.items())
        windows,c2batch=self.real_windows();first={k:v[:1] for k,v in c2batch.items()};self.c2.train();opt2=tr.optimizer(self.c2);before=tr.state_digest(self.c2)
        c2_receipt=tr.c2_step(self.c2,opt2,first,1,self.meter);self.bridge_optimizers['C2']=opt2
        self.c2.eval();self.d2.eval()
        with torch.no_grad():
            # One actual production source fixture, never a cohort score.
            from .generation import generate
            production=generate(self.c2,self.d2,torch.from_numpy(windows[0]['rgb'][:5])[None],first['actions'][:,:4],first['actions'][:,4:5],self.meter,kind='fixture')
            image=production['frames'][:,0]
        c.require(image.shape==(1,3,64,64) and torch.isfinite(image).all(),'Production ID-to-RGB bridge')
        self.bridge=dict(encoder_changed=encoder_changed,decoder_changed=decoder_changed,C2_changed=tr.state_digest(self.c2)!=before,
                         native_transitions=20,native_targets=1280,forecast_transitions=16,D2_step=d2_receipt,C2_step=c2_receipt,
                         finite_generated_RGB=True,generated_feedback='IDs directly; no re-encoding',real_profile_owner_union=24,retained_updates=0,scientific_score_computed=False)
        self.bridge['production_milestone_seconds']=production['milestone_seconds']
        return self.bridge
    def source_contract(self):
        import numpy as np
        from .source import frame_keys
        c.require(self.data is not None,'Source ownership needs completed inventory')
        units=c.read(self.data.path/'EVENT_UNITS.json')['units'];checks=[]
        for unit in units:
            case=unit['case'];arms=case['pair'].split('_vs_');windows=[]
            for arm,row_id in zip(arms,unit['rows']):
                owner=dict(self.rows[row_id],root_id=case['root_id'],parent=case['parent'],arm=arm,stream='BRANCH',start=-4)
                w=self.data.window(owner,include_rgb=False);windows.append(w)
                c.require(len(w['owner_indices'])==21 and len(w['actions'])==20 and w['valid'][unit['transition']],'Actual21/20/event mapping')
                c.require(4<=unit['transition']<20 and unit['target_observation']==case['h']+4,'Final16 target ownership')
            c.require(np.array_equal(windows[0]['owner_indices'][:5],windows[1]['owner_indices'][:5]),'Identical source-owned past5')
            c.require(np.array_equal(windows[0]['actions'][:4],windows[1]['actions'][:4]),'Identical source-owned past4 actions')
            c.require(np.array_equal(windows[0]['actions'][4+case['pulse']:],windows[1]['actions'][4+case['pulse']:]),'Actual common tail')
            checks.append(dict(root_id=case['root_id'],parent=case['parent'],pair=case['pair'],h=case['h'],transition=unit['transition'],target=unit['target_observation']))
        return dict(actual_cases=len(checks),positive=31,null=8,action_aliases=dict(UP=2,DOWN=3,NOOP=0),native_action_vocabulary=6,
                    native_transitions=20,forecast16_separate=True,checks=checks,end_labels='terminated; truncated only masks subsequent transitions')
    def schedule_contract(self):
        from .sampling import freeze
        c.require(self.data is not None,'Actual source masks required for exposure')
        units=c.read(self.data.path/'EVENT_UNITS.json')['units'];out=c.STUDY/'frozen';out.mkdir(exist_ok=True)
        return freeze(self.data,self.rows,units,out)
    def adapter_contract(self):
        import numpy as np
        from ..exploratory.c0_main_metrics import paired,ordinary,hierarchy
        c.require(self.bridge is not None,'Actual production bridge must precede backend closure')
        a=np.zeros((3,64,64),np.float32);b=a.copy();b[:,2,2]=1;mask=np.zeros((64,64),bool);mask[2,2]=True
        correct=paired(a,b,a,b,mask);swapped=paired(a,b,b,a,mask);null=paired(a,a,a,a,mask);unknown=paired(a,b,a,b,np.zeros_like(mask))
        c.require(correct['matched_MAE']==0 and correct['assignment_gain']==1 and correct['signed_effect_improvement']==1,'Actual correct/signed adapter')
        c.require(swapped['matched_MAE']==1 and swapped['assignment_gain']==-1 and swapped['signed_effect_improvement']==-1,'Actual swapped adapter')
        c.require(null['generated_contrast']==0 and unknown['status']=='SOURCE_ROI_EMPTY_UNKNOWN','Actual null/missing adapter')
        rows=[dict(family_id='a',root_id='x',parent=0,arm='UP',v=1.),dict(family_id='b',root_id='y',parent=0,arm='UP',v=0.)]
        c.require(hierarchy(rows,'v')['value']==.5,'Inherited equal family adapter')
        from .evaluation import d2_decision,c2_decision,paired_case
        support=dict(ordinary_families=9,ordinary_parents=20,positive_families=7,positive_parents=16,null_families=8)
        reference=dict(ball=.2,player=.2,opponent=.2,background=.2,whole_image=.2,matched_MAE=.2,assignment_gain=0.,signed_effect_improvement=0.,null_false_effect=0.,support=support)
        good=dict(reference,ball=0.,player=0.,opponent=0.,background=0.,whole_image=0.,matched_MAE=0.,assignment_gain=.02,signed_effect_improvement=.02)
        oracle=d2_decision(good,reference,reference,reference,membership_verified=True,technical_complete=True)
        both=c2_decision(good,reference,reference,reference,reference,membership_verified=True,technical_complete=True)
        null_failure=c2_decision(dict(good,null_false_effect=.125),reference,reference,reference,reference,membership_verified=True,technical_complete=True)
        missing=c2_decision(dict(good,ball=None),reference,reference,reference,reference,membership_verified=True,technical_complete=True)
        c.require(oracle['status']=='GO' and both['tier']=='BOTH_PASS' and null_failure['tier']=='PREDICTIVE_ONLY' and missing['tier']=='UNDERPOWERED_UNRESOLVED','Actual A5/A8 conjunction and unknown fixtures')
        censored=paired_case(a,b,a,b,dict(anchor=True),mask,source_valid=False)
        c.require(censored['false_effect'] is None and censored['status']=='SOURCE_CENSORED_UNKNOWN','Censoring is not a negative label')
        host_regression=getattr(self,'reused_host_policy',None);entry_proof=None
        if getattr(self,'control_recheck',False):
            import subprocess,sys
            driver=c.ROOT/'pollux/quality_recovery/d2c2/host_policy.py';base=self.directory/'host_policy';base.mkdir()
            host_regression={}
            for label,args in [('old',['--old']),('corrected',[])]:
                completed=subprocess.run([sys.executable,'-B','-X','utf8',str(driver),'--out',str(base/label),*args],capture_output=True,text=True,check=True,timeout=20)
                host_regression[label]=json.loads(completed.stdout)
            c.require(host_regression['old']['old_failure_reproduced'] and host_regression['corrected']['null_modes_passed']==7,'Exact null-device false positive and corrected modes')
        if getattr(self,'entry_recheck',False):
            import math,subprocess,sys,torch
            from .pipeline import validate_authority
            blocked=[]
            for name in ('SETUP.json','GPU_MIGRATION_PROFILE.json','GPU_GUARD_RECOVERY.json'):
                record=c.read(c.PREP/'owner_decisions'/name)
                try:validate_authority(record,{},'stage02',{})
                except PermissionError as error:blocked.append(dict(grant=name,reason=str(error)))
                else:raise AssertionError('A Stage01 grant admitted retained fitting')
            command=[sys.executable,'-B','-X','utf8',str(c.ROOT/'scripts/d2c2_stage01_pipeline.py'),'--phase','stage02','--check']
            actual=subprocess.run(command,capture_output=True,text=True,timeout=20)
            gate=json.loads(actual.stdout)
            c.require(actual.returncode==2 and not gate['execution_authorized'] and not gate['torch_loaded'],'Actual entry command stops before Torch/training when future resource/grant is absent')
            from .c2_evaluation import teacher_terms
            z=torch.zeros(1,2,64,512);r=torch.zeros(1,2,3);e=torch.zeros(1,2,2)
            w=dict(tokens=torch.zeros(1,3,64,dtype=torch.long),valid=torch.tensor([[True,False]]),reward_labels=torch.tensor([[1,999]]),terminated=torch.tensor([[0,999]]))
            w['tokens'][:,2]=-999
            old_failed=False
            try:torch.nn.functional.cross_entropy(z.reshape(-1,512),w['tokens'][:,1:].reshape(-1))
            except (IndexError,RuntimeError):old_failed=True
            target,ce,rc,ec=teacher_terms((z,r,e),w);valid=w['valid']
            native=float((ce*valid[...,None]).sum()/(64*valid.sum()))
            c.require(old_failed and all(torch.isfinite(x).all() for x in (ce,rc,ec)) and abs(native-math.log(512))<1e-6,'Ignored teacher labels sanitized and true denominator preserved')
            entry_proof=dict(actual_grants_rejected=blocked,actual_command=gate,old_teacher_padding_error_reproduced=True,safe_teacher_native_NLL=native,expected_log512=math.log(512),valid_tokens=64,NN_forwards=0,optimizer_calls=0)
        return dict(production_bridge=self.bridge,correct_fixture=correct,swapped_fixture=swapped,null_fixture=null,missing_fixture=unknown,
                    evaluation_implementation='Unchanged c0_main_metrics.paired/ordinary/hierarchy plus frozen A5/A8 adapter',gate_fixtures=dict(D2=oracle,C2=both,null_one_of_eight=null_failure,missing=missing,censored=censored),host_policy_regression=host_regression,entrypoint_and_teacher_boundary=entry_proof,fixed_B_scientific_requests=0)
    def reset(self):
        from . import training as tr
        self.d2.load_state_dict(self.initial_d2);self.c2.load_state_dict(self.initial_c2);tr.restore_rng(self.initial_rng)
        self.d2.train(True);self.c2.train(True)
        self.d2.zero_grad(set_to_none=True);self.c2.zero_grad(set_to_none=True);self.bridge_optimizers.clear()
        fresh_d2=tr.optimizer(self.d2);fresh_c2=tr.optimizer(self.c2)
        c.require(not fresh_d2.state and not fresh_c2.state,'Fresh empty production optimizers')
        initial=c.read(self.directory/'INITIAL_SCRATCH_IDENTITIES.json')
        c.require(tr.state_digest(self.d2)==initial['D2'] and tr.state_digest(self.c2)==initial['C2'],'Scratch model/buffer reset')
        return dict(D2_hash=initial['D2'],C2_hash=initial['C2'],model_buffers_reset=True,optimizer_empty=True,scaler=None,RNG_reset=True,schedule_cursor=0,retained_updates=0)


def run(p,meter,directory,stage):
    from .source import INDEX
    c.io_guard([INDEX])
    import tempfile
    temp=directory/'tmp';temp.mkdir();tempfile.tempdir=str(temp)
    import os
    os.environ['TEMP']=str(temp);os.environ['TMP']=str(temp);os.environ['TORCHINDUCTOR_CACHE_DIR']=str(temp/'torch_inductor')
    c.configure()
    import torch
    if stage in ('forensics','policycheck'):
        from types import SimpleNamespace
        ctx=SimpleNamespace(meter=meter,directory=directory,evidence={},data=None,saved_forensics_only=stage=='forensics',policy_probe_only=stage=='policycheck',
            checkpoint=c.STUDY/'kaggle/remote_v16/d2c2_stage01_gpu_devicefix_evidence/D2_DISPOSABLE_CHECKPOINT.pt')
    else:ctx=Context(meter,directory)
    if stage in ('control','entrycheck'):
        original=c.STUDY/'segments/integration03/INTEGRATION_RECEIPT.json'
        seal=c.read(original.parent/'FINAL_SEAL.json')
        c.require(c.fp(original)==seal['files']['INTEGRATION_RECEIPT.json'],'Reuse the actual sealed source bridge, no new NN update')
        ctx.bridge={**c.read(original)['evidence']['T03'],'reused_actual_evidence':original.relative_to(c.ROOT).as_posix()}
        ctx.control_recheck=stage=='control';ctx.entry_recheck=stage=='entrycheck'
        if stage=='entrycheck':
            old=c.STUDY/'segments/control01/INTEGRATION_RECEIPT.json';seal=c.read(old.parent/'FINAL_SEAL.json')
            c.require(c.fp(old)==seal['files']['INTEGRATION_RECEIPT.json'],'Reuse passed unchanged null-device regression')
            ctx.reused_host_policy=c.read(old)['evidence']['T12']['host_policy_regression']
    spec=importlib.util.spec_from_file_location('d2c2_stage01_contracts',c.ROOT/'tests/test_d2c2_stage01.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.C=ctx
    prior=set();codec_proof=None
    for path in sorted(c.STUDY.glob('segments/*/INTEGRATION_RECEIPT.json')):
        value=c.read(path);prior.update(value['passed'])
        if {'T01','T02'}<=set(value['passed']):
            bound=c.read(c.STUDY/'bindings'/f'{path.parent.name}.json')
            codec_proof=bound['payload']['files']['pollux/quality_recovery/d2c2/codec.py']
    affected={'T01','T02'} if codec_proof is not None and codec_proof!=c.fp(c.ROOT/'pollux/quality_recovery/d2c2/codec.py') else set()
    names=unittest.defaultTestLoader.getTestCaseNames(module.Stage01Contracts)
    source_needed={'T03','T05','T10','T11','T12'}
    eligible=[name for name in names if (name.split('_')[1] not in prior or name.split('_')[1] in affected) and (ctx.data is not None or name.split('_')[1] not in source_needed)]
    if stage in ('control','entrycheck'):eligible=[n for n in names if n.split('_')[1]=='T12']
    if stage in ('forensics','policycheck'):eligible=[n for n in names if n.split('_')[1]=='T11'];affected=set()
    suite=unittest.TestSuite(module.Stage01Contracts(name) for name in eligible);log=io.StringIO();started=time.monotonic()
    result=unittest.TextTestRunner(stream=log,verbosity=2,failfast=True).run(suite)
    (directory/'TEST_LOG.txt').write_text(log.getvalue(),encoding='utf-8')
    failed={x[0]._testMethodName for x in result.failures+result.errors};skipped={x[0]._testMethodName for x in result.skipped}
    attempted=eligible[:result.testsRun];passed=[name.split('_')[1] for name in attempted if name not in failed|skipped]
    receipt=dict(status='PASS' if result.wasSuccessful() else 'FAIL',passed=[] if stage in ('forensics','policycheck') else passed,
                 contract_scope='T11_NATIVE_STATE_INITIALIZATION_ONLY_NOT_AN_OPTIMIZER_UPDATE' if stage=='policycheck' else 'T11_SAVED_ONLY_CPU_FORENSICS_NOT_GPU_NEXT_STEP' if stage=='forensics' else 'APPLICABLE_CONTRACTS',
                 prior_passed=sorted(prior),selected=eligible,tests_run=result.testsRun,
                 failures=[dict(test=x[0]._testMethodName,traceback=x[1]) for x in result.failures+result.errors],skipped=[x[1] for x in result.skipped],evidence=ctx.evidence,seconds=time.monotonic()-started,affected_contract_recheck=sorted(affected),recheck_reason='Explicit device transfer in FSQ inverse; no change to its lattice or CPU result' if affected else None)
    c.output(directory/'INTEGRATION_RECEIPT.json',receipt)
    if not result.wasSuccessful():raise RuntimeError('Existing T01-T12 contract failure; see retained exact receipt')
    reset=dict(no_model_constructed=True,no_optimizer_step=True,retained_updates=0) if stage in ('forensics','policycheck') else ctx.reset()
    c.output(directory/'RESET_PROOF.json',reset)
    all_passed=prior|set(passed)
    if stage=='profile':
        c.require({'T01','T02','T04','T06','T07','T08','T09'}<=all_passed,'Core model/loss/causal/cache contracts before disposable profile')
        profile(ctx)
    c.output(directory/'STAGE_DECISION.json',dict(status='SAVED_ONLY_FORENSIC_DIAGNOSIS_COMPLETE_GPU_NEXT_STEP_PENDING' if stage in ('forensics','policycheck') else 'INTEGRATION_COMPLETE' if len(all_passed)==12 else 'INTEGRATION_PARTIAL_PENDING_SOURCE',passed=sorted(all_passed),retained_D2_updates=0,retained_C2_updates=0))


def profile(ctx):
    import torch
    import numpy as np
    from . import training as tr
    p=ctx.meter.p;results={};start=time.monotonic()
    synthetic=ctx.data is None
    if synthetic:
        mask=torch.zeros(16,64,64,dtype=torch.bool);mask[:8,20:23,20:23]=True
        batch=dict(rgb=ctx.synthetic_rgb,ball_mask=mask,visible=torch.arange(16)<8)
    else:
        support=c.read(ctx.data.path/'SOURCE_SUPPORT.json');raw=ctx.data.frames(support['profile_indices'][:16]);batch={k:torch.as_tensor(v) for k,v in raw.items()}
    for kind in ('D2','C2'):
        ctx.reset();model=ctx.d2 if kind=='D2' else ctx.c2
        if kind=='C2':
            if synthetic:batch=ctx.synthetic_batch(4)
            else:_,batch=ctx.real_windows()
        model.train();opt=tr.optimizer(model);step=tr.d2_step if kind=='D2' else tr.c2_step;micro=4 if kind=='D2' else 1;rows=[]
        for i in range(8):
            t=time.monotonic();value=step(model,opt,batch,micro,ctx.meter);seconds=time.monotonic()-t
            rows.append(dict(index=i+1,phase='warmup' if i<2 else 'timed',seconds=seconds,**value))
            c.output(ctx.directory/f'{kind}_PROFILE_STEP_{i+1:02d}.json',rows[-1])
        times=[r['seconds'] for r in rows[2:]];mean=sum(times)/len(times);batchsize=16 if kind=='D2' else 4
        results[kind]=dict(steps=rows,warmup_steps=2,timed_steps=6,successful_updates=8,mean_timed_seconds=mean,max_timed_seconds=max(times),
                           conservative_seconds_per_update=max(max(times),mean*1.25),successful_updates_per_second=1/mean,samples_per_second=batchsize/mean,
                           native_targets_per_second=(4*20*64/mean if kind=='C2' else None),effective_batch=batchsize,microbatch=micro,accumulation=4,precision='FP32',threads=1,
                           model_parameters=sum(x.numel() for x in model.parameters()),startup_and_all_IO_in_segment_clock=True,retained_updates=0,
                           inputs='synthetic full production shapes; no scientific quality result' if synthetic else 'allowed actual TRAIN profile owners',source_loader_IO_measured=not synthetic)
        del opt
        reset=ctx.reset();results[kind]['reset']=reset
        c.output(ctx.directory/f'{kind}_PROFILE.json',results[kind]);ctx.meter.check()
    c.output(ctx.directory/'PRODUCTION_PROFILE.json',dict(status='COMPLETE_PRIMARY_PAIR_SOURCE_INTEGRATION_PENDING' if synthetic else 'COMPLETE_PRIMARY_PAIR',components=results,whole_profile_seconds=time.monotonic()-start,peak=ctx.meter.peak,counters=dict(ctx.meter.counts),source_inputs='synthetic full16RGB/full4native21/20; source/cache IO pending' if synthetic else '64allowed owners; actual24-owner C2 union',retained_D2_updates=0,retained_C2_updates=0))

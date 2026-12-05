"""Affected retained-path engineering checks; synthetic tensors and metadata only."""
import copy
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
from types import FunctionType,SimpleNamespace
import unittest
import uuid

from pollux.quality_recovery.exploratory import c0_main_common as c
from pollux.quality_recovery.exploratory.c0_contracts import ExactSampler
from pollux.quality_recovery.exploratory.c0_main_metrics import image01,paired,ordinary,hierarchy,summarize
from pollux.quality_recovery.exploratory.c0_main_reference import teacher_indices
from pollux.quality_recovery.exploratory.c0_main_verify import ce,reduce_rows


class PixelContracts(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np;self.mask=np.zeros((64,64),bool);self.mask[3,4]=True
        self.a=np.zeros((3,64,64),np.float32);self.b=self.a.copy();self.b[:,3,4]=.2

    def test_correct_assignment_signed_effect_and_absolute_agree(self):
        r=paired(self.a,self.b,self.a,self.b,self.mask)
        self.assertAlmostEqual(r['assignment_gain'],.2);self.assertEqual(r['matched_MAE'],0)
        self.assertEqual(r['signed_effect_residual'],0);self.assertAlmostEqual(r['signed_effect_improvement'],.2)

    def test_collapsed_video_is_not_an_action_effect(self):
        r=paired(self.a,self.b,self.a,self.a,self.mask)
        self.assertEqual(r['assignment_gain'],0);self.assertEqual(r['signed_effect_improvement'],0)
        self.assertAlmostEqual(r['matched_MAE'],.1)

    def test_signed_inversion_fails(self):
        r=paired(self.a,self.b,self.b,self.a,self.mask)
        self.assertLess(r['assignment_gain'],0);self.assertLess(r['signed_effect_improvement'],0)

    def test_positive_assignment_alone_does_not_establish_correct_size(self):
        ga=self.a.copy();gb=self.a.copy();ga[:,3,4]=.1;gb[:,3,4]=1.
        r=paired(self.a,self.b,ga,gb,self.mask)
        self.assertGreater(r['assignment_gain'],.09);self.assertGreater(r['matched_MAE'],.4)

    def test_empty_source_unknown_and_missing_prediction_not_dropped(self):
        self.assertEqual(paired(self.a,self.b,self.a,self.b,self.mask&False)['status'],'SOURCE_ROI_EMPTY_UNKNOWN')
        with self.assertRaises(ValueError):image01(self.a[:,:-1])
        bad=self.a.copy();bad[:,0,0]=float('nan')
        with self.assertRaises(ValueError):image01(bad)

    def test_native_uint8_and_float01_agree(self):
        x=(self.b*255).astype(self.np.uint8)
        self.np.testing.assert_allclose(image01(x),image01(self.b),atol=1e-8)

    def test_family_and_parent_means_not_pooled_frame_counts(self):
        rows=[dict(family_id='F1',root_id='R1',parent=0,pair=str(i),x=1.) for i in range(9)]
        rows.append(dict(family_id='F2',root_id='R2',parent=0,pair='A',x=0.))
        self.assertEqual(hierarchy(rows,'x')['value'],.5);self.assertEqual(reduce_rows(rows,'x'),.5)
        rows[-1]['family_id']='F1';rows[-1]['parent']=1
        self.assertEqual(hierarchy(rows,'x')['value'],.5);self.assertEqual(reduce_rows(rows,'x'),.5)

    def test_all_horizons_share_source_validity_not_predicted_end(self):
        import numpy as np
        from pollux.quality_recovery.exploratory.c0_main_evaluate import source_valid
        a=dict(terminated=np.zeros(32,bool),truncated=np.zeros(32,bool));a['terminated'][7]=True
        self.assertTrue(source_valid(a,8));self.assertFalse(source_valid(a,9))

    def test_GIF_coalescence_is_distinct_from_scientific_frame_count(self):
        from PIL import Image
        import io
        frames=[Image.new('RGB',(8,8),'black') for _ in range(32)];buffer=io.BytesIO()
        frames[0].save(buffer,format='GIF',save_all=True,append_images=frames[1:],duration=70,optimize=False)
        buffer.seek(0)
        with Image.open(buffer) as image:
            self.assertLess(image.n_frames,32);duration=0
            for i in range(image.n_frames):image.seek(i);duration+=image.info.get('duration',0)
        self.assertEqual(duration,2240)


class Decisions(unittest.TestCase):
    def fixture(self,background=0.):
        ordinary_rows=[];pair_rows=[]
        for family in ('F1','F2'):
            for parent in (0,1):
                for method in ('raw_RGB_copy','same_code_copy','true_code_reconstruction_reference','initial','final'):
                    for h in (4,8,16,32):
                        ball=.01 if method=='final' else .1
                        ordinary_rows.append(dict(family_id=family,root_id=family,parent=parent,arm='UP',h=h,method=method,source_valid=True,
                            ball=ball,player=.1,opponent=.1,background=background if method=='final' else 0.,whole_image=background if method=='final' else 0.))
                    pair_rows.append(dict(family_id=family,root_id=family,parent=parent,pair='UP_vs_DOWN',method=method,source_kind='POSITIVE_SOURCE_ANCHOR',
                        matched_MAE=.01 if method=='final' else .1,assignment_gain=.02 if method=='final' else 0.,signed_effect_residual=.01,
                        signed_effect_improvement=.02 if method=='final' else 0.,generated_contrast=.02,false_effect=None))
                    pair_rows.append(dict(family_id=family,root_id=family,parent=parent,pair='UP_vs_NOOP',method=method,source_kind='PURE_NO_BALL_EFFECT',
                        matched_MAE=.01,assignment_gain=0.,signed_effect_residual=0.,signed_effect_improvement=0.,generated_contrast=0.,false_effect=0.))
        p=dict(primary_horizon=8,margins=dict(object=1/255,background=1/255,whole_image=1/255,assignment=1/255,signed_effect=1/255),no_effect_family_max=.1,C1_scientific_choice='RETAIN_CONDITIONAL')
        return ordinary_rows,pair_rows,dict(initial={'token_NLL':4.},final={'token_NLL':3.}),p

    def test_joint_positive_requires_both_endpoints_and_skips_C1(self):
        r=summarize(*self.fixture());self.assertTrue(r['predictive_pass']);self.assertTrue(r['controlled_ROI_action_pass']);self.assertFalse(r['C1_trigger'])

    def test_background_regression_prevents_predictive_pass_and_triggers_frozen_C1(self):
        r=summarize(*self.fixture(background=.02));self.assertFalse(r['predictive_pass']);self.assertTrue(r['C1_trigger'])

    def test_C1_not_invented_without_owner_choice_or_learning(self):
        a,b,t,p=self.fixture(background=.02);p['C1_scientific_choice']='SKIP';self.assertFalse(summarize(a,b,t,p)['C1_trigger'])
        p['C1_scientific_choice']='RETAIN_CONDITIONAL';t['final']['token_NLL']=4.;self.assertFalse(summarize(a,b,t,p)['C1_trigger'])

    def test_one_positive_family_is_underpowered(self):
        a,b,t,p=self.fixture();a=[r for r in a if r['family_id']=='F1'];b=[r for r in b if r['family_id']=='F1']
        r=summarize(a,b,t,p);self.assertEqual(r['status'],'UNDERPOWERED_TRAIN_FEASIBILITY');self.assertFalse(r['C1_trigger'])

    def test_after_score_reset_gain_does_not_pass_prescore_primary(self):
        a,b,t,p=self.fixture();p['primary_score_regime']='PRE_SCORE'
        for r in a:r['source_score_regime']='AT_OR_AFTER_SCORE'
        result=summarize(a,b,t,p)
        self.assertFalse(result['predictive_pass']);self.assertFalse(result['C1_trigger'])
        self.assertEqual(result['status'],'UNDERPOWERED_TRAIN_FEASIBILITY')
        self.assertTrue(any(r['source_score_regime']=='AT_OR_AFTER_SCORE' and r['value'] is not None for r in result['video_tables']))

    def test_source_selection_excludes_exact_zero_without_mass_reassignment(self):
        rows=[]
        for f in range(10):
            for stream in ('NATURAL','BRANCH'):
                rows.extend(dict(family_id=str(f),stream=stream,sampling_probability_rational='1/100') for _ in range(5))
        rows.insert(0,dict(family_id='0',stream='NATURAL',sampling_probability_rational='0/19'))
        result=teacher_indices(rows);self.assertEqual(len(result),80);self.assertNotIn(0,result)

    def test_EX_B2_permission_does_not_authorize_retained_C0(self):
        code="""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
import run_c0_training_evaluation as r
assert not r.c.STUDY.exists()
try:r.compiled_controller()()
except ValueError as e:assert 'C0_EX_C_E_NOT_GRANTED' in str(e)
else:raise AssertionError('Retained authority missing')
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
assert not r.c.STUDY.exists()
print('DENIED_WITHOUT_RETAINED_RESOURCE_GRANT')
"""
        result=subprocess.run([sys.executable,'-B','-X','utf8','-c',code],cwd=c.ROOT,capture_output=True,text=True,timeout=40)
        self.assertEqual(result.returncode,0,result.stderr);self.assertIn('DENIED_WITHOUT_RETAINED_RESOURCE_GRANT',result.stdout)


class NativePath(unittest.TestCase):
    @staticmethod
    def model():
        import torch
        from pollux import use_upstream
        use_upstream()
        from simulusion.models.iris_transformer import IRISTransformer
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.register_buffer('synthetic_frozen_codec',torch.tensor([17.]))
                self.transformer=IRISTransformer(vocab_size=64,tokens_per_frame=16,action_size=6,embed_dim=16,num_layers=1,num_heads=2,dropout=.1,reward_classes=3)
            def assert_frozen_mode(self):pass
        return Model()

    def test_teacher_saved_logits_reproduce_native_NLL_heads_and_forecast_denominator(self):
        import numpy as np
        import torch
        from pollux.quality_recovery.exploratory.c0_main_evaluate import teacher
        torch.set_num_threads(1);model=self.model().eval();rng=np.random.default_rng(73)
        a=dict(tokens=rng.integers(0,64,(80,21,16),dtype=np.int64),actions=rng.integers(0,6,(80,20),dtype=np.int64),
            rewards=np.zeros((80,20),np.float32),terminated=np.zeros((80,20),bool),truncated=np.zeros((80,20),bool))
        a['terminated'][0,1]=True
        class Data:
            def batch(self,rows,ids):return {k:v[ids] for k,v in a.items()}
        class Meter:
            def reserve(self,*args):pass
            def check(self):pass
        result,saved=teacher(model,Data(),[{}]*80,list(range(80)),{'batch_size':4},Meter())
        valid=np.ones((80,20),bool);valid[0,2:]=False
        nll=ce(saved['logits'],a['tokens'][:,1:]);value=float((nll*valid[:,:,None]).sum()/(16*valid.sum()))
        self.assertAlmostEqual(value,result['token_NLL'],places=5)
        self.assertEqual(result['valid_tokens'],16*(80*20-18));self.assertEqual(result['forecast_tokens'],16*79*16)
        self.assertEqual(saved['reward_logits'].shape,(80,20,3));self.assertEqual(saved['end_logits'].shape,(80,20,2))

    def test_real_native_toy_updates_and_exact_half_restore_use_same_sampler(self):
        import torch
        import numpy as np
        from pollux.phase3 import new_optimizer,tf_hash,codec_hash
        from pollux.continuous import rng_state
        from pollux.checkpoint import cpu_tree,assert_equal
        from pollux.quality_recovery.exploratory import c0_main_train as runtime
        torch.set_num_threads(1);torch.manual_seed(55);model=self.model();cfg=c.read(c.ROOT/'configs/phase3_main_tf.json')
        optimizer=new_optimizer(model,cfg);initial=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),rng=cpu_tree(rng_state()),sampler=ExactSampler([{'sampling_probability_rational':'1'}],4).state(),updates=0)
        folder=c.ROOT/'reports/quality_recovery/c0_20261127/engineering_fixtures'/uuid.uuid4().hex;folder.mkdir(parents=True)
        source=folder/'synthetic_initial.pt';torch.save(initial,source)
        c.output(folder/'REFERENCE_READY.json',{'status':'SOURCE_REFERENCES_FROZEN_BEFORE_C0'})
        tokens=np.arange(21*16,dtype=np.int64).reshape(1,21,16)%64
        class Data:
            def batch(self,rows,ids):return dict(tokens=np.repeat(tokens,len(ids),0),actions=np.zeros((len(ids),20),np.int64),
                rewards=np.zeros((len(ids),20),np.float32),terminated=np.zeros((len(ids),20),bool),truncated=np.zeros((len(ids),20),bool))
        class Meter:
            def __init__(self,*args):self.counts=Counter();self.peak={}
            def reserve(self,key,n=1):self.counts[key]+=n
            def check(self):pass
        def read_input(name,p,meter):return {'rows':[{'sampling_probability_rational':'1'}]} if name=='INDEX' else {'indices':[0]*4}
        def build(p,saved):
            value=copy.deepcopy(model);value.load_state_dict(saved['model']);return value
        fake=SimpleNamespace(ROOT=c.ROOT,STUDY=folder,setup=lambda stage:None,configure_torch=lambda:None,Meter=Meter,load_tokens=lambda p,m:Data(),
            read_input=read_input,read_checkpoint=c.read_checkpoint,build_model=build,output=c.output,read=c.read,fp=c.fp)
        fn=FunctionType(runtime.run.__code__,{**runtime.run.__globals__,'c':fake},runtime.run.__name__,runtime.run.__defaults__,runtime.run.__closure__)
        p=dict(index_path='INDEX',schedule_path='SCHEDULE',schedule_sha=__import__('pollux.quality_recovery.exploratory.c0_contracts',fromlist=['digest']).digest([0]*4),seed=4,batch_size=1,
            optimizer=cfg['optimizer'],initial_path=source.relative_to(c.ROOT).as_posix(),initial_identity=c.fp(source),checkpoint_update=2,target_updates=4,protocol_sha='SYNTHETIC_ONLY',
            direct_event_targets_by_window={'0':[[4,2]]},event_units_by_window={'0':['U']},initial_Transformer_sha=tf_hash(model),model={'synthetic_fixture':True})
        fn(p,0,'train_first');fn(p,0,'train_second')
        half=torch.load(folder/'C0_HALF.pt',map_location='cpu',weights_only=True);restored=torch.load(folder/'C0_RESTORED_STATE.pt',map_location='cpu',weights_only=True)
        final=torch.load(folder/'C0_FINAL.pt',map_location='cpu',weights_only=True)
        for key in ('model','optimizer','rng','sampler'):assert_equal(half[key],restored[key])
        self.assertEqual(final['updates'],4);self.assertEqual(final['exposure']['direct_event_token_occurrences'],4)
        self.assertEqual(final['exposure']['successful_draws'],4);self.assertEqual(final['exposure']['native_valid_tokens'],1280)
        self.assertTrue(all(int(r['step'])==4 for r in final['optimizer']['state'].values()))
        lines=[]
        for stage in ('train_first','train_second'):
            with (folder/(stage+'_TRACE.csv')).open(newline='') as f:lines.extend(csv.DictReader(f))
        self.assertEqual([int(r['update']) for r in lines],[1,2,3,4]);self.assertEqual(final['C1_optimizer_calls'],0)


if __name__=='__main__':unittest.main()

"""Public software/security fixtures; no private arrays, Torch or provider."""
import ast
import copy
import importlib
import inspect
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch,MagicMock

from pollux.quality_recovery.c4.accounting import fixed_nonretained_counts
from pollux.quality_recovery.c4.authority import authorize,MAIN_SCOPE
from pollux.quality_recovery.c4.execution_contracts import prefit,timing_bounds
from pollux.quality_recovery.c4.notebook import make

ROOT=Path(__file__).resolve().parents[1]


def resources():
    return dict(notebook_seconds=dict(head=6000,tail=6000),worker_seconds=dict(head=5400,tail=5400),
        output_root='fixture/C4_OUTPUT',head_acceptance_path='fixture/HEAD_ACCEPTED.json',
        packet_path='fixture/C4_MAIN_RESOURCE_PACKET.json',grant_path='fixture/C4_MAIN.json',
        role_nonces=dict(head='test-head-no-activation',tail='test-tail-no-activation'))


class NotebookSafety(unittest.TestCase):
    def notebook(self,phase):
        files={k:dict(bytes=1,sha256='a'*64) for k in
            ('C4_RESOURCE.json','C4_OWNER_GRANT.json','C4_MANIFEST.json','C4_CODE.bin')}
        return make(resources(),phase,files)

    def test_eight_clean_compilable_cells_in_both_roles(self):
        for phase in ('head','tail'):
            nb=self.notebook(phase)
            code=[x for x in nb['cells'] if x['cell_type']=='code']
            self.assertEqual(len(nb['cells']),17);self.assertEqual(len(code),8)
            for cell in code:
                compile(cell['source'],phase,'exec',dont_inherit=True)
                self.assertIsNone(cell['execution_count']);self.assertEqual(cell['outputs'],[])

    def test_main_grant_is_separate_from_source_only(self):
        source='\n'.join(x['source'] for x in self.notebook('head')['cells'])
        self.assertIn(MAIN_SCOPE,source)
        self.assertIn("GRANT.get('packet_identity')",source)
        self.assertNotIn('C4_V12_ONE_LOCAL_SOURCE_ADMISSION_ONLY',source)

    def test_actual_startup_clock_and_parent_death_route(self):
        for phase in ('head','tail'):
            source='\n'.join(x['source'] for x in self.notebook(phase)['cells'])
            self.assertIn('C4_STARTED=time.monotonic()',source)
            self.assertIn("--start",source);self.assertIn('--notebook-pid',source)
            self.assertIn('os.killpg',source)
            self.assertNotIn('kernels_push(',source)

    def test_tail_depends_on_inspected_head_not_status_alone(self):
        source='\n'.join(x['source'] for x in self.notebook('tail')['cells'])
        self.assertIn('admit_head_dependency',source)
        self.assertIn('C4_ACCEPTED_HEAD.bin',source)
        self.assertIn('actual',source.lower())

    def test_no_stale_baseline_or_fresh_initialization_claim(self):
        source='\n'.join(x['source'] for x in self.notebook('head')['cells'])
        self.assertIn('starts from exact C3 final weights',source)
        self.assertNotIn('C3_STARTED',source)
        self.assertNotIn('C4 is a fresh8192-update',source)


class ExecutionBoundary(unittest.TestCase):
    def test_main_authority_denies_closed_source_grant(self):
        r=dict(scope=MAIN_SCOPE)
        g=dict(scope='C4_V12_ONE_LOCAL_SOURCE_ADMISSION_ONLY',status='GRANTED',raw_reply='yes')
        with patch('pollux.quality_recovery.c4.authority.read',side_effect=[r,g]):
            with self.assertRaises(PermissionError):authorize('packet','grant')

    def test_lazy_modules_do_not_import_numerical_runtime(self):
        before=set(sys.modules)
        for module in ('runtime','diagnostics','roles','controller','checkpoint','tensor_checks','verification','handoff','terminal_roles'):
            importlib.import_module('pollux.quality_recovery.c4.'+module)
        self.assertNotIn('torch',set(sys.modules)-before)

    def test_disposable_global_and_physical_counts_are_not_conflated(self):
        x=fixed_nonretained_counts()
        self.assertEqual(x['proposed_complete_DDP_global_disposable_events'],6)
        self.assertEqual(x['rank_timing_observations'],12)
        self.assertEqual(x['physical_disposable_optimizer_operations'],14)
        self.assertEqual(x['diagnostic_single']['optimizer_physical_successes']+
            2*x['diagnostic_dual_each_rank']['optimizer_physical_successes'],14)

    def test_all_derivative_calls_are_explicit(self):
        x=fixed_nonretained_counts()
        self.assertEqual(x['total']['backwards'],32)
        self.assertEqual(x['total']['isolated_VJP_calls'],5)
        self.assertEqual(x['CPU_leaf_VJP_calls'],8)
        self.assertEqual(x['retained_diagnostic_updates'],0)

    def test_no_new_initial_scientific_rollout(self):
        source=(ROOT/'pollux/quality_recovery/c4/controller.py').read_text('utf-8')
        self.assertNotIn('evaluate_initial',source)
        self.assertEqual(fixed_nonretained_counts()['new_scientific_or_demo_frames'],1792)

    def test_distributed_reducer_created_once_for_diagnostics(self):
        tree=ast.parse((ROOT/'pollux/quality_recovery/c4/diagnostics.py').read_text('utf-8'))
        dual=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='dual')
        calls=[x for x in ast.walk(dual) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='DDP']
        self.assertEqual(len(calls),1)

    def test_isolated_gradients_never_called_inside_live_reducer_step(self):
        for name in ('learning','roles','envelope'):
            text=(ROOT/f'pollux/quality_recovery/c4/{name}.py').read_text('utf-8')
            self.assertNotIn('autograd.grad(',text)

    def test_no_activation_checkpoint_or_precision_substitution(self):
        for name in ('differentiable','envelope','learning','roles'):
            source=(ROOT/f'pollux/quality_recovery/c4/{name}.py').read_text('utf-8')
            for forbidden in ('checkpoint(','.half(','.bfloat16(','autocast('):
                self.assertNotIn(forbidden,source)

    def test_complete_worker_budget_does_not_override_fit_role_cap(self):
        result=prefit(begin=0,end=4096,timings=dict(ordinary_seconds=.6,paired_full_seconds=2.),
            elapsed=100,remaining_nonfit=200,shutdown=30,worker_cap=5400,fit_cap=2000,
            fit_nonupdate_remaining=50)
        self.assertTrue(result['worker_fits']);self.assertFalse(result['fit_role_fits'])
        self.assertFalse(result['complete_route_fits'])

    def test_saved_verifier_is_independent_and_has_no_torch(self):
        tree=ast.parse((ROOT/'pollux/quality_recovery/c4/verification.py').read_text('utf-8'))
        imports=[x for x in ast.walk(tree) if isinstance(x,(ast.Import,ast.ImportFrom))]
        for node in imports:
            self.assertNotIn('torch',ast.unparse(node))
        source=ast.unparse(tree)
        self.assertIn('float64',source);self.assertIn('original_A8_bounds',source)
        self.assertNotIn('from .evaluation import',source)

    def test_final_closure_requires_substantive_actual_48_views(self):
        source=(ROOT/'scripts/c4_close.py').read_text('utf-8')
        self.assertIn("actual.get('observation')",source)
        self.assertIn("actual.get('viewed_UTC')",source)
        self.assertIn('len(records)!=48',source)
        self.assertIn('len(inherited)!=1525',source)
        self.assertIn("x['family']=='ORIGINAL274'",source)

    def test_private_publisher_cannot_start_or_cancel_gpu(self):
        tree=ast.parse((ROOT/'scripts/c4_kaggle.py').read_text('utf-8'))
        calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)]
        for node in calls:
            self.assertNotIn(node.func.attr,('kernels_run','kernels_cancel','run_kernel','cancel_kernel'))
            if node.func.attr=='kernels_push':
                keyword={x.arg:ast.literal_eval(x.value) for x in node.keywords if x.arg=='no_run'}
                self.assertEqual(keyword,dict(no_run=True))

    def test_local_cli_exposes_only_actual_authorized_cpu_roles(self):
        source=(ROOT/'scripts/c4_local_guard.py').read_text('utf-8')
        self.assertIn("choices=['tensor_checks','saved_verify']",source)
        self.assertNotIn('source_bridge',source)

    def test_neural_qualification_cannot_be_created_by_report_generator(self):
        source=(ROOT/'pollux/quality_recovery/c4/handoff.py').read_text('utf-8')
        self.assertIn('VIEWING_PENDING',source)
        self.assertIn('NOT_MEASURED_UNQUALIFIED_DETECTOR',source)
        self.assertNotIn("status='ACTUAL_ALL_FIXED_IMAGES_VIEWED'",source)

    def test_transport_uses_actual_corrected_integer_version_routes(self):
        source=(ROOT/'scripts/c4_kaggle.py').read_text('utf-8')
        self.assertIn('q.version_number=version;q.file_path=prefix+name',source)
        self.assertIn('request.dataset_version_number=1',source)
        for stale in ('ApiListKernelSessionOutputRequest','dataset_list_files(','list_kernel_session_output('):
            self.assertNotIn(stale,source)
        self.assertIn('api.with_retry=lambda call:call',source)

    def test_readback_source_order_is_cosmetic_but_duplicates_are_not(self):
        from scripts.c3_guardfix1_delivery import same_sources
        self.assertTrue(same_sources(['b','a'],['a','b']))
        self.assertFalse(same_sources(['a','a','b'],['a','b']))

    def test_actual_kernel_url_canonicalization_reuses_verified_fix(self):
        from scripts.c3_guardfix1_delivery import notebook_ref
        for url in ('https://www.kaggle.com/code/owner/slug','https://www.kaggle.com/owner/slug'):
            self.assertEqual(notebook_ref(url,'owner'),'owner/slug')
        for url in ('https://evil.example/code/owner/slug','https://www.kaggle.com/code/other/slug'):
            with self.assertRaises(PermissionError):notebook_ref(url,'owner')

    def test_live_logs_parse_c4_commits_and_do_not_treat_silence_as_stop(self):
        from pollux.quality_recovery.c4.live_logs import native_progress
        rows=native_progress('prefix {"event":"C4_PROGRESS","committed_global_update_both_ranks":16}\n')
        self.assertEqual(rows[0]['committed_global_update_both_ranks'],16)
        self.assertEqual(native_progress(''),[])

    def test_bounded_log_observation_is_allowed_without_retrying_mutation(self):
        source=(ROOT/'scripts/c4_admin.py').read_text('utf-8')
        tree=ast.parse(source)
        nodes=[x for x in ast.walk(tree) if isinstance(x,ast.Compare)
            and isinstance(x.left,ast.Name) and x.left.id=='phase'
            and any(isinstance(op,ast.NotIn) for op in x.ops)
            and isinstance(x.comparators[0],ast.Tuple)]
        allowed=next(ast.literal_eval(x.comparators[0]) for x in nodes if 'inspect_head' in ast.literal_eval(x.comparators[0]))
        self.assertIn('observe_head',allowed);self.assertIn('observe_tail',allowed)
        self.assertNotIn('publish_head',allowed);self.assertNotIn('publish_tail',allowed)


if __name__=='__main__':unittest.main()

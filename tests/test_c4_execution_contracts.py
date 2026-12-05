"""Public deterministic arithmetic only; no arrays, Torch, weights or GPU."""
import unittest
from pollux.quality_recovery.c4.execution_contracts import (
    ORDINARY_HISTORICAL_FLOOR, prefit, prospective_guards, qualification,
    remaining_updates, timing_bounds)


def rows():
    result = []
    for event, kind, seconds in [('base1','ordinary_only',.1), ('pair1','paired_full',2.)]:
        for rank in (0, 1):
            result.append(dict(event_id=event, kind=kind, rank=rank,
                seconds=seconds+rank*.1, complete_global_effective_update=True,
                global_batch=4, ordinary_microsteps_per_rank=2, precision='FP32',
                full_autograd_and_all_losses=True, horizon=16))
    return result


class Timing(unittest.TestCase):
    def test_two_observed_ranks_are_one_sample(self):
        x = timing_bounds(rows())
        self.assertEqual(x['complete_global_event_samples'], dict(ordinary_only=1, paired_full=1))

    def test_slowest_rank_is_priced(self):
        self.assertEqual(timing_bounds(rows())['paired_full_seconds'], 2.1)

    def test_historical_base_floor_survives_fast_measurement(self):
        self.assertEqual(timing_bounds(rows())['ordinary_seconds'], ORDINARY_HISTORICAL_FLOOR)

    def test_missing_rank_cannot_be_inferred(self):
        with self.assertRaises(ValueError): timing_bounds(rows()[:-1])

    def test_same_rank_replay_cannot_fabricate_sample(self):
        x = rows()
        with self.assertRaises(ValueError): timing_bounds(x+[x[0]])

    def test_partial_microstep_is_not_global_update(self):
        x = rows(); x[0]['ordinary_microsteps_per_rank'] = 1
        with self.assertRaises(ValueError): timing_bounds(x)

    def test_detached_pair_timing_is_rejected(self):
        x = rows(); x[-1]['full_autograd_and_all_losses'] = False
        with self.assertRaises(ValueError): timing_bounds(x)

    def test_short_pair_does_not_replace_h16_integrity_timing(self):
        x = rows(); x[-1]['horizon'] = 8
        with self.assertRaises(ValueError): timing_bounds(x)

    def test_cold_outlier_is_retained(self):
        x = rows(); x[0]['seconds'] = 3.
        self.assertEqual(timing_bounds(x)['ordinary_seconds'], 3.)

    def test_nonfinite_duration_is_not_a_feasibility_measurement(self):
        x = rows(); x[-1]['seconds'] = float('nan')
        with self.assertRaises(ValueError): timing_bounds(x)


class CompleteRoute(unittest.TestCase):
    def test_both_fixed_halves_have_exact_type_counts(self):
        for a,b in [(0,4096),(4096,8192)]:
            n=remaining_updates(a,b)
            self.assertEqual((n['ordinary_only'],n['paired_full'],n['total']), (3840,256,4096))

    def test_boundary_pair_is_counted_after_committed_cursor(self):
        n=remaining_updates(4095,4096)
        self.assertEqual((n['ordinary_only'],n['paired_full']), (0,1))

    def test_fully_committed_segment_has_no_remaining_work(self):
        n=remaining_updates(4096,4096)
        self.assertEqual((n['ordinary_only'],n['paired_full'],n['total']), (0,0,0))

    def test_role_limit_can_block_an_outer_fit(self):
        x=prefit(begin=0,end=4096,timings=timing_bounds(rows()),elapsed=20,
            remaining_nonfit=500,shutdown=30,worker_cap=5400,fit_cap=100,
            fit_nonupdate_remaining=20)
        self.assertTrue(x['worker_fits'])
        self.assertFalse(x['fit_role_fits'])
        self.assertFalse(x['complete_route_fits'])

    def test_no_double_count_of_base_inside_full_pair(self):
        x=prefit(begin=0,end=4096,timings=timing_bounds(rows()),elapsed=0,
            remaining_nonfit=0,shutdown=0,worker_cap=5400,fit_cap=5400,fit_nonupdate_remaining=0)
        self.assertAlmostEqual(x['raw_remaining_fit_seconds'],3840*ORDINARY_HISTORICAL_FLOOR+256*2.1)

    def test_shutdown_and_actual_elapsed_are_included(self):
        kw=dict(begin=0,end=4096,timings=timing_bounds(rows()),remaining_nonfit=0,
            worker_cap=5400,fit_cap=5400,fit_nonupdate_remaining=0)
        a=prefit(**kw,elapsed=0,shutdown=0)
        b=prefit(**kw,elapsed=31,shutdown=15)
        self.assertAlmostEqual(b['required_worker_seconds']-a['required_worker_seconds'],46)

    def test_missing_fit_overhead_in_worker_account_is_rejected(self):
        with self.assertRaises(ValueError):
            prefit(begin=0,end=4096,timings=timing_bounds(rows()),elapsed=0,
                remaining_nonfit=0,shutdown=0,worker_cap=5400,fit_cap=5400,fit_nonupdate_remaining=10)


class ScientificOutcome(unittest.TestCase):
    def setUp(self):
        self.bound=dict(ball=.17,player=.07,opponent=.07,background=.005,
            whole_image=.006,matched_MAE=.074,assignment_gain=.004,
            signed_effect_improvement=.0039,null_false_effect=.1)
        self.warm=dict(ball=.167,assignment_gain=.000006,background=.0036,whole_image=.0044)
        self.c0=dict(player=.06785798552698794,opponent=.06778436536027306)
        self.good=dict(ball=.15,player=.06,opponent=.06,background=.0035,
            whole_image=.0043,matched_MAE=.07,assignment_gain=.005,
            signed_effect_improvement=.004,null_false_effect=0.)

    def qualify(self, final=None, **kw):
        args=dict(support_complete=True,integrity_complete=True,full_fit=True,delivery_complete=True,
            c0_reference=self.c0)
        args.update(kw)
        return qualification(self.good if final is None else final,self.bound,self.warm,**args)

    def test_both_original_and_prospective_conditions_needed(self):
        x=self.qualify();self.assertTrue(x['adopted'])
        self.assertEqual(x['terminal'],'C4_COMPLETE_ADOPT_GO')

    def test_original_both_pass_is_preserved_when_static_guard_fails(self):
        x=self.qualify(dict(self.good,background=.0045))
        self.assertEqual(x['original_A8_tier'],'BOTH_PASS')
        self.assertFalse(x['prospective_guards_pass'])
        self.assertEqual(x['terminal'],'C4_COMPLETE_NOT_ADOPTED')

    def test_failed_action_gate_is_not_replaced_by_lower_teacher_loss(self):
        x=self.qualify(dict(self.good,assignment_gain=0.,teacher_NLL=.001))
        self.assertEqual(x['original_A8_tier'],'PREDICTIVE_ONLY')
        self.assertFalse(x['adopted'])

    def test_zero_null_rate_is_valid_and_not_missing(self):
        self.assertTrue(self.qualify()['original_gate_results']['null_false_effect'])

    def test_missing_metric_never_becomes_zero_error(self):
        x=self.qualify(dict(self.good,ball=None))
        self.assertFalse(x['original_gate_results']['ball'])
        self.assertEqual(x['original_A8_tier'],'UNDERPOWERED_UNRESOLVED')

    def test_support_cannot_be_replaced_by_nominal_total(self):
        self.assertFalse(self.qualify(support_complete=False)['adopted'])

    def test_full_fit_and_delivery_are_separate_from_scientific_tier(self):
        x=self.qualify(delivery_complete=False)
        self.assertEqual(x['original_A8_tier'],'BOTH_PASS')
        self.assertEqual(x['terminal'],'C4_INCOMPLETE')

    def test_failed_candidate_keeps_C0_default(self):
        self.assertEqual(self.qualify(dict(self.good,player=.15))['default_presentation_model'],'C0')

    def test_warm_ball_and_static_guards_are_stricter(self):
        g=prospective_guards(self.bound,self.warm)
        self.assertLess(g['ball'],self.bound['ball'])
        self.assertLess(g['background'],self.bound['background'])
        self.assertEqual(g['assignment_gain'],self.bound['assignment_gain'])

    def test_original_partial_secondary_gain_classification_is_preserved(self):
        x=self.qualify(dict(self.good,ball=.2,assignment_gain=0.))
        self.assertEqual(x['original_A8_tier'],'PARTIAL_SECONDARY_GAIN')

    def test_A8_technical_failure_does_not_become_negative_quality(self):
        x=self.qualify(A8_technical_complete=False)
        self.assertEqual(x['original_A8_tier'],'TECHNICAL_STOP')
        self.assertTrue(x['original_predictive_pass'])
        self.assertTrue(x['original_action_pass'])
        self.assertFalse(x['adopted'])

    def test_boolean_is_not_a_measured_scalar(self):
        self.assertEqual(self.qualify(dict(self.good,null_false_effect=False))['original_A8_tier'],
            'UNDERPOWERED_UNRESOLVED')


if __name__ == '__main__':
    unittest.main()

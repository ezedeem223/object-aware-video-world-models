"""Analytical public fixtures only: no saved sources, weights, Torch or GPU."""
import unittest
import json
from pathlib import Path
import uuid
import numpy as np

from pollux.quality_recovery.c4 import OUTLINE_SHA256, SOURCE_SCOPE
from pollux.quality_recovery.c4.source_admission import fp
from pollux.quality_recovery.c4.source_authority import authorize
from pollux.quality_recovery.c4.source_contracts import (
    ambiguity_summary, canonical_id, dilate_once, history_key, owner_knowledge, paired_object_regions,
    pair_id_cells, paired_schedule, scalar_pair_margin, temporal_l1,
    resolve_event_owner, tiles, transition_support)


VISIBLE = "VISIBLE_RGB_PROJECTED_SUPPORT"
ABSENT = "KNOWN_ABSENT_RGB"


class SourceMasks(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((1, 3, 64, 64), bool)
        self.b = self.a.copy()
        self.s = np.full((1, 3), ABSENT)

    def test_dilation_clips_border(self):
        self.a[0, 0, 0, 0] = True
        v = dilate_once(self.a)
        self.assertEqual(int(v.sum()), 4)
        self.assertFalse(v[0, 0, -1].any())

    def test_dilation_is_once(self):
        self.a[0, 0, 20, 20] = True
        self.assertEqual(int(dilate_once(self.a).sum()), 9)

    def test_raster_projection_preserves_row_and_column(self):
        self.a[0, 0, 25, 50] = True
        c = tiles(self.a)
        self.assertEqual(np.flatnonzero(c[0, 0]).tolist(), [3*8+6])

    def test_vacated_and_new_location_are_both_present(self):
        self.a[0, 0, 20, 20] = True
        self.b[0, 0, 30, 30] = True
        s = np.array([[VISIBLE, ABSENT, ABSENT]])
        v = transition_support(self.a, self.b, s, s)
        self.assertEqual(int(v['pixels'].sum()), 18)
        self.assertTrue(v['pixels'][0, 0, 20, 20] and v['pixels'][0, 0, 30, 30])

    def test_visible_to_verified_absent_keeps_vacated_location(self):
        self.a[0, 0, 20, 20] = True
        v = transition_support(self.a, self.b, np.array([[VISIBLE, ABSENT, ABSENT]]), self.s)
        self.assertTrue(v['eligible'][0, 0])
        self.assertEqual(int(v['pixels'].sum()), 9)

    def test_two_verified_absences_are_empty_not_perfect_score(self):
        v = transition_support(self.a, self.b, self.s, self.s)
        self.assertFalse(v['eligible'].any())
        self.assertTrue(v['known_empty'].all())

    def test_unknown_previous_excludes_relevant_term(self):
        self.b[0, 0, 20, 20] = True
        p = np.array([['UNKNOWN', ABSENT, ABSENT]])
        q = np.array([[VISIBLE, ABSENT, ABSENT]])
        v = transition_support(self.a, self.b, p, q)
        self.assertFalse(v['eligible'][0, 0])
        self.assertTrue(v['unknown'][0, 0])

    def test_projected_ambiguity_is_not_known_absence(self):
        self.a[0, 0, 20, 20] = True
        p = np.array([['AMBIGUOUS_PROJECTED_OVERLAP', ABSENT, ABSENT]])
        q = np.array([[VISIBLE, ABSENT, ABSENT]])
        v = transition_support(self.a, self.a, p, q)
        self.assertFalse(v['eligible'].any())

    def test_false_absence_with_core_rejected(self):
        self.a[0, 0, 20, 20] = True
        with self.assertRaisesRegex(ValueError, 'Known absence'):
            owner_knowledge(self.a, self.s)

    def test_visible_without_core_rejected(self):
        with self.assertRaisesRegex(ValueError, 'visible core'):
            owner_knowledge(self.a, np.array([[VISIBLE, ABSENT, ABSENT]]))

    def test_other_object_terms_survive_one_unknown(self):
        self.a[0, 0, 20, 20] = True
        self.a[0, 1, 35, 50] = True
        s = np.array([['UNKNOWN', VISIBLE, ABSENT]])
        v = transition_support(self.a, self.a, s, s)
        self.assertFalse(v['eligible'][0, 0])
        self.assertTrue(v['eligible'][0, 1])


class PairSupport(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((3, 64, 64), np.uint8)
        self.b = self.a.copy()
        self.u = np.zeros(64, np.uint16)
        self.v = self.u.copy()
        self.m = np.zeros((64, 64), bool)
        self.m[25, 50] = True

    def result(self, enabled=True):
        return pair_id_cells(self.a, self.b, self.u, self.v, self.m, enabled=enabled)

    def test_true_local_RGB_and_ID_effect_is_admitted(self):
        self.b[:, 25, 50] = 3
        self.v[30] = 4
        self.assertEqual(np.flatnonzero(self.result()['cells']).tolist(), [30])

    def test_latent_difference_without_local_RGB_effect_is_excluded(self):
        self.v[30] = 4
        r = self.result()
        self.assertFalse(r['cells'].any())
        self.assertEqual(r['different_ID_zero_local_RGB_cells'], 1)

    def test_changed_RGB_same_ID_is_reported_alias(self):
        self.b[:, 25, 50] = 3
        r = self.result()
        self.assertFalse(r['cells'].any())
        self.assertEqual(r['changed_RGB_same_ID_cells'], 1)

    def test_RGB_effect_elsewhere_in_tile_outside_ROI_is_not_used(self):
        self.b[:, 26, 51] = 3
        self.v[30] = 4
        self.assertFalse(self.result()['cells'].any())

    def test_predivergence_and_pure_null_ball_do_not_rank(self):
        self.b[:, 25, 50] = 3
        self.v[30] = 4
        self.assertFalse(self.result(enabled=False)['cells'].any())

    def test_invalid_cache_ID_is_not_sanitized_into_supervision(self):
        self.v[30] = 512
        with self.assertRaisesRegex(ValueError, 'Valid frozen'):
            self.result()

    def test_same_logits_hinge_is_one(self):
        self.assertEqual(scalar_pair_margin([0, 0], [0, 0], 0, 1), 1)

    def test_correct_hinges_are_zero(self):
        self.assertEqual(scalar_pair_margin([1, 0], [0, 1], 0, 1), 0)

    def test_swapped_hinges_are_two(self):
        self.assertEqual(scalar_pair_margin([0, 1], [1, 0], 0, 1), 2)

    def test_one_arm_cannot_compensate_for_other(self):
        self.assertEqual(scalar_pair_margin([100, 0], [1, 0], 0, 1), 1)

    def test_alias_cannot_supply_ranking_reference(self):
        with self.assertRaises(ValueError):
            scalar_pair_margin([0], [0], 0, 0)

    def test_deduplicated_window_keeps_actual_event_owner(self):
        case = dict(root_id='actual', parent=4)
        real = dict(root_id='actual', stream='BRANCH', parent=4, arm='UP', start=-4)
        row = dict(root_id='canonical', stream='NATURAL', start=0,
            sampling_probability_rational='1/10', duplicate_owners=[real])
        self.assertEqual(resolve_event_owner(row, case, 'UP'), real)

    def test_equal_images_do_not_supply_missing_lineage(self):
        case = dict(root_id='actual', parent=4)
        row = dict(root_id='canonical', stream='NATURAL', start=0,
            sampling_probability_rational='1/10', rgb_equal=True)
        with self.assertRaisesRegex(ValueError, 'owner missing'):
            resolve_event_owner(row, case, 'UP')

    def test_zero_mass_event_window_is_not_silently_replaced(self):
        case = dict(root_id='actual', parent=4)
        row = dict(root_id='actual', stream='BRANCH', parent=4, arm='UP', start=-4,
            sampling_probability_rational='0')
        with self.assertRaisesRegex(ValueError, 'positive lawful mass'):
            resolve_event_owner(row, case, 'UP')

    def test_known_absent_arm_and_visible_other_arm_keep_signed_region(self):
        masks = np.zeros((2, 3, 64, 64), bool)
        masks[1, 2, 20, 20] = True
        known = np.ones((2, 3), bool)
        r = paired_object_regions(masks, known)
        self.assertTrue(r['eligible'][2])
        self.assertTrue(r['pixels'][2, 20, 20])

    def test_unknown_arm_cannot_be_substituted_for_known_absence(self):
        masks = np.zeros((2, 3, 64, 64), bool)
        masks[1, 2, 20, 20] = True
        known = np.ones((2, 3), bool)
        known[0, 2] = False
        r = paired_object_regions(masks, known)
        self.assertFalse(r['eligible'][2])
        self.assertFalse(r['pixels'].any())

    def test_both_known_empty_arms_have_no_perfect_object_score(self):
        r = paired_object_regions(np.zeros((2, 3, 64, 64), bool), np.ones((2, 3), bool))
        self.assertTrue(r['known_both'].all())
        self.assertFalse(r['eligible'].any())


class Schedule(unittest.TestCase):
    @staticmethod
    def units(npos=31, nnull=8):
        return [dict(kind=k, case=dict(root_id=f'root{i%13}', parent=i,
            pair='UP_vs_DOWN', h=1+i%16, family_id=f'{k}_family{i%7}'))
            for k, n in [('positive', npos), ('null', nnull)] for i in range(n)]

    def test_fixed_counts_cadence_and_full_coverage(self):
        u = self.units()
        r = paired_schedule(u)
        self.assertEqual(r['class_occurrences'], dict(positive=768, null=256))
        self.assertEqual(set(r['coverage']), {canonical_id(x) for x in u})
        self.assertEqual([e['global_update'] for e in r['events']], list(range(16, 8193, 16)))
        self.assertEqual(r['pair_occurrences'], 1024)
        self.assertEqual(r['arm_occurrences'], 2048)

    def test_actual_horizon_sum_not_assumed_h16(self):
        r = paired_schedule(self.units())
        actual = sum(2*p['horizon'] for e in r['events'] for p in e['rank_pairs'])
        self.assertEqual(actual, r['arm_generated_frames'])
        self.assertLess(actual, 32768)

    def test_deterministic_implementation_identity(self):
        self.assertEqual(paired_schedule(self.units()), paired_schedule(list(reversed(self.units()))))

    def test_empty_required_class_blocks(self):
        with self.assertRaises(ValueError):
            paired_schedule(self.units(nnull=0))

    def test_capacity_failure_does_not_subsample(self):
        with self.assertRaisesRegex(ValueError, 'Every lawful pair'):
            paired_schedule(self.units(npos=769))


class ObservableHistory(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((5, 64), np.uint16)
        self.key = history_key(self.z, [0, 1, 2, 3], [2], 1)

    def row(self, value, state, weight=1):
        return dict(key=self.key, target=np.full(64, value, np.int64),
            valid_cells=np.ones(64, bool), weight=weight, state_identity=state)

    def test_past_actions_participate_in_key(self):
        self.assertNotEqual(self.key, history_key(self.z, [0, 1, 2, 4], [2], 1))

    def test_current_action_participates_in_key(self):
        self.assertNotEqual(self.key, history_key(self.z, [0, 1, 2, 3], [3], 1))

    def test_full_five_grid_prime_participates(self):
        z = self.z.copy()
        z[0, 0] = 1
        self.assertNotEqual(self.key, history_key(z, [0, 1, 2, 3], [2], 1))

    def test_source_target_is_not_an_input(self):
        self.assertEqual(self.row(0, 'a')['key'], self.row(4, 'b')['key'])

    def test_different_actual_states_with_same_input_report_alias(self):
        r = ambiguity_summary([self.row(0, 'a'), self.row(4, 'b')], scope='UNIQUE')
        self.assertEqual(r['conflicting_observable_groups'], 1)
        self.assertEqual(r['finite_sample_deterministic_modal_accuracy_ceiling'], .5)

    def test_repeated_scope_uses_actual_multiplicity(self):
        r = ambiguity_summary([self.row(0, 'a', 3), self.row(4, 'b', 1)], scope='REPEATED')
        self.assertEqual(r['finite_sample_deterministic_modal_accuracy_ceiling'], .75)
        self.assertEqual(r['arm_step_occurrences'], 4)

    def test_same_actual_state_conflicting_targets_is_blocker(self):
        with self.assertRaisesRegex(ValueError, 'Same actual state'):
            ambiguity_summary([self.row(0, 'a'), self.row(4, 'a')], scope='UNIQUE')

    def test_invalid_cells_never_enter_denominator(self):
        r = self.row(1, 'a')
        r['valid_cells'][16:] = False
        a = ambiguity_summary([r], scope='UNIQUE')
        self.assertEqual(a['valid_cell_occurrences'], 16)

    def test_same_state_comparison_covers_nonreference_valid_cells(self):
        rows = [self.row(0, 'a'), self.row(1, 'a'), self.row(2, 'a')]
        rows[0]['valid_cells'][:] = False
        with self.assertRaisesRegex(ValueError, 'Same actual state'):
            ambiguity_summary(rows, scope='UNIQUE')


class TemporalArithmetic(unittest.TestCase):
    def setUp(self):
        self.zero = np.zeros((3, 64, 64))
        self.one = np.ones_like(self.zero)
        self.m = np.ones((64, 64), bool)

    def loss(self, a, b, c, d):
        return temporal_l1(a, b, c, d, self.m)

    def test_correct_signed_change_has_zero_error(self):
        self.assertEqual(self.loss(self.zero, self.one, self.zero, self.one), 0)

    def test_frozen_prediction_misses_real_source_change(self):
        self.assertEqual(self.loss(self.zero, self.zero, self.zero, self.one), 1)

    def test_wrong_sign_has_full_two_unit_error(self):
        self.assertEqual(self.loss(self.one, self.zero, self.zero, self.one), 2)

    def test_spurious_change_against_true_zero_is_penalized(self):
        self.assertEqual(self.loss(self.zero, self.one, self.zero, self.zero), 1)

    def test_constant_error_cancels_only_in_temporal_term(self):
        self.assertEqual(self.loss(self.one, self.one, self.zero, self.zero), 0)
        self.assertGreater(float(np.abs(self.one-self.zero).mean()), 0)

    def test_empty_support_is_unmeasured_not_zero_score(self):
        self.assertIsNone(temporal_l1(self.zero, self.zero, self.zero, self.zero, np.zeros_like(self.m)))


class Authorization(unittest.TestCase):
    def setUp(self):
        # Windows sandbox mkdtemp(0700) can create an inaccessible ACL. Keep
        # tiny, explicitly synthetic fixtures in the normal writable tree.
        root = Path(__file__).resolve().parents[1]
        folder = root/'.cache/quality_recovery/c4_20261203_r1/preparation/public_authority_fixtures'/uuid.uuid4().hex
        folder.mkdir(parents=True)
        self.packet = folder/'SYNTHETIC_PACKET.json'
        self.grant = folder/'SYNTHETIC_GRANT_NOT_AN_OWNER_DECISION.json'
        self.r = dict(scope=SOURCE_SCOPE, outline_sha256=OUTLINE_SHA256,
            forbidden=dict(neural_calls=0, GPU_jobs=0, DEV_reads=0),
            attempts=1, retries=0, resumes=0)
        self.packet.write_text(json.dumps(self.r), encoding='utf-8')
        self.g = dict(status='GRANTED', raw_reply='EXPLICIT SYNTHETIC FIXTURE ONLY',
            scope=SOURCE_SCOPE, packet_identity=fp(self.packet), approved_limits=self.r,
            explicit_C4_v12_scientific_design_adopted=True)

    def invoke(self):
        self.grant.write_text(json.dumps(self.g), encoding='utf-8')
        return authorize(self.packet, self.grant, verify_code=False)

    def test_exact_source_fixture_authority_only(self):
        r, g, audit = self.invoke()
        self.assertEqual(r['scope'], SOURCE_SCOPE)
        self.assertEqual(audit['packet_SHA256_passes'], 1)

    def test_not_granted_blocks_before_private_data(self):
        self.g['status'] = 'NOT_GRANTED'
        with self.assertRaises(PermissionError):
            self.invoke()

    def test_old_C3_scope_is_not_reused(self):
        self.g['scope'] = 'C3'
        with self.assertRaises(PermissionError):
            self.invoke()

    def test_changed_packet_bytes_invalidate_grant(self):
        self.packet.write_text(json.dumps(self.r)+' ', encoding='utf-8')
        with self.assertRaisesRegex(PermissionError, 'resource bytes'):
            self.invoke()

    def test_missing_prospective_objective_adoption_blocks(self):
        self.g['explicit_C4_v12_scientific_design_adopted'] = False
        with self.assertRaisesRegex(PermissionError, 'objective'):
            self.invoke()

    def test_zero_neural_boundary_is_enforced(self):
        self.r['forbidden']['neural_calls'] = 1
        self.packet.write_text(json.dumps(self.r), encoding='utf-8')
        self.g['packet_identity'] = fp(self.packet)
        with self.assertRaisesRegex(PermissionError, 'zero neural'):
            self.invoke()

    def test_automatic_retry_is_not_authorized(self):
        self.r['retries'] = 1
        self.packet.write_text(json.dumps(self.r), encoding='utf-8')
        self.g['packet_identity'] = fp(self.packet)
        with self.assertRaisesRegex(PermissionError, 'one bounded'):
            self.invoke()


if __name__ == '__main__':
    unittest.main()

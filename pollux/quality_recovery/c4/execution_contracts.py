"""Pure C4 accounting/adoption rules, with no private reads or neural code."""
from collections import defaultdict
import math


ORDINARY_HISTORICAL_FLOOR = .5884313880000036
MARGIN = 1.35


def remaining_updates(begin, end):
    if type(begin) is not int or type(end) is not int or not 0 <= begin <= end <= 8192:
        raise ValueError('Actual committed global-update interval')
    paired = end//16-begin//16
    return dict(ordinary_only=end-begin-paired, paired_full=paired,
                total=end-begin, begin_committed=begin, end_committed=end)


def timing_bounds(rows):
    """One event has two rank observations, not two independent samples.

    Every complete authorized same-type event is included. The actual cold
    maximum and slowest rank survive; the old C3 floor is retained for base.
    """
    groups = defaultdict(dict)
    for row in rows:
        if row['kind'] not in ('ordinary_only', 'paired_full') or row['rank'] not in (0, 1):
            raise ValueError('Named complete C4 update type and exact rank')
        if (not row['complete_global_effective_update'] or row['global_batch'] != 4
                or row['ordinary_microsteps_per_rank'] != 2 or row['precision'] != 'FP32'):
            raise ValueError('A microstep or inference forward is not a representative global update')
        seconds = row['seconds']
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Actual positive finite event duration')
        if row['kind'] == 'paired_full' and not row['full_autograd_and_all_losses']:
            raise ValueError('Paired timing includes base, full BPTT, decoder and every N6 loss')
        key = (row['event_id'], row['kind'])
        if row['rank'] in groups[key]:
            raise ValueError('Duplicate rank observation cannot fabricate another timing event')
        groups[key][row['rank']] = row
    maxima = dict(ordinary_only=0., paired_full=0.)
    samples = dict(ordinary_only=0, paired_full=0)
    maximal_pair = False
    for (event, kind), values in groups.items():
        if set(values) != {0, 1}:
            raise ValueError('Both actual ranks required for every priced event')
        if kind == 'paired_full':
            maximal_pair |= all(r['horizon'] == 16 for r in values.values())
        maxima[kind] = max(maxima[kind], *(r['seconds'] for r in values.values()))
        samples[kind] += 1
    if not all(samples.values()) or not maximal_pair:
        raise ValueError('Need measured ordinary and full h16 paired synchronized events before retained fit')
    return dict(ordinary_seconds=max(ORDINARY_HISTORICAL_FLOOR, maxima['ordinary_only']),
                paired_full_seconds=maxima['paired_full'], complete_global_event_samples=samples,
                measured_maxima=maxima, ordinary_historical_floor=ORDINARY_HISTORICAL_FLOOR,
                rank_duplicates_counted_as_samples=False, cold_outlier_discarded=False)


def prefit(*, begin, end, timings, elapsed, remaining_nonfit, shutdown,
           worker_cap, fit_cap, fit_nonupdate_remaining, fit_elapsed=0., margin=MARGIN):
    values = (elapsed, remaining_nonfit, shutdown, worker_cap, fit_cap,
              fit_nonupdate_remaining, fit_elapsed, margin)
    if any(not math.isfinite(float(v)) or v < 0 for v in values) or margin < MARGIN:
        raise ValueError('Nonnegative finite complete-route allowances and original margin')
    if fit_nonupdate_remaining > remaining_nonfit:
        raise ValueError('Fit loader/save overhead must also be in the worker nonfit allowance')
    n = remaining_updates(begin, end)
    raw_fit = (n['ordinary_only']*timings['ordinary_seconds']
        + n['paired_full']*timings['paired_full_seconds'])
    fit_remaining = margin*raw_fit
    required_worker = elapsed+fit_remaining+remaining_nonfit+shutdown
    required_fit_role = fit_elapsed+fit_remaining+fit_nonupdate_remaining
    return dict(complete_route_fits=required_worker <= worker_cap and required_fit_role <= fit_cap,
                worker_fits=required_worker <= worker_cap, fit_role_fits=required_fit_role <= fit_cap,
                raw_remaining_fit_seconds=raw_fit, conservative_remaining_fit_seconds=fit_remaining,
                required_worker_seconds=required_worker, required_fit_role_seconds=required_fit_role,
                worker_cap=worker_cap, fit_cap=fit_cap, elapsed=elapsed,
                remaining_nonfit=remaining_nonfit, shutdown=shutdown,
                fit_nonupdate_remaining=fit_nonupdate_remaining, margin=margin,
                counts=n, paired_time_already_includes_base=True, shutdown_charged_once=True)


def prospective_guards(original, warm_start):
    """Keep historical A8 bounds separate from new prospective safeguards."""
    m = 1/255
    return dict(ball=min(original['ball'], warm_start['ball']-m),
        assignment_gain=max(original['assignment_gain'], warm_start['assignment_gain']+m),
        background=min(original['background'], 1.10*warm_start['background']),
        whole_image=min(original['whole_image'], 1.10*warm_start['whole_image']))


def qualification(final, original, warm_start, *, support_complete, integrity_complete,
                  full_fit, delivery_complete, c0_reference, A8_technical_complete=True):
    lesser = ('ball','player','opponent','background','whole_image','matched_MAE','null_false_effect')
    larger = ('assignment_gain','signed_effect_improvement')
    gates = {}
    for key in lesser+larger:
        value = final.get(key)
        known = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        gates[key] = bool(known and (value <= original[key] if key in lesser else value >= original[key]))
    predictive = bool(support_complete and all(gates[k] for k in lesser[:5]))
    action = bool(support_complete and all(gates[k] for k in ('matched_MAE','assignment_gain',
        'signed_effect_improvement','null_false_effect')))
    unknown = any(not isinstance(final.get(k), (int, float)) or isinstance(final.get(k), bool)
                  or not math.isfinite(final[k]) for k in lesser+larger)
    secondary = any(isinstance(final.get(k), (int, float)) and not isinstance(final.get(k), bool)
        and math.isfinite(final[k]) and c0_reference[k]-final[k] >= 1/255
        for k in ('player', 'opponent'))
    tier = ('TECHNICAL_STOP' if not A8_technical_complete else
            'UNDERPOWERED_UNRESOLVED' if unknown or not support_complete else
            'BOTH_PASS' if predictive and action else 'PREDICTIVE_ONLY' if predictive else
            'ACTION_ONLY' if action else 'PARTIAL_SECONDARY_GAIN' if secondary else 'NO_UPGRADE')
    guard_bounds = prospective_guards(original, warm_start)
    guard_checks = {}
    for key, bound in guard_bounds.items():
        value = final.get(key)
        guard_checks[key] = bool(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and (value >= bound if key == 'assignment_gain' else value <= bound))
    guards = all(guard_checks.values())
    adopted = bool(predictive and action and guards and A8_technical_complete and integrity_complete and full_fit and delivery_complete)
    complete = bool(full_fit and A8_technical_complete and integrity_complete and delivery_complete)
    terminal = ('C4_COMPLETE_ADOPT_GO' if adopted else 'C4_COMPLETE_NOT_ADOPTED' if complete
                else 'C4_INCOMPLETE')
    return dict(original_A8_tier=tier, original_predictive_pass=predictive,
        original_action_pass=action, original_gate_results=gates,
        prospective_guard_bounds=guard_bounds, prospective_guard_results=guard_checks,
        prospective_guards_pass=guards, adopted=adopted, terminal=terminal,
        default_presentation_model='C4' if adopted else 'C0', R4_remains_adopted=True,
        held_out_evaluation_performed=False, independent_generalization='NOT_MEASURED',
        claim_scope='TRAIN_FEASIBILITY_ONLY')

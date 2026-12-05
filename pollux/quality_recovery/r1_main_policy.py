"""Prospective R1 policy. Pure metadata in/out; no arrays, simulator or model IO.

The immutable input contains five *already observed* frames' measurements and
four recorded past actions. Reachability is a source-selection hypothesis, not
a contact detector or a guarantee of a positive future intervention.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import math

ACTION_CODEBOOK = ("NOOP", "FIRE", "UP", "DOWN", "UPFIRE", "DOWNFIRE")
NATIVE_MEANINGS = ("NOOP", "FIRE", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE")
PULSE_MENU = (1, 2, 4, 8)
POLICY_VERSION = "r1_main_v32_past5_finite_arm_coverage_v2"


@dataclass(frozen=True)
class Observation:
    step: int
    ball: tuple[int, int, int, int] | None
    player: tuple[int, int, int, int] | None
    score: tuple[int, int]
    phase: str
    domain: str
    pixel_sha: str
    reward: float = 0.0
    terminal: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class PastWindow:
    root: str
    role: str
    observations: tuple[Observation, ...]
    actions: tuple[int, ...]

    def validate(self):
        if self.role not in {"TRAIN", "DEV"}:
            raise ValueError("Unmaterialized FINAL or exposed QA cannot be a new parent")
        if len(self.observations) != 5 or len(self.actions) != 4:
            raise ValueError("Need exactly five past/present observations and four past actions")
        if any(a not in range(6) for a in self.actions):
            raise ValueError("Illegal past action")
        steps = [o.step for o in self.observations]
        if steps != list(range(steps[-1] - 4, steps[-1] + 1)):
            raise ValueError("Context crosses a missing successor/reset")
        if any(o.terminal or o.truncated or o.reward for o in self.observations):
            raise ValueError("Context contains an episode/point boundary")
        if len({o.score for o in self.observations}) != 1:
            raise ValueError("Context crosses a score boundary")


def source_policy_id(root_index: int) -> str:
    return ("CORRELATED_UNIFORM", "TRACKING_MIX", "CORRELATED_UNIFORM", "MISS_MIX")[root_index % 4]


def natural_action(history: PastWindow | None, policy_id: str, draw: float, previous_block_action=0):
    """Returns action and its conditional sampling probability; no future fields."""
    if not 0 <= draw < 1:
        raise ValueError("Draw outside [0,1)")
    if policy_id == "CORRELATED_UNIFORM" or history is None:
        action = (0, 2, 3)[min(2, int(draw * 3))]
        return action, 1 / 3
    if policy_id not in {"TRACKING_MIX", "MISS_MIX"}:
        raise ValueError("Unregistered natural policy")
    history.validate()
    last = history.observations[-1]
    if last.ball is None or last.player is None:
        return (0, 2, 3)[min(2, int(draw * 3))], 1 / 3
    toward = 2 if sum(last.ball[1::2]) < sum(last.player[1::2]) else 3
    if policy_id == "MISS_MIX":
        toward = 3 if toward == 2 else 2
    return (toward, .6) if draw < .6 else (0, .2) if draw < .8 else (3 if toward == 2 else 2, .2)


def choose_parent(past: PastWindow, wanted="REACHABLE") -> dict:
    """Frozen past-only proxy; high-risk actuation envelope explicitly disclosed.

    Historical p01/p02 full-interior paddle boxes move 18--24 px/logical step,
    with acceleration and residual NOOP motion. We use a broad 0--24 envelope,
    not a calibrated constant-velocity guarantee. Future wall paths abstain.
    """
    if type(past) is not PastWindow:
        raise ValueError("Selection accepts only the frozen past-window type")
    past.validate()
    obs = past.observations[-3:]
    result = {"eligible": False, "reason": "UNKNOWN_NATIVE_SUPPORT", "tier": "NOT_AN_EFFECT_LABEL",
              "policy_version": POLICY_VERSION, "parent_step": obs[-1].step,
              "history_sha": hashlib.sha256(json.dumps(asdict(past), sort_keys=True).encode()).hexdigest(),
              "probability_given_registered_slot": 1.0}
    if wanted not in {"REACHABLE", "BALL_NEGATIVE_OPPORTUNITY"}:
        raise ValueError("Unregistered slot stratum")
    if any(o.ball is None or o.player is None or o.phase != "IN_PLAY" or o.domain != "FULL_NATIVE_STRICT" for o in obs):
        return result
    if any(o.player[0] != 140 or o.player[2] != 144 or o.player[3] - o.player[1] not in (15, 16) for o in obs):
        return {**result, "reason": "PARTIAL_PLAYER_GEOMETRY"}
    boxes = [o.ball for o in obs]
    if any((b[2] - b[0], b[3] - b[1]) != (2, 4) for b in boxes):
        return {**result, "reason": "BALL_MORPHOLOGY_UNSUPPORTED"}
    dx = [boxes[i + 1][0] - boxes[i][0] for i in range(2)]
    if wanted == "BALL_NEGATIVE_OPPORTUNITY":
        # A leftward middle-court ball cannot be assumed negative after branch;
        # this only registers a non-contact opportunity, whose outcome is measured.
        eligible = max(dx) < 0 and 40 <= boxes[-1][0] <= 104
        return {**result, "eligible": eligible, "reason": "LEFTWARD_NONCONTACT_PROXY" if eligible else "WRONG_NEGATIVE_STRATUM",
                "pulse_length": 4, "wanted_stratum": wanted}
    if min(dx) <= 0 or abs(dx[1] - dx[0]) > 1:
        return {**result, "reason": "NOT_STABLE_APPROACH"}
    vx = sum(dx) / 2
    tau = (140 - boxes[-1][2]) / vx
    if not 2 <= tau <= 16:
        return {**result, "reason": "ARRIVAL_OUTSIDE_DIRECT_TARGET_SLACK", "estimated_arrival": tau}
    dy = (boxes[-1][1] - boxes[0][1]) / 2
    projected = boxes[-1][1] + dy * tau
    # Do not reflect a speculative wall bounce into a confident interception.
    if not 38 <= min(boxes[-1][1], projected) or max(boxes[-1][3], projected + 4) > 190:
        return {**result, "reason": "POTENTIAL_WALL_PATH_UNKNOWN", "estimated_arrival": tau}
    p = obs[-1].player
    top, bottom = p[1], p[3]
    span = min(24 * tau, 160)
    low_top, high_top = max(34, top - span), min(178, top + span)
    incoming = (projected - 4, projected + 8)  # uncertainty, not fitted to outcomes
    possible_cover = incoming[1] > low_top and incoming[0] < high_top + (bottom - top)
    possible_miss = low_top + (bottom - top) + 4 < incoming[0] or high_top - 4 > incoming[1]
    stable_player = len({o.player for o in obs}) == 1
    arm_forecasts = []
    pulse = None
    # A continuous reachable cone is insufficient: the *actual finite tapes*
    # must contain a nominal covering arm and a distinct nominal missing arm.
    # Twenty px is a planning midpoint of recorded 18--24 displacements, not
    # an empirically fitted constant or a physical collision guarantee. NOOP
    # contributes a nominal position only with a stable recent paddle.
    for n in PULSE_MENU:
        displacement = 20 * min(n, tau)
        tops = {"UP": max(34, top - displacement), "DOWN": min(178, top + displacement)}
        if stable_player:
            tops["NOOP"] = top
        cover = [a for a, yy in tops.items() if projected + 4 > yy and projected < yy + bottom - top]
        miss = [a for a, yy in tops.items() if projected + 4 <= yy - 4 or projected >= yy + bottom - top + 4]
        arm_forecasts.append({"pulse": n, "nominal_top_by_arm": tops,
                              "nominal_covering_arms": cover, "nominal_missing_arms": miss})
        if pulse is None and cover and miss:
            pulse = n
    eligible = possible_cover and possible_miss and high_top - low_top >= 16 and pulse is not None
    return {**result, "eligible": eligible, "reason": "PLAUSIBLE_CONTRAST_NOT_GUARANTEED" if eligible else "NO_REACHABLE_COVERAGE_CONTRAST",
            "estimated_arrival": tau, "projected_ball_y_interval": incoming,
            "paddle_reachable_top_envelope": (low_top, high_top), "pulse_length": pulse,
            "wanted_stratum": wanted, "actuation_model": "HISTORICAL_ENVELOPE_AND_FINITE_TAPE_NOMINAL_PROXY_WITH_MOMENTUM_UNCERTAINTY",
            "planned_arm_forecasts": arm_forecasts, "NOOP_nominal_requires_stable_past": stable_player}


def arm_plan(pulse: int) -> list[dict]:
    if pulse not in PULSE_MENU:
        raise ValueError("Unregistered pulse length")
    return [{"arm": name, "future_actions": [action] * pulse + [0] * (32 - pulse),
             "parent_conditional_inclusion_probability": 1.0, "training_arm_weight": 1 / 3,
             "repeats": [0, 1], "repeat1_is_training": False}
            for name, action in (("UP", 2), ("DOWN", 3), ("NOOP", 0))]


def window_ownership(start: int, event_h: int | None, *, equal_history: bool, pulse=4, boundary=33):
    context = list(range(start, start + 5))
    past = list(range(start + 1, start + 5))
    targets = list(range(start + 5, start + 21))
    retained = [a for a in range(1, pulse + 1) if a in past or a in targets]
    if event_h is None:
        state = "UNKNOWN"
    elif not equal_history:
        state = "DIVERGENT_CONTEXT_NOT_SAME_STATE_CONTRAST"
    elif event_h >= boundary:
        state = "BOUNDARY_CENSORED"
    elif event_h not in targets:
        state = "EFFECT_AFTER_TARGET_WINDOW"
    elif not retained:
        state = "ACTION_EXPIRED"
    else:
        state = "COUNTERFACTUAL_ACTION_IN_CONTEXT"
    return {"context": context, "past_actions": past, "future_targets": targets,
            "action_token_positions": {a: 16 + 17 * (a - start - 1) for a in past + targets},
            "target_frame_token_positions": {h: list(range(17 * (h - start), 17 * (h - start) + 16)) for h in targets},
            "retained_contrast_steps": retained, "event_h": event_h, "state": state,
            "direct_16_target_eligibility": state == "COUNTERFACTUAL_ACTION_IN_CONTEXT"}


def free_running_memory(h: int):
    if not 1 <= h <= 32:
        raise ValueError("H outside registered rollout range")
    count = min(5 + h - 1, 20)
    observed = list(range(h - count, h))
    return {"h": h, "prior_frames": observed, "past_actions": list(range(observed[0] + 1, h)),
            "current_action": h, "real_future_inputs": False,
            "source_of_positive_prior_frames": "GENERATED_ONLY"}

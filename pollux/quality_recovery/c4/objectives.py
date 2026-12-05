"""Exact proposed C4 v1.2 losses; definition only, no implicit execution.

Global denominators must be computed from admitted source metadata BEFORE
the two ordinary forwards/backwards. No collectives, neural calls, target
selection from predictions, adaptive coefficients or extra backwards occur
inside this module. Neural numerical validation still requires its grant.
"""
from . import OBJECTS


AUXILIARY_DENOMINATORS = (
    "rollCE", "rollRGB", "roll_ball", "roll_player", "roll_opponent",
    "delta_ball", "delta_player", "delta_opponent",
    "pairID_ball", "pairID_player", "pairID_opponent",
    "time_ball", "time_player", "time_opponent",
)


def _zero(value):
    return value.sum()*0.


def _global_pair(value, present, denominator, world):
    """One local pair per rank; compensate DDP averaging exactly once."""
    if type(denominator) is not int or not 0 <= denominator <= world:
        raise ValueError("Exact source-only global eligible pair count")
    if present and denominator == 0:
        raise ValueError("Present local pair cannot have a zero global source denominator")
    return world*value/max(1, denominator) if present else _zero(value)


def _steps_mean(values, eligible):
    """Mean nonempty valid steps in one arm or pair, never a fake perfect score."""
    import torch
    eligible = eligible.bool()
    if values.shape != eligible.shape:
        raise ValueError("Independent step eligibility matches the reduced loss")
    count = int(eligible.sum())
    return (values.masked_select(eligible).sum()/max(1, count), count > 0)


def _arms_mean(values, eligible):
    """Eligible-frame mean inside each arm, then eligible-arm mean per pair."""
    import torch
    if values.shape != eligible.shape or values.shape[0] != 2:
        raise ValueError("Two independently reduced real arms")
    arm_values, present = [], []
    for arm in range(2):
        v, valid = _steps_mean(values[arm], eligible[arm])
        arm_values.append(v)
        present.append(valid)
    selected = [v for v, ok in zip(arm_values, present) if ok]
    return (torch.stack(selected).mean(), True) if selected else (_zero(values), False)


def _pixel_values(error, masks):
    import torch
    if error.shape[-3:] != (3, 64, 64) or masks.shape != error.shape[:-3]+(64, 64):
        raise ValueError("Source pixel region aligns with RGB error geometry")
    mask = masks.bool().detach()
    area = mask.sum((-2, -1))
    numerator = (error*mask.unsqueeze(-3)).sum((-3, -2, -1))
    return numerator/(3*area.clamp_min(1)), area > 0


def base_objective(outputs, batch, object_cells, object_eligible, *, native_frames, object_frames, world=2):
    import torch
    from torch.nn import functional as F
    from ..d2c2.losses import c2_loss
    if world != 2 or type(native_frames) is not int or native_frames <= 0:
        raise ValueError("Original complete global four-window native denominator")
    if len(object_frames) != 3 or any(type(n) is not int or n < 0 for n in object_frames):
        raise ValueError("Three independently frozen global object-frame denominators")
    logits = outputs[0]
    valid = batch['valid'].bool()
    expected = logits.shape[:2]+(3, 64)
    if object_cells.shape != expected or object_eligible.shape != logits.shape[:2]+(3,):
        raise ValueError("Native20 per-object source tile/eligibility geometry")
    masks = object_cells.bool().detach() & valid[:, :, None, None]
    eligible = object_eligible.bool().detach() & valid[:, :, None]
    if not torch.equal(masks.any(-1), eligible):
        raise ValueError("Empty/unknown object frames cannot become eligible zero losses")
    targets = torch.where(valid[:, :, None], batch['tokens'][:, 1:],
                          torch.zeros_like(batch['tokens'][:, 1:]))
    ce = F.cross_entropy(logits.reshape(-1, 512), targets.reshape(-1), reduction='none').reshape_as(targets)
    # Call the frozen complete C3 objective. Its original weighted token,
    # reward/end terms and native valid-position normalization are unchanged.
    native = world*c2_loss(outputs, batch['tokens'][:, 1:], batch['reward_labels'],
        batch['terminated'], valid, batch['cell_mask'], denominators=native_frames)
    per_frame = (ce[:, :, None]*masks).sum(-1)/masks.sum(-1).clamp_min(1)
    terms, numerators, local_counts = {}, {}, {}
    for obj, name in enumerate(OBJECTS):
        count = int(eligible[:, :, obj].sum())
        if object_frames[obj] < count:
            raise ValueError("Global source object denominator cannot be smaller than this microbatch")
        numerator = per_frame[:, :, obj].masked_select(eligible[:, :, obj]).sum()
        terms[name] = world*numerator/max(1, object_frames[obj])
        numerators[name], local_counts[name] = numerator, count
    total = native+.50*sum(terms.values())
    return dict(loss=total, native_C3=native, object_terms=terms,
                local_object_numerators=numerators, local_object_frames=local_counts,
                global_object_frames=tuple(object_frames), global_native_frames=native_frames,
                auxiliary_accumulation_divisor=1)


def auxiliary_objective(generated, source, *, global_pairs, world=2):
    """All ten N6 top-level auxiliary components from ONE existing rollout."""
    import torch
    from torch.nn import functional as F
    if set(global_pairs) != set(AUXILIARY_DENOMINATORS) or world != 2:
        raise ValueError("Every independent pair denominator must be frozen before forward/backward")
    logits, rgb = generated['logits'], generated['rgb']
    if logits.ndim != 4 or logits.shape[0] != 2 or logits.shape[-2:] != (64, 512):
        raise ValueError("One two-arm generated-only logits trajectory")
    h = logits.shape[1]
    if not 1 <= h <= 16 or rgb.shape != (2, h, 3, 64, 64):
        raise ValueError("Exact source event horizon, both complete RGB trajectories")
    if source['target_ids'].dtype != torch.int64:
        raise ValueError("Explicit int64 source cache labels required before supervised loss")
    if rgb.dtype != torch.float32 or source['rgb'].dtype != torch.float32:
        raise ValueError("Actual source and hard-decoded frames use FP32 RGB01")
    if not bool(torch.isfinite(source['rgb']).all()) or bool((source['rgb'] < 0).any() | (source['rgb'] > 1).any()):
        raise ValueError("Source RGB conversion must preserve the admitted RGB01 convention")
    targets = source['target_ids'].detach()
    truth = source['rgb'].detach()
    valid = source['valid_cells'].bool().detach()
    pixel_valid = source['valid_pixels'].bool().detach()
    objects = source['object_pixels'].bool().detach()
    paired = source['paired_object_pixels'].bool().detach()
    ranking = source['pairID_cells'].bool().detach()
    if (targets.shape != (2, h, 64) or valid.shape != targets.shape
            or truth.shape != rgb.shape or pixel_valid.shape != (2, h, 64, 64)
            or objects.shape != (2, h, 3, 64, 64)
            or paired.shape != (h, 3, 64, 64) or ranking.shape != (h, 3, 64)):
        raise ValueError("Frozen source ID/RGB/region ownership, clocks and dimensions")
    if truth.requires_grad or source['rgb'].requires_grad or source['target_ids'].requires_grad:
        raise ValueError("Source targets are constants, not trainable model outputs")
    safe = torch.where(valid, targets, torch.zeros_like(targets))
    if bool((safe < 0).any() | (safe > 511).any()):
        raise ValueError("All valid target IDs belong to the frozen R4 vocabulary")
    if not bool(valid.flatten(1).any(1).all()):
        raise ValueError("Both source arms must have actual lawful targets")
    ce = F.cross_entropy(logits.reshape(-1, 512), safe.reshape(-1), reduction='none').reshape_as(safe)
    local, present = {}, {}
    within_arm_ce = (ce*valid).sum((1, 2))/valid.sum((1, 2)).clamp_min(1)
    local['rollCE'], present['rollCE'] = within_arm_ce.mean(), True
    error = (rgb-truth).abs()
    values, eligible = _pixel_values(error, pixel_valid)
    local['rollRGB'], present['rollRGB'] = _arms_mean(values, eligible)
    for obj, name in enumerate(OBJECTS):
        region = objects[:, :, obj] & pixel_valid
        values, eligible = _pixel_values(error, region)
        local['roll_'+name], present['roll_'+name] = _arms_mean(values, eligible)
    # Between-arm signed differences always match actual raw source deltas.
    delta_error = ((rgb[0]-rgb[1])-(truth[0]-truth[1])).abs()
    joint_valid = pixel_valid.all(0)
    anchor = int(source['event_h'])-1
    if anchor != h-1:
        raise ValueError("Actual registered event anchor ends its own unroll")
    anchor_roi = source['anchor_ball_pixels'].bool().detach() & joint_valid[anchor]
    if anchor_roi.shape != (64, 64) or not bool(anchor_roi.any()):
        raise ValueError("Registered nonempty source-only ball ROI")
    local['delta_ball'], present['delta_ball'] = _pixel_values(delta_error[anchor], anchor_roi)
    present['delta_ball'] = bool(present['delta_ball'])
    for obj, name in ((1, 'player'), (2, 'opponent')):
        values, eligible = _pixel_values(delta_error, paired[:, obj] & joint_valid)
        local['delta_'+name], present['delta_'+name] = _steps_mean(values, eligible)
    # Independent correct-vs-swapped one-nat hinges reuse the same arm logits.
    u, v = safe[0], safe[1]
    s_a = logits[0].gather(-1, u[:, :, None]).squeeze(-1)-logits[0].gather(-1, v[:, :, None]).squeeze(-1)
    s_b = logits[1].gather(-1, v[:, :, None]).squeeze(-1)-logits[1].gather(-1, u[:, :, None]).squeeze(-1)
    hinge = .50*(F.relu(1.-s_a)+F.relu(1.-s_b))
    for obj, name in enumerate(OBJECTS):
        m = ranking[:, obj]
        if bool((m & ((u == v) | ~valid.all(0))).any()):
            raise ValueError("Source-qualified pairID cannot rank aliases or invalid target cells")
        area = m.sum(-1)
        values = (hinge*m).sum(-1)/area.clamp_min(1)
        local['pairID_'+name], present['pairID_'+name] = _steps_mean(values, area > 0)
    # N6 j=2..h: gradients remain through BOTH generated consecutive frames.
    time_error = ((rgb[:, 1:]-rgb[:, :-1])-(truth[:, 1:]-truth[:, :-1])).abs()
    adjacent_valid = pixel_valid[:, 1:] & pixel_valid[:, :-1]
    for obj, name in enumerate(OBJECTS):
        m = objects[:, 1:, obj] & adjacent_valid
        values, eligible = _pixel_values(time_error, m)
        local['time_'+name], present['time_'+name] = _arms_mean(values, eligible)
    terms = {name: _global_pair(local[name], present[name], global_pairs[name], world)
             for name in AUXILIARY_DENOMINATORS}
    terms['pairID'] = sum(terms['pairID_'+name] for name in OBJECTS)/3
    terms['temporal'] = sum(terms['time_'+name] for name in OBJECTS)/3
    total = (terms['rollCE']+terms['rollRGB']+terms['roll_ball']
        +.50*terms['roll_player']+.50*terms['roll_opponent']
        +2.*terms['delta_ball']+terms['delta_player']+.50*terms['delta_opponent']
        +terms['pairID']+.50*terms['temporal'])
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("Finite complete C4 auxiliary objective")
    return dict(loss=total, terms=terms, local_pair_values=local,
                local_pair_eligible=present, global_pairs=dict(global_pairs),
                source_event_h=h, top_level_components=10,
                fixed_outer_multiplier=2., auxiliary_accumulation_divisor=1)

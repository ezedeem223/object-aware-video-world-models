"""Image-derived reference ROIs, fixed full-court detector and paired pixel metrics."""
import cv2
import numpy as np

from pollux.offline import object_mask, BACKGROUND, COLORS

OBJECTS = ('ball', 'player', 'opponent')
METHODS = ('AE_target', 'RGB_persistence', 'token_persistence', 'model_generated_1step')
DETECTOR = {'foreground_fraction_min': .15, 'color_line_max_residual': .06,
            'min_component_pixels': 1, 'max_component_pixels': 12,
            'court_xyxy': [8, 11, 56, 59],
            'required_precision': .95, 'required_recall': .95,
            'required_mean_center_error_pixels': 1., 'match_radius_pixels': 2.,
            'min_positive_controls': 20, 'min_negative_controls': 5,
            'threshold_origin': 'fixed analytic native palette mixture; no Validation outcome tuning'}


def reference_masks(boxes, real_reference=None):
    masks, flags = {}, {}
    for name in OBJECTS:
        box = boxes[name]
        reason = None
        if box is None:
            reason = 'not_visible_native_RGB'
        elif (len(box) != 4 or any(type(v) is not int for v in box)
              or not (0 <= box[0] < box[2] <= 160 and 34 <= box[1] < box[3] <= 194)
              or (name == 'ball' and not (20 <= box[0] < box[2] <= 140))):
            reason = 'invalid_native_reference_box'
        mask = object_mask(box, padding=0, interpolation='area') if reason is None else np.zeros((64, 64), bool)
        if reason is None and not mask.any():
            reason = 'empty_projected_ROI'
        masks[name] = mask
        flags[name] = {'visible': box is not None, 'valid': reason is None,
                       'exclusion': reason, 'ROI_pixels': int(mask.sum())}
    nominal_foreground = np.logical_or.reduce([masks[n] for n in OBJECTS])
    court = np.zeros((64, 64), bool)
    court[11:59] = True
    score = np.zeros((64, 64), bool)
    score[:11] = True
    edges = ~(court | score)
    mismatch = np.zeros((64, 64), bool)
    if real_reference is not None:
        actual = real_reference.astype(np.float32)/(255 if real_reference.dtype == np.uint8 else 1)
        mismatch = (np.abs(actual-reference_render(boxes)).max(0) > 2/255) & court
        for name in OBJECTS:
            flags[name]['projection_mismatch_pixels'] = int((mismatch & masks[name]).sum())
            flags[name]['touches_mixed_score_border'] = bool((masks[name] & ~court).any())
            flags[name]['nominal_ROI_pixels'] = int(masks[name].sum())
            if flags[name]['valid'] and (flags[name]['projection_mismatch_pixels'] or flags[name]['touches_mixed_score_border']):
                flags[name]['valid'] = False
                flags[name]['exclusion'] = ('mixed_score_border_ROI' if flags[name]['touches_mixed_score_border']
                                             else 'RGB_projection_inconsistent_or_occluded')
                flags[name]['ROI_pixels'] = 0
                masks[name] = np.zeros((64, 64), bool)
    foreground = np.logical_or.reduce([masks[n] for n in OBJECTS])
    ambiguous = (nominal_foreground & ~foreground) | mismatch
    masks.update(foreground=foreground, background=court & ~nominal_foreground & ~mismatch, court=court,
                 ambiguous_reference=ambiguous,
                 scoreboard=score, lower_edge=edges)
    flags['projected_class_overlap_pixels'] = int(sum(masks[n].astype(int) for n in OBJECTS).clip(0, 3).__gt__(1).sum())
    return masks, flags


def reference_render(boxes):
    raw = np.broadcast_to(BACKGROUND, (210, 160, 3)).copy()
    for name in OBJECTS:
        if boxes[name] is not None:
            x0, y0, x1, y1 = boxes[name]
            raw[y0:y1, x0:x1] = np.asarray(COLORS[name], np.float32)/255
    return cv2.resize(raw, (64, 64), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


def audit_reference(frame, boxes):
    """Check rectangular palette projection on interior court, independently of model."""
    masks, flags = reference_masks(boxes)
    expected = reference_render(boxes)
    court = masks['court'].copy()
    # y=11..58 excludes mixed score/border rows after area resize.
    error = np.abs(frame.astype(np.float32)/255 - expected)
    mismatch = (error.max(0) > 2/255) & court
    validated_masks, validated_flags = reference_masks(boxes, frame)
    return {'court_palette_mismatch_pixels': int(mismatch.sum()),
            'mismatch_outside_nominal_object_ROIs': int((mismatch & ~masks['foreground']).sum()),
            'court_max_palette_error': float(error[:, court].max()),
            'flags': validated_flags}


def scene(boxes_current, boxes_next):
    a, b = boxes_current['ball'], boxes_next['ball']
    if b is None:
        return 'ball_not_visible'
    if a is None:
        return 'ball_appears'
    if a == b:
        return 'quiet_ball'
    if (b[0]+b[2])/2 <= 32 or (b[0]+b[2])/2 >= 128:
        return 'moving_near_paddle'
    return 'moving_open_court'


def mean_roi(error, mask):
    return float(error[:, mask].mean(dtype=np.float64)) if mask.any() else None


def image_metrics(prediction, target, boxes):
    if prediction.shape != (3, 64, 64) or target.shape != prediction.shape:
        raise ValueError('Metric shape differs')
    if (not np.isfinite(prediction).all() or not np.isfinite(target).all()
            or prediction.min() < 0 or prediction.max() > 1 or target.min() < 0 or target.max() > 1):
        raise ValueError('Metrics require finite RGB [0,1]')
    masks, flags = reference_masks(boxes, target)
    error = np.abs(prediction.astype(np.float64) - target.astype(np.float64))
    row = {'global_L1': float(error.mean())}
    row.update({name+'_ROI_L1': mean_roi(error, mask) for name, mask in masks.items()})
    available = [row[name+'_ROI_L1'] for name in OBJECTS if flags[name]['valid']]
    row['equal_class_L1'] = float(np.mean(available)) if available else None
    row['object_classes_in_equal_mean'] = len(available)
    return row


def detect_ball(image):
    """Search the complete fixed court; never accepts the target reference box."""
    rgb = image.transpose(1, 2, 0).astype(np.float64)
    direction = np.asarray(COLORS['ball'])/255 - BACKGROUND
    difference = rgb - BACKGROUND
    fraction = (difference * direction).sum(-1) / (direction @ direction)
    residual = np.abs(difference - fraction[..., None] * direction).max(-1)
    mask = (fraction >= DETECTOR['foreground_fraction_min']) & (residual <= DETECTOR['color_line_max_residual'])
    x0, y0, x1, y1 = DETECTOR['court_xyxy']
    court = np.zeros_like(mask)
    court[y0:y1, x0:x1] = True
    mask &= court
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    centers = []
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        if DETECTOR['min_component_pixels'] <= area <= DETECTOR['max_component_pixels']:
            ys, xs = np.where(labels == label)
            weights = np.maximum(fraction[ys, xs], 0)
            centers.append([float(np.average(xs+.5, weights=weights)), float(np.average(ys+.5, weights=weights))])
    return centers


def reference_center(box):
    if box is None:
        return None
    return np.array([(box[0]+box[2])/2 * 64/160, (box[1]+box[3])/2 * 64/210])


def detector_quality(images, boxes):
    tp = fp = fn = positives = negatives = 0
    errors = []
    for image, reference in zip(images, boxes):
        centers = detect_ball(image)
        expected = reference_center(reference['ball'])
        if expected is None:
            negatives += 1
            fp += len(centers)
            continue
        positives += 1
        distances = [float(np.linalg.norm(np.array(c)-expected)) for c in centers]
        if distances and min(distances) <= DETECTOR['match_radius_pixels']:
            tp += 1
            fp += len(centers)-1
            errors.append(min(distances))
        else:
            fn += 1
            fp += len(centers)
    precision = tp/(tp+fp) if tp+fp else None
    recall = tp/(tp+fn) if tp+fn else None
    center = float(np.mean(errors)) if errors else None
    reliable = (positives >= DETECTOR['min_positive_controls'] and negatives >= DETECTOR['min_negative_controls']
                and precision is not None and precision >= DETECTOR['required_precision']
                and recall >= DETECTOR['required_recall'] and center is not None
                and center <= DETECTOR['required_mean_center_error_pixels'])
    return {'true_positive': tp, 'false_positive_components': fp, 'false_negative': fn,
            'positive_images': positives, 'negative_images': negatives, 'precision': precision,
            'recall': recall, 'mean_matched_center_error_pixels': center, 'reliable': bool(reliable)}


def aggregate(rows, methods=METHODS):
    """Equal observation/transition means, explicit nonmissing denominators; no CIs."""
    result = {'units': len(rows), 'methods': {}}
    for method in methods:
        available_rows = [r[method] for r in rows if method in r]
        if not available_rows:
            continue
        columns = sorted(set().union(*(r.keys() for r in available_rows)))
        result['methods'][method] = {}
        for column in columns:
            values = [r[column] for r in available_rows if r[column] is not None]
            result['methods'][method][column] = {'mean': float(np.mean(values)) if values else None,
                                                 'n': len(values), 'missing': len(available_rows)-len(values)}
    deltas = [r['delta_ball_ROI_L1'] for r in rows if r.get('delta_ball_ROI_L1') is not None]
    result['primary_paired_delta_ball_ROI_L1'] = {
        'mean': float(np.mean(deltas)) if deltas else None, 'n': len(deltas), 'excluded': len(rows)-len(deltas),
        'negative_favors_model': True, 'median': float(np.median(deltas)) if deltas else None,
        'model_lower_count': int(sum(v < 0 for v in deltas)), 'copy_lower_count': int(sum(v > 0 for v in deltas)),
        'exact_ties': int(sum(v == 0 for v in deltas))}
    return result

"""Frozen prior independent cold source predicates; source provenance in preparation.

Generated from pq1_preflight_verify.py and pq1_e1v2_r2_verify.py by AST selection.
No production A/B/capture/selection/aggregation module is imported or called.
This shared historical cold basis is disclosed, not external validation.
"""
from .ps7_common import sha_json
import hashlib

def raw_observation(image, ram, reward, term, trunc):
    import numpy as np

    def rectangle(color, x=None, ball=False):
        yy, xx = np.nonzero(np.all(image[34:194] == color, axis=2))
        if len(xx) == 0:
            return None
        xmin, xmax = (int(xx.min()), int(xx.max()) + 1)
        ymin, ymax = (int(yy.min()) + 34, int(yy.max()) + 35)
        if ball:
            if (xmax - xmin, ymax - ymin) != (2, 4) or len(xx) != 8:
                return None
        elif xmax - xmin != 4 or not 1 <= ymax - ymin <= 16 or len(xx) != 4 * (ymax - ymin) or (xmin != x):
            return None
        return (xmin, ymin, xmax, ymax)
    ball = rectangle((236, 236, 236), ball=True)
    if ball is None or int(ram[49]) <= 49 or int(ram[54]) == 0 or (ball[:2] != (int(ram[49]) - 49, int(ram[54]) - 14)):
        ball = None
    return {'ball': ball, 'player': rectangle((92, 186, 92), 140), 'opponent': rectangle((213, 130, 74), 16), 'score': tuple((int(x) for x in ram[13:15])), 'reward': float(reward), 'terminal': bool(term), 'truncated': bool(trunc), 'raw_pixels': int(np.count_nonzero(np.all(image[34:194] == 236, axis=2)))}

def opportunity(sequence, elapsed):
    if elapsed < 32 or len(sequence) < 3:
        return False
    three = sequence[-3:]
    if any((r['ball'] is None or r['reward'] or r['terminal'] or r['truncated'] for r in three)):
        return False
    if len({r['score'] for r in three}) != 1:
        return False
    player = three[-1]['player']
    balls = [r['ball'] for r in three]
    if player is None or player[3] - player[1] not in (15, 16) or (not 104 <= balls[-1][0] <= 128):
        return False
    increments = [balls[1][0] - balls[0][0], balls[2][0] - balls[1][0]]
    if any((v <= 0 for v in increments)):
        return False
    speed = sum(increments) / 2
    seconds = (138 - balls[-1][0]) / speed
    if not 0 < seconds <= 32:
        return False
    height = balls[-1][1] + (balls[-1][1] - balls[0][1]) / 2 * seconds
    remainder = (height - 34) % 312
    projected = 34 + min(remainder, 312 - remainder)
    return projected + 4 > player[1] - 96 and projected < player[3] + 96

def validate_tape(data):
    import numpy as np
    n = len(data['actions'])
    expected = {'native_rgb': ((n, 210, 160, 3), np.uint8), 'frames': ((n, 3, 64, 64), np.uint8), 'ram': ((n, 128), np.uint8), 'actions': ((n,), np.int64), 'rewards': ((n,), np.float64), 'terminated': ((n,), np.bool_), 'truncated': ((n,), np.bool_), 'clock': ((n,), np.int64), 'ALE_frame_number': ((n,), np.int64), 'ALE_episode_frame_number': ((n,), np.int64)}
    return all((k in data and data[k].shape == shape and (data[k].dtype == dtype) for k, (shape, dtype) in expected.items()))

def raw_seq(data):
    return [raw_observation(im, data['ram'][i], data['rewards'][i], data['terminated'][i], data['truncated'][i]) for i, im in enumerate(data['native_rgb'])]

def raw_boundary(seq, parent):
    previous = parent['score']
    for i, r in enumerate(seq, 1):
        if r['reward'] != 0 or r['score'] != previous or r['terminal'] or r['truncated'] or (r['raw_pixels'] == 0):
            return i
        previous = r['score']
    return len(seq) + 1

def raw_pair(left, right, past):
    bound = min(raw_boundary(left, past[-1]), raw_boundary(right, past[-1]))
    out = []
    first = None
    for j, (x, y) in enumerate(zip(left, right)):
        h = j + 1
        label = 'UNKNOWN'
        if x['ball'] is not None and y['ball'] is not None:
            if x['ball'] == y['ball']:
                label = 'NO_BALL_EFFECT'
            elif h >= bound:
                label = 'BALL_EFFECT_DOWNSTREAM'
            else:
                a = (past + left[:j])[-2:]
                b = (past + right[:j])[-2:]
                common = len(a) == len(b) == 2 and all((p['ball'] is not None and q['ball'] is not None and (p['ball'] == q['ball']) for p, q in zip(a, b)))
                opponent_or_wall = any((r['ball'][0] <= 26 or r['ball'][1] <= 35 or r['ball'][3] >= 193 for r in (x, y)))
                if first is not None or (common and (not opponent_or_wall)):
                    first = first or h
                    label = 'E1_PRE_SCORE'
        out.append(label)
    control = {'STRICT_NO_EFFECT': [], 'PADDLE_ONLY_BALL_NEGATIVE': []}
    for h in range(1, min(len(left), len(right), bound - 1) - 1):
        pp = list(zip(left[h - 1:h + 2], right[h - 1:h + 2]))
        if len(pp) != 3 or any((a[k] is None or b[k] is None for a, b in pp for k in ('ball', 'player', 'opponent'))):
            continue
        if any((a['score'] != b['score'] or a['reward'] or b['reward'] or (a['ball'] != b['ball']) or (a['opponent'] != b['opponent']) for a, b in pp)):
            continue
        diff = [a['player'] != b['player'] for a, b in pp]
        if not any(diff):
            control['STRICT_NO_EFFECT'].append([h, h + 2])
        elif sum(diff) >= 2:
            control['PADDLE_ONLY_BALL_NEGATIVE'].append([h, h + 2])
    return (out, control, bound)

def rgb_objects(image):
    import numpy as np
    result = {}
    for name, color in {'ball': [236, 236, 236], 'player': [92, 186, 92], 'opponent': [213, 130, 74]}.items():
        field = np.all(image[34:194] == color, axis=2)
        if name == 'ball':
            field[:, :20] = False
            field[:, 140:] = False
        yy, xx = np.where(field)
        result[name] = [int(xx.min()), int(yy.min()) + 34, int(xx.max()) + 1, int(yy.max()) + 35] if len(xx) else None
    return result

def cold_signatures(frames, actions, native, source, root, geometry):
    import numpy as np
    boxes = [rgb_objects(im) for im in native]
    valid = [geometry(b, f)[1]['ball']['valid'] for b, f in zip(boxes, frames)]
    rows = []
    for offset in range(len(frames) - 20):
        selected = [boxes[k]['ball'] for k in range(offset, offset + 21) if valid[k]]
        if len(selected) < 8 or len({tuple(b) for b in selected}) < 2:
            continue
        values = {'full': hashlib.sha256(np.ascontiguousarray(frames[offset:offset + 21]).tobytes()).hexdigest(), 'court': hashlib.sha256(np.ascontiguousarray(frames[offset:offset + 21, :, 11:59, :]).tobytes()).hexdigest(), 'objects': sha_json([{name: b[name] for name in ('ball', 'player', 'opponent')} for b in boxes[offset:offset + 21]])}
        for name, h in values.items():
            rows.append((name, h, root, source, offset))
    return rows

def policy_action(image, draw):
    import numpy as np

    def rectangle(color, width, height=None):
        yy, xx = np.where(np.all(image[34:194] == color, axis=2))
        if not len(xx):
            return None
        x0, x1 = (int(xx.min()), int(xx.max()) + 1)
        y0, y1 = (int(yy.min()) + 34, int(yy.max()) + 35)
        if x1 - x0 != width or len(xx) != (x1 - x0) * (y1 - y0):
            return None
        if height is not None and y1 - y0 != height:
            return None
        if height is None and (not 1 <= y1 - y0 <= 16):
            return None
        return (x0, y0, x1, y1)
    b = rectangle([236, 236, 236], 2, 4)
    p = rectangle([92, 186, 92], 4)
    if b is None or p is None:
        return 0 if draw < 1 / 3 else 2 if draw < 2 / 3 else 3
    dy = (b[1] + b[3] - p[1] - p[3]) / 2
    if -8 <= dy <= 8:
        return 0 if draw < 0.6 else 2 if draw < 0.8 else 3
    if draw < 0.6:
        return 2 if dy < 0 else 3
    if draw < 0.8:
        return 0
    return 3 if dy < 0 else 2

def raw_interaction_valid(seq, parent, event):
    lo, hi = event['interval']
    kind = event['kind']
    if kind == 'PLAYER_REBOUND_CONSISTENT':
        peak = lo - 1
        flat = hi - lo - 1
        start = peak - 2
        end = peak + flat + 2
        if flat not in (0, 1) or start < 0 or end >= len(seq) or (end + 1 >= raw_boundary(seq, parent)):
            return False
        window = seq[start:end + 1]
        if any((o['ball'] is None or o['player'] is None or o['player'][3] - o['player'][1] not in (15, 16) for o in window)):
            return False
        xx = [o['ball'][0] for o in window]
        p = 2 + flat
        if not xx[0] < xx[1] < xx[2] or (flat and xx[3] != xx[2]) or (not xx[p] > xx[p + 1] > xx[p + 2]):
            return False
        step = max(xx[1] - xx[0], xx[2] - xx[1])
        near = window[2:p + 2]
        return xx[2] >= 130 and xx[2] + 2 + step >= 140 and (max(xx[p] - xx[p + 1], xx[p + 1] - xx[p + 2]) <= 2 * step + 2) and (min((o['ball'][1] for o in near)) < max((o['player'][3] for o in near))) and (max((o['ball'][3] for o in near)) > min((o['player'][1] for o in near))) and (not any((o['ball'][1] <= 34 or o['ball'][3] >= 194 for o in near)))
    if kind == 'PLAYER_MISS_CONSISTENT':
        if hi != lo + 1 or lo < 1 or hi > len(seq):
            return False
        a, b = (seq[lo - 1], seq[hi - 1])
        if a['ball'] is None or b['ball'] is None or b['player'] is None:
            return False
        ball = b['ball']
        p = b['player']
        geometric = ball[0] >= 144 and ball[0] > a['ball'][0] and (p[3] - p[1] in (15, 16)) and (ball[3] <= p[1] or ball[1] >= p[3])
        later = any((o['reward'] < 0 and o['score'][0] > (parent if j == 0 else seq[j - 1])['score'][0] for j, o in enumerate(seq) if j + 1 in event['support'] and j + 1 > hi))
        return geometric and later
    return False

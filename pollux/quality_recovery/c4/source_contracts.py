"""Pure source/arithmetic contracts for the proposed C4 intervention.

Importing this module never opens private data or imports a neural framework.
These functions establish source eligibility, not learned motion or control.
"""
from collections import Counter, defaultdict
import hashlib
import json
import random
import struct

from . import OBJECTS, SEED


KNOWN = frozenset(("VISIBLE_RGB_PROJECTED_SUPPORT", "KNOWN_ABSENT_RGB"))
STATES = KNOWN | {"UNKNOWN", "AMBIGUOUS_PROJECTED_OVERLAP"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_id(unit):
    c = unit["case"]
    return "|".join(map(str, (c["root_id"], c["parent"], c["pair"], c["h"], unit["kind"])))


def resolve_event_owner(index_row, case, arm):
    """A deduplicated window can have multiple REAL registered owners.

    Return the exact event's original owner metadata. Equal pixels/codes never
    establish a replacement owner. The ordinary sampler remains canonical.
    """
    from fractions import Fraction
    require(Fraction(index_row['sampling_probability_rational']) > 0,
            "Event canonical window has original positive lawful mass")
    matching = {}
    for view in [index_row]+list(index_row.get('duplicate_owners', [])):
        identity = (view['root_id'], view['stream'], view.get('parent'), view.get('arm'), int(view['start']))
        wanted = (case['root_id'], 'BRANCH', case['parent'], arm, -4)
        if identity == wanted:
            matching[identity] = view
    require(len(matching) == 1, "Exact registered event owner missing from canonical/duplicate ownership proof")
    return next(iter(matching.values()))


def dilate_once(mask):
    """Clipped square radius one; input is always the undilated core union."""
    import numpy as np
    a = np.asarray(mask)
    require(a.dtype == np.bool_ and a.shape[-2:] == (64, 64), "Boolean RGB64 core support")
    out = np.zeros_like(a)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sy, ey = max(0, -dy), min(64, 64-dy)
            sx, ex = max(0, -dx), min(64, 64-dx)
            out[..., sy+dy:ey+dy, sx+dx:ex+dx] |= a[..., sy:ey, sx:ex]
    return out


def tiles(mask):
    import numpy as np
    a = np.asarray(mask)
    require(a.dtype == np.bool_ and a.shape[-2:] == (64, 64), "Boolean source pixel mask")
    return a.reshape(*a.shape[:-2], 8, 8, 8, 8).any(axis=(-3, -1)).reshape(*a.shape[:-2], 64)


def owner_knowledge(cores, statuses):
    import numpy as np
    c = np.asarray(cores)
    s = np.asarray(statuses)
    require(c.dtype == np.bool_ and c.shape[-3:] == (3, 64, 64), "Original three undilated source cores")
    require(s.shape == c.shape[:-2], "Status per original owner and object")
    require(set(s.flat) <= STATES, "No invented visibility/absence state")
    area = c.reshape(*c.shape[:-2], -1).sum(-1)
    require(not ((s == "KNOWN_ABSENT_RGB") & (area != 0)).any(), "Known absence has an empty original core")
    require(not ((s == "VISIBLE_RGB_PROJECTED_SUPPORT") & (area == 0)).any(), "Verified visible core is nonempty")
    return np.isin(s, tuple(KNOWN))


def transition_support(previous, current, previous_status, current_status):
    """Unknown at either time excludes only the relevant object's loss.

    Source pixels at vacated locations remain in the region. Their target is
    supplied separately as the actual NEXT frame, never an invented fill.
    """
    import numpy as np
    p, q = np.asarray(previous), np.asarray(current)
    require(p.shape == q.shape, "Same previous/current source geometry")
    known = owner_knowledge(p, previous_status) & owner_knowledge(q, current_status)
    union = dilate_once(p | q)
    nonempty = union.reshape(*union.shape[:-2], -1).any(-1)
    eligible = known & nonempty
    union &= eligible[..., None, None]
    return dict(pixels=union, cells=tiles(union), eligible=eligible,
                known=known, unknown=~known, known_empty=known & ~nonempty)


def paired_object_regions(arm_regions, arm_known):
    """Known-empty on one arm is truth, not missing supervision.

    The signed between-arm region is a union across arms. It can be nonempty
    when only one independently known arm has an object. An unknown arm
    excludes the relevant pair term; two known-empty arms have no region.
    """
    import numpy as np
    m, known = np.asarray(arm_regions), np.asarray(arm_known)
    require(m.dtype == known.dtype == np.bool_ and m.shape == (2, 3, 64, 64)
            and known.shape == (2, 3), "Two real arm regions and independent per-object knowledge")
    both_known = known.all(0)
    region = m.any(0) & both_known[:, None, None]
    return dict(pixels=region, known_both=both_known,
                eligible=both_known & region.reshape(3, -1).any(1))


def pair_id_cells(rgb_a, rgb_b, ids_a, ids_b, pixel_support, *, enabled):
    """N1: real local source RGB change AND distinct valid categorical IDs."""
    import numpy as np
    a, b = np.asarray(rgb_a), np.asarray(rgb_b)
    u, v = np.asarray(ids_a), np.asarray(ids_b)
    m = np.asarray(pixel_support)
    require(a.shape == b.shape == (3, 64, 64) and a.dtype == b.dtype == np.uint8,
            "Exact source uint8 RGB, not generated RGB")
    require(u.shape == v.shape == (64,) and m.shape == (64, 64) and m.dtype == np.bool_,
            "Exact cached IDs and source-only object region")
    require(bool(((u >= 0) & (u < 512) & (v >= 0) & (v < 512)).all()), "Valid frozen R4 IDs")
    changed = tiles(np.any(a != b, axis=0) & m)
    different = u != v
    return dict(cells=changed & different & bool(enabled),
                RGB_changed_cells=int(changed.sum()),
                changed_RGB_same_ID_cells=int((changed & ~different).sum()),
                different_ID_zero_local_RGB_cells=int((tiles(m) & different & ~changed).sum()))


class _Cycle:
    def __init__(self, values, namespace, seed):
        self.values = sorted(values)
        require(bool(self.values), "Nonempty lawful cycle")
        self.namespace, self.seed, self.cursor = namespace, seed, 0

    def take(self):
        cycle, offset = divmod(self.cursor, len(self.values))
        order = self.values[:]
        raw = f"{self.seed}|{self.namespace}|{cycle}".encode()
        random.Random(int.from_bytes(hashlib.sha256(raw).digest(), "big")).shuffle(order)
        self.cursor += 1
        return order[offset]


def paired_schedule(units, *, seed=SEED):
    """512 fixed global paired events; hierarchical deterministic cycles.

    Each rank gets one whole source pair, never one arm of another rank's
    pair. The first three events of each four are positive and the fourth
    pure-null. All canonical pairs must fit their fixed class capacity.
    """
    groups = {k: defaultdict(lambda: defaultdict(list)) for k in ("positive", "null")}
    by_id = {}
    for u in units:
        key = canonical_id(u)
        require(key not in by_id and u["kind"] in groups, "Unique original canonical pair and class")
        by_id[key] = u
        c = u["case"]
        groups[u["kind"]][c["family_id"]][str((c["root_id"], c["parent"]))].append(key)
    families, parents, pairs = {}, {}, {}
    for kind, families_map in groups.items():
        families[kind] = _Cycle(list(families_map), kind, seed)
        for family, parent_map in families_map.items():
            parents[kind, family] = _Cycle(list(parent_map), f"{kind}|{family}", seed)
            for parent, ids in parent_map.items():
                pairs[kind, family, parent] = _Cycle(ids, f"{kind}|{family}|{parent}", seed)
    events, coverage = [], Counter()
    for event in range(512):
        kind = "null" if event % 4 == 3 else "positive"
        ranks = []
        for rank in range(2):
            family = families[kind].take()
            parent = parents[kind, family].take()
            pid = pairs[kind, family, parent].take()
            coverage[pid] += 1
            ranks.append(dict(rank=rank, pair_id=pid, horizon=int(by_id[pid]["case"]["h"])))
        events.append(dict(global_update=16*(event+1), pair_event=event,
                           kind=kind, rank_pairs=ranks))
    require(set(coverage) == set(by_id), "Every lawful pair needs exposure within the fixed class capacity")
    counts = Counter(e["kind"] for e in events for _ in e["rank_pairs"])
    require(counts == Counter(positive=768, null=256), "Exact fixed class occurrences")
    return dict(seed=seed, events=events, pair_occurrences=1024, arm_occurrences=2048,
                class_occurrences=dict(counts), unique_pairs=len(by_id),
                coverage=dict(sorted(coverage.items())),
                arm_generated_frames=sum(2*r["horizon"] for e in events for r in e["rank_pairs"]),
                scope="PROSPECTIVE_TRAIN_SCHEDULE_NOT_ACTUAL_UPDATES")


def history_key(prime, historical_actions, future_actions, step, valid=True):
    """Full canonical bytes of ACTUAL causal inputs, with no source target.

    Byte keys themselves, not only their hashes, are used for grouping. All
    generated inputs would be deterministic functions of this same prefix
    and supplied action history. No comparison based on current RGB alone.
    """
    import numpy as np
    z = np.asarray(prime)
    a = list(historical_actions)
    f = list(future_actions)
    require(z.shape == (5, 64) and bool(((z >= 0) & (z < 512)).all()), "Exact five-grid observable prefix")
    require(len(a) == 4 and 1 <= step <= 16 and len(f) == step, "Full past/current action clock")
    require(all(type(x) is int and 0 <= x < 6 for x in a+f), "Six actual native actions")
    return (b"C4_CAUSAL_HISTORY_V1\0" + struct.pack("<HB", step, bool(valid))
            + z.astype("<u2", copy=False).tobytes(order="C") + bytes(a+f))


def ambiguity_summary(records, *, scope):
    """Finite-multiset deterministic per-cell modal ceiling, no learned MI.

    Each record carries a full input key and an explicit positive occurrence
    multiplicity. Unique-arm and repeated-schedule scopes must be called and
    reported separately. Same-state contradictions fail closed.
    """
    import numpy as np
    groups = defaultdict(list)
    for row in records:
        require(isinstance(row["key"], bytes) and type(row["weight"]) is int and row["weight"] > 0,
                "Full canonical input bytes and positive exact multiplicity")
        require(np.asarray(row["target"]).shape == (64,) and np.asarray(row["valid_cells"]).shape == (64,),
                "Matching explicit target and valid-cell support")
        groups[row["key"]].append(row)
    numerator = denominator = conflicting_cells = conflicting_groups = same_state_checks = 0
    class_membership, object_membership = Counter(), Counter()
    for rows in groups.values():
        states = defaultdict(list)
        for row in rows:
            states[row["state_identity"]].append(row)
        for values in states.values():
            actual = {}
            for row in values:
                for cell in np.flatnonzero(row["valid_cells"]):
                    label = int(row["target"][cell])
                    require(cell not in actual or actual[cell] == label,
                            "Same actual state and same causal actions have inconsistent source targets")
                    actual[cell] = label
            same_state_checks += max(0, len(values)-1)
        conflict = False
        for cell in range(64):
            counts = Counter()
            for row in rows:
                if row["valid_cells"][cell]:
                    counts[int(row["target"][cell])] += row["weight"]
            if not counts:
                continue
            numerator += max(counts.values())
            denominator += sum(counts.values())
            if len(counts) > 1:
                conflicting_cells += 1
                conflict = True
                for row in rows:
                    if row["valid_cells"][cell]:
                        class_membership.update(row.get("classes", []))
                        object_membership.update(o for o, mask in zip(OBJECTS, row.get("object_cells", [])) if mask[cell])
        conflicting_groups += int(conflict)
    return dict(scope=scope, canonical_input_groups=len(groups), canonical_arm_step_records=len(records),
                arm_step_occurrences=sum(r["weight"] for r in records),
                repeated_input_groups=sum(sum(r["weight"] for r in v) > 1 for v in groups.values()),
                conflicting_observable_groups=conflicting_groups,
                conflicting_group_cells=conflicting_cells,
                conflicting_class_memberships=dict(class_membership),
                conflicting_object_memberships=dict(object_membership),
                same_actual_state_consistency_comparisons=same_state_checks,
                modal_correct_occurrences=numerator, valid_cell_occurrences=denominator,
                finite_sample_deterministic_modal_accuracy_ceiling=numerator/denominator if denominator else None,
                interpretation="FINITE_INPUT_MULTISET_ONLY_NOT_POPULATION_MI_OR_GENERAL_UNLEARNABILITY",
                full_input_bytes_compared=True, targets_used_as_inputs=False)


def scalar_pair_margin(logits_a, logits_b, u, v):
    """Small analytical reference for the fixed 1-nat independent hinges."""
    require(u != v, "Aliased IDs are ineligible ranking targets")
    return .5*(max(0., 1.-(logits_a[u]-logits_a[v]))
               + max(0., 1.-(logits_b[v]-logits_b[u])))


def temporal_l1(previous_generated, current_generated, previous_source, current_source, mask):
    """Source-only arithmetic reference; no detector/physics/quality gate."""
    import numpy as np
    arrays = [np.asarray(x, dtype=np.float64) for x in
              (previous_generated, current_generated, previous_source, current_source)]
    require(all(x.shape == (3, 64, 64) for x in arrays), "RGB01 frame axes")
    m = np.asarray(mask)
    require(m.shape == (64, 64) and m.dtype == np.bool_, "Known source temporal region")
    if not m.any():
        return None
    yp, y, xp, x = arrays
    return float(np.abs((y-yp)-(x-xp))[:, m].mean())


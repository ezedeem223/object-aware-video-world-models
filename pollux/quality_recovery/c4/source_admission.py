"""One new, grant-gated source admission for C4; no model or Torch import.

Uses only existing, pinned TRAIN projections and native producer metadata.
The additional object/paired/temporal supervision is NOT assumed qualified
merely because those files were sufficient for the earlier C3 objective.
"""
from collections import Counter, defaultdict
import hashlib
import csv
import io
import json
from pathlib import Path

from . import OBJECTS
from .source_contracts import (ambiguity_summary, canonical_id, dilate_once,
    history_key, owner_knowledge, paired_schedule, paired_object_regions, pair_id_cells, require,
    resolve_event_owner, tiles, transition_support)


ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def fp(path):
    p = Path(path)
    with p.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(bytes=p.stat().st_size, sha256=sha)


def _producer_parent(source_protocol, case):
    sources = [s for s in source_protocol["sources"] if s["root_id"] == case["root_id"]]
    require(len(sources) == 1, "One original source root, no invented same-state evidence")
    parents = [p for p in sources[0]["parents"] if p["number"] == case["parent"]]
    require(len(parents) == 1, "One actual original parent-state receipt")
    p = parents[0]
    require(p["status"] == "ALL_THREE_ARMS_AND_PROOF_REPEATS_CAPTURED"
            and len(p["state_sha"]) == 64 and len(p["prefix5_sha"]) == 64,
            "Native parent state and captured common prefix provenance")
    for arm in case["pair"].split("_vs_"):
        tapes = [t for t in p["tapes"] if t["arm"] == arm]
        require(len(tapes) == 2 and all(t["start_exact"] is True for t in tapes)
                and any(t["repeat"] == 1 and t["repeat_exact"] is True for t in tapes),
                "Both real arms restored exact same state, with original repeat proof")
    return p


def _transition_table(data, index, cores, statuses, out, meter):
    """Resolve canonical edges once; no per-window mask redefinition."""
    import numpy as np
    from ..d2c2.source import frame_keys
    from ..exploratory.c0_contracts import owners as actual_owners
    from fractions import Fraction
    predecessor = np.full(data.count, -1, np.int64)
    valid_windows, owner_windows = [], []
    for number, row in enumerate(index):
        if Fraction(row['sampling_probability_rational']) == 0:
            owner_windows.append(np.full(21, -1, np.int64))
            valid_windows.append(np.zeros(20, bool))
            meter.reserve("window_ownership_checks")
            continue
        canonical = None
        for view in actual_owners(row):
            keys = frame_keys(view, data.parents)
            require(all(k in data.keymap for k in keys), "All original lawful 21-observation owners")
            owner_indices = np.asarray([data.keymap[k] for k in keys], np.int64)
            raw = data.window(view, include_rgb=False)
            require(np.array_equal(raw["owner_indices"], owner_indices), "Same native label and RGB owner clock")
            for previous, current in zip(owner_indices[:-1], owner_indices[1:]):
                require(predecessor[current] in (-1, previous), "One canonical previous owner per actual next source frame")
                predecessor[current] = previous
            if canonical is None:
                canonical = (owner_indices, raw['valid'])
            meter.reserve("source_owner_window_checks")
        require(canonical is not None, "An original canonical owner is required")
        owner_windows.append(canonical[0])
        valid_windows.append(canonical[1])
        meter.reserve("window_ownership_checks")
        if number % 128 == 0:
            meter.check()
    np.save(out/"C4_PREVIOUS_OWNER.npy", predecessor, allow_pickle=False)
    packed = np.lib.format.open_memmap(out/"C4_TRANSITION_OBJECT_MASKS_PACKED.npy", mode="w+",
        dtype=np.uint8, shape=(data.count, 3, 512))
    cells = np.zeros((data.count, 3, 64), bool)
    eligible = np.zeros((data.count, 3), bool)
    known = np.zeros_like(eligible)
    unknown = np.zeros_like(eligible)
    empty = np.zeros_like(eligible)
    old_cells = np.zeros_like(cells)
    new_cells = np.zeros_like(cells)
    for start in range(0, data.count, 128):
        stop = min(data.count, start+128)
        owners = np.arange(start, stop)
        prev = predecessor[owners]
        exists = prev >= 0
        safe = np.maximum(prev, 0)
        v = transition_support(cores[safe], cores[owners], statuses[safe], statuses[owners])
        v["pixels"] &= exists[:, None, None, None]
        for key in ("eligible", "unknown", "known_empty"):
            v[key] &= exists[:, None]
        known[start:stop] = v['known'] & exists[:, None]
        packed[start:stop] = np.packbits(v["pixels"].reshape(-1, 3, 4096), axis=-1, bitorder="big")
        cells[start:stop] = tiles(v["pixels"])
        eligible[start:stop], unknown[start:stop], empty[start:stop] = v["eligible"], v["unknown"], v["known_empty"]
        old_cells[start:stop] = tiles(dilate_once(cores[safe])) & v["eligible"][..., None]
        new_cells[start:stop] = tiles(dilate_once(cores[owners])) & v["eligible"][..., None]
        meter.reserve("transition_owner_rows", stop-start)
        meter.check()
    packed.flush()
    np.save(out/"C4_TRANSITION_OBJECT_ELIGIBLE.npy", eligible, allow_pickle=False)
    np.save(out/"C4_TRANSITION_OBJECT_KNOWN.npy", known, allow_pickle=False)
    np.save(out/"C4_TRANSITION_OBJECT_CELLS.npy", cells, allow_pickle=False)
    return dict(predecessor=predecessor, packed=packed, cells=cells, eligible=eligible, known=known,
                unknown=unknown, known_empty=empty, old_cells=old_cells, new_cells=new_cells,
                window_owners=np.stack(owner_windows), window_valid=np.stack(valid_windows))


def _base_exposure(schedule, table, tokens, meter):
    import numpy as np
    from fractions import Fraction
    require(len(schedule["schedule"]) == 32768 and len(schedule["batches"]) == 8192,
            "Unchanged ordered ordinary schedule")
    grouped = Counter()
    normalized_mass = defaultdict(Fraction)
    zero_global_batches = Counter()
    flattened = []
    for batch in schedule["batches"]:
        require(len(batch["rows"]) == len(batch["component"]) == 4, "Four complete ordinary windows")
        batch_rows = np.asarray(batch['rows'], np.int64)
        batch_owners = table['window_owners'][batch_rows, 1:]
        require(bool((batch_owners >= 0).all()), "No zero-mass owner in the fixed effective batch")
        eligibility = table['eligible'][batch_owners] & table['window_valid'][batch_rows, :, None]
        denominator = eligibility.sum((0, 1))
        for obj, name in enumerate(OBJECTS):
            if not denominator[obj]:
                zero_global_batches[name] += 1
                continue
            for category in set(batch['component']):
                selected = np.asarray([c == category for c in batch['component']], bool)
                count = int(eligibility[selected, :, obj].sum())
                normalized_mass[category, name] += Fraction(count, int(denominator[obj]))
        meter.reserve('effective_batch_object_denominator_checks')
        for row, category in zip(batch["rows"], batch["component"]):
            require(category in ("base", "positive", "null"), "Original base schedule component")
            grouped[int(row), category] += 1
            flattened.append(int(row))
            meter.reserve("ordinary_draws_checked")
    require(flattened == schedule["schedule"], "No regeneration or reordering of original ordinary draws")
    totals = defaultdict(Counter)
    for (row, category), weight in sorted(grouped.items()):
        owner = table["window_owners"][row]
        require(bool((owner >= 0).all()), "No zero-mass or unsupported row in the actual frozen ordinary schedule")
        valid = table["window_valid"][row].astype(bool)
        targets = owner[1:]
        changed = np.asarray(tokens[targets]) != np.asarray(tokens[owner[:-1]])
        for obj, name in enumerate(OBJECTS):
            eligible = table["eligible"][targets, obj] & valid
            masks = table["cells"][targets, obj]
            old = table["old_cells"][targets, obj]
            new = table["new_cells"][targets, obj]
            c = totals[category, name]
            values = dict(window_occurrences=1, valid_transitions=int(valid.sum()),
                eligible_transitions=int(eligible.sum()),
                unknown_transitions=int((table["unknown"][targets, obj] & valid).sum()),
                known_empty_transitions=int((table["known_empty"][targets, obj] & valid).sum()),
                marked_cells=int((masks & valid[:, None]).sum()),
                source_changed_marked_cells=int((changed & masks & valid[:, None]).sum()),
                source_persistent_marked_cells=int((~changed & masks & valid[:, None]).sum()),
                old_location_cells=int((old & valid[:, None]).sum()),
                new_location_cells=int((new & valid[:, None]).sum()),
                old_only_cells=int((old & ~new & valid[:, None]).sum()),
                new_only_cells=int((new & ~old & valid[:, None]).sum()),
                old_and_new_cells=int((new & old & valid[:, None]).sum()))
            c.update({k: weight*v for k, v in values.items()})
        meter.check()
    for name in OBJECTS:
        require(sum(v for (category, obj), v in normalized_mass.items() if obj == name)
                == 8192-zero_global_batches[name], "Exact independent per-object effective-batch mass")
    return [dict(category=k[0], object=k[1], **dict(v),
        normalized_object_loss_mass_rational=str(normalized_mass[k]),
        normalized_object_loss_mass=float(normalized_mass[k]),
        fixed_half_coefficient_weight_mass=float(normalized_mass[k]/2),
        global_zero_eligible_batches_for_this_object=zero_global_batches[k[1]])
        for k, v in sorted(totals.items())]


def _pair_admission(units, registry, index, data, table, tokens, cores, statuses, source_protocol, meter):
    import numpy as np
    require(len(units) == 39 and Counter(u["kind"] for u in units) == Counter(positive=31, null=8),
            "Exactly original registered source events, never the old 47/16 window counts")
    registry_cases = registry["cases"]
    expected = {(c["root_id"], c["parent"], c["pair"], c["h"]) for c in registry_cases}
    actual = {(u["case"]["root_id"], u["case"]["parent"], u["case"]["pair"], u["case"]["h"]) for u in units}
    require(expected == actual and len(actual) == len(units), "Complete exact event/registry membership")
    pair_rows, arm_records = [], {}
    for unit in units:
        case = unit["case"]
        pid, h = canonical_id(unit), int(case["h"])
        require(1 <= h <= 16 and unit["transition"] == h+3 and unit["target_observation"] == h+4,
                "H_j uses a_(j+3) to predict z_(j+4)")
        require(case["score_boundary"] is None or h < case["score_boundary"], "Original PRE_SCORE anchor")
        require(unit["same_past5"] is True and case["tail_equal"] is True,
                "Native same-state pulse/common-tail pairing")
        require((unit["kind"] == "positive") is bool(case["anchor"]), "No reclassification of positive/null")
        parent = _producer_parent(source_protocol, case)
        p = data.parents[case["root_id"], case["parent"]]
        require(p["elapsed"] == parent["elapsed"] and p["past4_actions"] == parent["past4_actions"],
                "Original shared prefix clock and past native actions")
        arm_names = case["pair"].split("_vs_")
        require(len(arm_names) == 2 and arm_names[0] != arm_names[1], "Two distinct source arms")
        owners, actions = [], []
        for arm, row_index in zip(arm_names, unit["rows"]):
            view = resolve_event_owner(index[int(row_index)], case, arm)
            raw = data.window(view, include_rgb=False)
            row = raw['owner_indices']
            require(len(row) == 21, "Both arm windows exist through registered anchor")
            expected_prefix = [data.keymap[case["root_id"], "NATURAL", None, None, p["elapsed"]+j]
                               for j in range(-4, 1)]
            require(row[:5].tolist() == expected_prefix, "Actual five-observation common owner prefix")
            branch = data.streams["|".join(map(str, (case["root_id"], "BRANCH", case["parent"], arm)))]
            tape = branch["labels"]["actions"]
            original = [a["actions"] for a in parent["registered_actions"]["arms"] if a["arm"] == arm]
            require(len(original) == 1 and tape == p["arm_actions"][arm] == original[0], "Actual native action tape, no arm-name inference")
            require(raw['actions'].tolist() == list(p['past4_actions'])+list(tape[:16]),
                    "Exact real event owner's historical and future native target clock")
            require(all(branch["valid"][:h]) and bool(raw['valid'][:h+4].all()),
                    "Legal consecutive source targets; no post-termination/invalid target")
            for j in range(1, h+1):
                require(int(row[j+4]) == data.keymap[case["root_id"], "BRANCH", case["parent"], arm, j],
                        "Every real future owner belongs to that exact source arm")
            owners.append(row[:h+5].tolist())
            actions.append(list(tape[:h]))
            meter.reserve("event_owner_window_checks")
        require(owners[0][:5] == owners[1][:5], "Same real observed prefix, not approximately matching pixels")
        differences = [j+1 for j, (a, b) in enumerate(zip(*actions)) if a != b]
        require(differences, "At least one actual divergent supplied action before event")
        divergence = min(differences)
        require(1 <= divergence <= h, "Actual divergent action can causally reach anchor")
        roi = np.zeros((64, 64), bool)
        roi.flat[unit["evaluation_source_ball_indices"]] = True
        require(roi.any(), "Registered anchor has nonempty exact source ball ROI")
        a_anchor, b_anchor = owners[0][-1], owners[1][-1]
        clean = (cores[a_anchor, 0] | cores[b_anchor, 0]) & ~(
            cores[a_anchor, 1:].any(0) | cores[b_anchor, 1:].any(0))
        require(np.array_equal(roi, clean), "Original source-only ball union excludes both paddles unchanged")
        require(owner_knowledge(cores[[a_anchor, b_anchor]], statuses[[a_anchor, b_anchor]])[:, 0].all(),
                "Anchor ball truth must be independently known on both source arms")
        anchor_a, anchor_b = np.asarray(data.rgb[a_anchor]), np.asarray(data.rgb[b_anchor])
        meter.reserve("pair_RGB_frame_reads", 2)
        anchor_changed = bool((anchor_a[:, roi] != anchor_b[:, roi]).any())
        require(anchor_changed == (unit["kind"] == "positive"),
                "Original source positive/null anchor must match exact raw RGB; no fabricated zero")
        support = dict(pairID=[0, 0, 0], temporal=[0, 0, 0], signed_delta=[0, 0, 0],
                       temporal_changed_regions=[0, 0, 0], temporal_zero_regions=[0, 0, 0])
        steps = []
        for j in range(1, h+1):
            targets = [owners[a][j+4] for a in range(2)]
            prevs = [owners[a][j+3] for a in range(2)]
            require(all(table["predecessor"][t] == p0 for t, p0 in zip(targets, prevs)),
                    "Paired/temporal previous owner agrees with ordinary source clock")
            rgb = [np.asarray(data.rgb[t]) for t in targets]
            meter.reserve("pair_RGB_frame_reads", 2)
            previous_rgb = [np.asarray(data.rgb[p]) for p in prevs] if j >= 2 else None
            if j >= 2:
                meter.reserve("pair_temporal_previous_RGB_reads", 2)
            if j < divergence:
                require(np.array_equal(rgb[0], rgb[1]) and np.array_equal(tokens[targets[0]], tokens[targets[1]]),
                        "Same parent and pre-divergence causal history must have identical source targets")
            masks = np.unpackbits(np.asarray(table["packed"][targets]), axis=-1, bitorder="big").reshape(2, 3, 64, 64).astype(bool)
            pair_regions = paired_object_regions(masks, table['known'][targets])
            rank_masks, ranking, aliases = [], [], []
            for obj in range(3):
                both = bool(pair_regions['eligible'][obj])
                region = pair_regions['pixels'][obj]
                if obj == 0:
                    region = roi if j == h else np.zeros((64, 64), bool)
                    enabled = unit["kind"] == "positive" and j == h and j >= divergence
                    if j == h:
                        support["signed_delta"][obj] += 1
                else:
                    enabled = both and j >= divergence
                    support["signed_delta"][obj] += int(both)
                rank_masks.append(region)
                v = pair_id_cells(rgb[0], rgb[1], tokens[targets[0]], tokens[targets[1]], region, enabled=enabled)
                ranking.append(np.flatnonzero(v["cells"]).tolist())
                support["pairID"][obj] += int(v["cells"].sum())
                aliases.append({k: v[k] for k in ("RGB_changed_cells", "changed_RGB_same_ID_cells", "different_ID_zero_local_RGB_cells")})
                if j >= 2:
                    for arm in range(2):
                        if not table["eligible"][targets[arm], obj]:
                            continue
                        m = masks[arm, obj]
                        changed = bool((rgb[arm][:, m] != previous_rgb[arm][:, m]).any())
                        support["temporal"][obj] += 1
                        support["temporal_changed_regions" if changed else "temporal_zero_regions"][obj] += 1
            steps.append(dict(h=j, target_owners=targets, previous_owners=prevs,
                pairID_cells=ranking, RGB_latent_concordance=aliases,
                source_object_transition_known=table['known'][targets].tolist(),
                paired_region_eligible=pair_regions['eligible'].tolist(),
                temporal_arm_object_eligible=(table["eligible"][targets] & (j >= 2)).tolist()))
            for arm in range(2):
                key = (case["root_id"], case["parent"], arm_names[arm], j)
                record = dict(key=history_key(tokens[owners[arm][:5]], list(p["past4_actions"]), actions[arm][:j], j),
                    target=np.asarray(tokens[targets[arm]], np.int64), valid_cells=np.ones(64, bool),
                    state_identity=f"{case['root_id']}|{case['parent']}|{parent['state_sha']}",
                    classes={unit["kind"]}, object_cells=table["cells"][targets[arm]], pairs={pid})
                if key in arm_records:
                    old = arm_records[key]
                    require(old["key"] == record["key"] and np.array_equal(old["target"], record["target"]),
                            "Canonical arm-step cannot acquire a different history/target through another pair")
                    old["classes"].update(record["classes"])
                    old["pairs"].add(pid)
                else:
                    arm_records[key] = record
            meter.reserve("unique_pair_generated_source_steps", 2)
            meter.check()
        pair_rows.append(dict(pair_id=pid, kind=unit["kind"], case=case, h=h,
            first_divergent_h=divergence, first_divergent_native_action_IDs=[a[divergence-1] for a in actions],
            parent_state_sha=parent["state_sha"], actual_parent_id=parent["parent_id"],
            prefix_owner_indices=owners[0][:5], past4_native_actions=p["past4_actions"],
            arm_names=arm_names, arm_owner_indices=owners, future_native_actions=actions,
            anchor_source_ball_ROI_indices=unit["evaluation_source_ball_indices"],
            anchor_true_contrast_nonzero=anchor_changed, support=support, steps=steps,
            direct_evaluation_pair_overlap=True, claim_scope="EXPOSED_TRAIN_DEVELOPMENT"))
        meter.reserve("unique_pairs_checked")
    return pair_rows, arm_records


def inspect(plan, out, meter):
    import numpy as np
    from ..d2c2.source import Data
    out = Path(out)
    for name, identity in plan["inputs"].items():
        meter.reserve("input_file_SHA256_passes")
        require(fp(ROOT/name) == identity, "Exact input identity before admission: "+name)
    data = Data(ROOT/plan["source_dir"])
    meter.reserve("logical_array_loads", 3)
    tokens = np.load(ROOT/plan["cache_path"], mmap_mode="r", allow_pickle=False)
    meter.reserve("logical_array_loads")
    require(data.count == 22343 and tokens.shape == (22343, 64) and tokens.dtype == np.uint16,
            "Exact existing R4 owner-indexed tokens; no encoder/cache regeneration")
    index = read(ROOT/plan["index_path"])["rows"]
    schedule = read(ROOT/plan["schedule_path"])
    registry = read(ROOT/plan["registry_path"])
    units = read(ROOT/plan["event_units_path"])["units"]
    prior = read(ROOT/plan["object_knowledge_path"])["rows"]
    source_protocol = read(ROOT/plan["native_lineage_path"])
    require(len(index) == 19246 and len(prior) == data.count, "Unchanged source/index/status tables")
    require(data.rgb.shape == (22343, 3, 64, 64) and data.rgb.dtype == np.uint8
        and data.evaluation_masks.shape == (22343, 3, 512) and data.evaluation_masks.dtype == np.uint8,
        "Actual original projected RGB/core array geometry")
    cores = np.unpackbits(np.asarray(data.evaluation_masks), axis=-1, bitorder="big").reshape(-1, 3, 64, 64).astype(bool)
    statuses = np.asarray([r["object_status"] for r in prior])
    owner_knowledge(cores, statuses)
    for i, (record, p) in enumerate(zip(data.records, prior)):
        require(record["index"] == p["index"] == i and record["key"] == p["key"]
            and record["root_id"] == p["root_id"] and record["family_id"] == p["family_id"]
            and record["status"] == p["original_ball_status"], "Original independently verified object-status ownership")
        require(int(tokens[i].max()) < 512, "Frozen categorical token range")
        meter.reserve("owner_status_checks")
        if i % 128 == 0:
            meter.check()
    table = _transition_table(data, index, cores, statuses, out, meter)
    base_exposure = _base_exposure(schedule, table, tokens, meter)
    pair_rows, arm_records = _pair_admission(units, registry, index, data, table, tokens, cores, statuses, source_protocol, meter)
    paired = paired_schedule(units)
    require(paired["arm_generated_frames"] <= 32768, "Fixed h<=16 retained auxiliary bound")
    weighted_support = {kind: [0, 0, 0] for kind in ("pairID", "temporal", "signed_delta")}
    by_id = {r["pair_id"]: r for r in pair_rows}
    exposure_rows = []
    for pid, count in paired["coverage"].items():
        row = by_id[pid]
        exposure_rows.append(dict(pair_id=pid, kind=row["kind"], family=row["case"]["family_id"],
            root_id=row["case"]["root_id"], parent=row["case"]["parent"], horizon=row["h"],
            occurrences=count, support_per_occurrence=row["support"]))
        for term in weighted_support:
            for obj in range(3):
                weighted_support[term][obj] += count*row["support"][term][obj]
    support_failures = [dict(term=term, object=OBJECTS[obj], measured_support=value)
        for term, values in weighted_support.items() for obj, value in enumerate(values) if value <= 0]
    for obj in OBJECTS:
        count = sum(r['eligible_transitions'] for r in base_exposure if r['object'] == obj)
        if count <= 0:
            support_failures.append(dict(term='base_object_token', object=obj, measured_support=count))
    unique, repeated = [], []
    for key, row in sorted(arm_records.items()):
        row["classes"] = sorted(row["classes"])
        unique.append(dict(row, weight=1))
        repeated.append(dict(row, weight=sum(paired["coverage"][pid] for pid in row["pairs"])))
    ambiguity = [ambiguity_summary(unique, scope="UNIQUE_CANONICAL_ARM_STEPS"),
                 ambiguity_summary(repeated, scope="REPEATED_FROZEN_PAIR_SCHEDULE")]
    unique_pairs = {r["pair_id"] for r in pair_rows}
    original_prefix = (ROOT/plan["inherited_ledger_path"]).read_bytes()
    ledger_rows = list(csv.DictReader(io.StringIO(original_prefix.decode("utf-8-sig"))))
    require(len(ledger_rows) == 1525, "Exact complete 1,525-row predecessor ledger")
    summary = dict(status="C4_BLOCKED_SOURCE_OR_RIGHTS" if support_failures else "C4_SOURCE_ADMISSION_MEASURED_PENDING_SAVED_VERIFICATION",
        owners=data.count, windows=len(index), ordinary_draws=len(schedule["schedule"]),
        unique_source_pairs=len(unique_pairs), pair_occurrences=1024, arm_occurrences=2048,
        required_support_failures=support_failures,
        actual_auxiliary_generated_frame_occurrences=paired["arm_generated_frames"],
        nonempty_required_support=weighted_support, base_object_exposure=base_exposure,
        pair_exposures=exposure_rows, observable_history_ambiguity=ambiguity,
        directly_supervised_evaluation_pair_overlap=dict(pairs=len(unique_pairs), registry_pairs=39,
            claim="TRAIN_FEASIBILITY_ONLY_NOT_HELD_OUT"),
        observed_full_source_root_count=len({r["root_id"] for r in data.records}),
        objects=list(OBJECTS), core_policy="Original verified cores/statuses; previous/current union; one clipped dilation",
        null_policy="Exact original ball ROI at registered anchor only; real paddle effects retained",
        new_labels=False, source_encodes=0, model_calls=0, autograd_calls=0,
        optimizer_updates=0, GPU_jobs=0, DEV_FINAL_reads=0,
        input_identities=plan["inputs"], source_measurements_are_not_model_improvement=True)
    write(out/"C4_PAIRED_SOURCE_SUPPORT.json", dict(pairs=pair_rows))
    write(out/"C4_AUXILIARY_PAIRED_SCHEDULE.json", paired)
    write(out/"C4_SOURCE_ADMISSION_RESULT.json", summary)
    for name, identity in plan["inputs"].items():
        meter.reserve("input_file_SHA256_passes")
        require(fp(ROOT/name) == identity, "Input unchanged after complete bounded source admission: "+name)
    require(not support_failures, "Required C4 source support absent; preserved exact counts: "+json.dumps(support_failures))
    return summary


def verify_saved(plan, out, meter):
    """Independent reductions of saved new source/support receipts, not a rerun."""
    out = Path(out)
    r = read(out/"C4_SOURCE_ADMISSION_RESULT.json")
    pairs = read(out/"C4_PAIRED_SOURCE_SUPPORT.json")["pairs"]
    schedule = read(out/"C4_AUXILIARY_PAIRED_SCHEDULE.json")
    by_id = {p["pair_id"]: p for p in pairs}
    counts, frames = Counter(), 0
    require(len(pairs) == len(by_id) == 39 and len(schedule["events"]) == 512,
            "Complete original unique-pair and fixed paired-event receipts")
    for i, event in enumerate(schedule["events"]):
        require(event["global_update"] == 16*(i+1) and [p["rank"] for p in event["rank_pairs"]] == [0, 1],
                "Exact shared cadence and co-located arms on both actual ranks")
        kind = "null" if i % 4 == 3 else "positive"
        require(event["kind"] == kind, "Unchanged three-positive/one-null cycle")
        for p in event["rank_pairs"]:
            source = by_id[p["pair_id"]]
            require(source["kind"] == kind and p["horizon"] == source["h"], "No implicit alternate source/horizon")
            counts[p["pair_id"]] += 1
            frames += 2*p["horizon"]
        meter.reserve("saved_schedule_events_checked")
        meter.check()
    require(dict(sorted(counts.items())) == schedule["coverage"] and set(counts) == set(by_id),
            "All lawful canonical pairs actually fit the fixed frozen schedule")
    require(frames == r["actual_auxiliary_generated_frame_occurrences"] == schedule["arm_generated_frames"],
            "Actual sum of horizons, never pretend all paired steps have h16")
    for term, values in r["nonempty_required_support"].items():
        independently = [sum(counts[p["pair_id"]]*p["support"][term][o] for p in pairs) for o in range(3)]
        require(independently == values and all(v > 0 for v in values), "Independently reduced required object support")
    for a in r["observable_history_ambiguity"]:
        require(0 <= a["modal_correct_occurrences"] <= a["valid_cell_occurrences"], "Finite modal denominator")
    meter.reserve('output_file_SHA256_passes', 3)
    receipt = dict(status="C4_SOURCE_ADMISSION_VERIFIED_RETAINED_NOT_GRANTED", input_count=len(plan["inputs"]),
        unique_pairs=len(pairs), pair_occurrences=sum(counts.values()),
        generated_frame_occurrences=frames, old_artifacts_modified=False,
        new_model_calls=0, scientific_quality_gates="NOT_RUN",
        result_identity=fp(out/"C4_SOURCE_ADMISSION_RESULT.json"),
        paired_schedule_identity=fp(out/"C4_AUXILIARY_PAIRED_SCHEDULE.json"),
        paired_source_support_identity=fp(out/"C4_PAIRED_SOURCE_SUPPORT.json"))
    write(out/"C4_SOURCE_INDEPENDENT_SAVED_VERIFICATION.json", receipt)
    return receipt


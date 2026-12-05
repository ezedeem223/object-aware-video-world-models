"""Fixed episode archives and transparent Pong-only object diagnostics."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .data import Episode, EpisodeDataset

BACKGROUND = np.array([144, 72, 17], dtype=np.float32) / 255
COLORS = {"ball": [236, 236, 236], "player": [92, 186, 92], "opponent": [213, 130, 74]}


def objects(raw):
    """Exact native Pong palette in the court, excluding scoreboard/borders."""
    result = {}
    for name, color in COLORS.items():
        mask = np.all(raw == color, axis=-1)
        mask[:34] = False
        mask[194:] = False
        if name == "ball":
            mask[:, :20] = False
            mask[:, 140:] = False
        ys, xs = np.where(mask)
        result[name] = None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return result


def object_mask(box, padding=1, interpolation="area"):
    mask = np.zeros((210, 160), dtype=np.float32)
    if box is not None:
        x0, y0, x1, y1 = box
        mask[y0:y1, x0:x1] = 1
    mode = cv2.INTER_AREA if interpolation == "area" else cv2.INTER_LINEAR
    resized = cv2.resize(mask, (64, 64), interpolation=mode) > 0
    if padding:
        resized = cv2.dilate(resized.astype(np.uint8), np.ones((2 * padding + 1,) * 2, np.uint8)) > 0
    return resized


def frame_hash(frame):
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def restore_emulator_state(env, raw_bytes, elapsed_steps):
    import ale_py
    # pybind pickle restoration must initialize an unconstructed object.
    state = ale_py.ALEState.__new__(ale_py.ALEState)
    state.__setstate__((bytes(raw_bytes),))
    env.unwrapped.ale.restoreSystemState(state)
    env._elapsed_steps = int(elapsed_steps)


def perceptual_prefix(frame_sequence):
    hashes = []
    for frame in frame_sequence[:21]:
        gray = cv2.cvtColor(frame.transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray[10:60, 5:59], (9, 8), interpolation=cv2.INTER_AREA)
        hashes.append(np.packbits(small[:, 1:] > small[:, :-1]).tobytes())
    return b"".join(hashes)


def save_archive(path, dataset, metadata):
    arrays = {}
    for index, ep in enumerate(dataset.episodes):
        for name in ("observations", "actions", "rewards", "terminated", "truncated"):
            arrays[f"e{index}_{name}"] = getattr(ep, name)
    arrays["metadata_utf8"] = np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrays)


def load_archive(path, split=None):
    with np.load(path, allow_pickle=False) as arrays:
        metadata = json.loads(arrays["metadata_utf8"].tobytes())
        episodes = []
        for index, item in enumerate(metadata["episodes"]):
            if split is None or item["split"] == split:
                episodes.append(Episode(item["episode_id"], **{name: arrays[f"e{index}_{name}"] for name in
                    ("observations", "actions", "rewards", "terminated", "truncated")},
                    end_reason=item["end_reason"], reset_seed=item["source_reset_seed"]))
    return EpisodeDataset(episodes), metadata


def conservative_families(dataset, details):
    """Join any shared 21-frame paths; discard overlapping held-out candidates, never train on them."""
    parent = list(range(len(details)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, ep in enumerate(dataset.episodes):
        for start in range(len(ep.actions) - 19):
            key = frame_hash(ep.observations[start:start + 21])
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i in range(len(details)):
        groups.setdefault(find(i), []).append(i)
    retained, metadata, discarded = [], [], []
    for group in groups.values():
        owner = min((details[i]["split"] for i in group), key={"train": 0, "validation": 1, "locked_test": 2}.get)
        family = "family_" + str(min(group)).zfill(2)
        for i in group:
            if details[i]["split"] != owner:
                discarded.append({"episode_id": details[i]["episode_id"], "original_split": details[i]["split"],
                                  "reason": "shared 21-frame trajectory with higher-priority partition; never moved into train"})
            else:
                retained.append(dataset.episodes[i])
                metadata.append(dict(details[i], family_id=family))
    ordered = sorted(zip(retained, metadata), key=lambda pair: pair[0].episode_id)
    return EpisodeDataset([a for a, _ in ordered]), [b for _, b in ordered], discarded


def audit_splits(dataset, metadata):
    """Family/branch, exact motion-prefix, exact windows and trajectory-signature audits."""
    family_split, prefixes, windows, trajectories, perceptual = {}, {}, {}, {}, {}
    coarse_collisions = 0
    conflicts, examples = [], []
    for ep, item in zip(dataset.episodes, metadata["episodes"]):
        family, split = item["family_id"], item["split"]
        if family in family_split and family_split[family] != split:
            conflicts.append("family_crosses_split")
        family_split[family] = split
        # Do not equate a shared blank scoreboard/court frame with a shared trajectory.
        prefix = frame_hash(ep.observations[:12])
        coarse = perceptual_prefix(ep.observations)
        if coarse in perceptual and perceptual[coarse] != split:
            coarse_collisions += 1
        perceptual[coarse] = split
        trajectory = hashlib.sha256(json.dumps(item["raw_objects"][:21], sort_keys=True).encode() + ep.actions[:20].tobytes()).hexdigest()
        for table, key, label in ((prefixes, prefix, "duplicate_12_frame_prefix"),
                                  (trajectories, trajectory, "duplicate_object_trajectory_prefix")):
            if key in table and table[key] != split:
                conflicts.append(label)
            table[key] = split
        for start in range(len(ep.actions) - 20 + 1):
            key = frame_hash(ep.observations[start:start + 21])
            if key in windows and windows[key] != split:
                conflicts.append("duplicate_21_frame_window")
                if len(examples) < 8:
                    boxes = item["raw_objects"][start:start + 21]
                    examples.append({"episode": ep.episode_id, "start": start, "other_split": windows[key],
                                     "ball_frames": sum(b["ball"] is not None for b in boxes),
                                     "moving_ball": any(a["ball"] != b["ball"] for a, b in zip(boxes, boxes[1:]))})
            windows[key] = split
    return {"family_count": len(family_split), "exact_prefixes": len(prefixes), "exact_windows": len(windows),
            "conflicts": sorted(set(conflicts)), "conflict_examples": examples, "passed": not conflicts,
            "coarse_dhash_prefix_cross_split_collisions": coarse_collisions,
            "perceptual_check": "object-location trajectory signatures plus exact windows; a background-dominated image hash alone is not a leakage detector"}


def validation_frames(dataset, metadata, count=24):
    """Fixed validation-only, moving-ball examples; never searches locked test."""
    index = {item["episode_id"]: item for item in metadata["episodes"]}
    samples = []
    for ep in dataset.episodes:
        item = index[ep.episode_id]
        if item["split"] != "validation":
            raise ValueError("Tokenizer selection accepts validation episodes only")
        boxes = item["raw_objects"]
        for t in range(8, len(ep.actions), 17):
            if boxes[t]["ball"] and boxes[t - 1]["ball"] and boxes[t]["ball"] != boxes[t - 1]["ball"]:
                samples.append((ep, t, boxes[t]))
    if len(samples) < count:
        raise ValueError("Insufficient moving-ball validation coverage")
    positions = np.linspace(0, len(samples) - 1, count, dtype=int)
    return [samples[i] for i in positions]

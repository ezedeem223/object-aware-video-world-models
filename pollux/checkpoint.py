"""Small safe snapshots for the fixed pilot; no serialized emulator or live objects."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import Episode, EpisodeDataset


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise TypeError(f"Unsupported checkpoint type: {type(value).__name__}")


def assert_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left.cpu(), right.cpu())
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b)
    else:
        assert left == right


def pack_dataset(dataset):
    return [{"episode_id": ep.episode_id, "end_reason": ep.end_reason, "reset_seed": ep.reset_seed,
             **{key: torch.from_numpy(getattr(ep, key).copy()) for key in
                ("observations", "actions", "rewards", "terminated", "truncated")}}
            for ep in dataset.episodes]


def unpack_dataset(payload):
    return EpisodeDataset([Episode(**{key: (value.numpy() if isinstance(value, torch.Tensor) else value)
                                     for key, value in item.items()}) for item in payload])


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_snapshot(directory, payload):
    """Retain immutable updates, then atomically advance a hash-checked pointer."""
    directory = Path(directory)
    progress = payload["progress"]
    name = f"checkpoint_ae{progress['autoencoder']}_tf{progress['transformer']}.pt"
    target = directory / name
    if target.exists():
        raise FileExistsError("Refusing to overwrite an immutable pilot checkpoint")
    temporary = directory / (name + ".tmp")
    torch.save(cpu_tree(payload), temporary)
    temporary.replace(target)
    entry = {"file": name, "sha256": sha256(target), "bytes": target.stat().st_size,
             "progress": dict(progress)}
    atomic_json(directory / "latest.json", entry)
    return entry


def load_snapshot(directory):
    directory = Path(directory).resolve()
    entry = json.loads((directory / "latest.json").read_text(encoding="utf-8"))
    target = (directory / entry["file"]).resolve()
    if target.parent != directory or not target.is_file() or sha256(target) != entry["sha256"]:
        raise ValueError("Checkpoint path or SHA-256 mismatch")
    return torch.load(target, map_location="cpu", weights_only=True), entry


def partition_sample(sample, rank, world_size):
    size = len(sample["actions"])
    if world_size < 1 or not 0 <= rank < world_size or size % world_size:
        raise ValueError("Global batch must divide evenly across ranks")
    width = size // world_size
    if width < 1:
        raise ValueError("Every GPU must receive a nonempty batch")
    return {key: value[rank * width:(rank + 1) * width] for key, value in sample.items()}

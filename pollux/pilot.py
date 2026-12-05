"""Finite pilot preparation and an explicit CUDA-only execution path.

Step 1.5 calls prepare() only. execute() is reserved for a later GPU pilot.
No actor-critic or training-schedule emulation is needed for this diagnostic.
"""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import ROOT, UPSTREAM_SHA
from .data import make_pong_env, collect, tensor_batch, ALE_SETTINGS
from .model import VideoWorldModel


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["actor_critic_updates"] != 0 or config["perceptual_weight"] != 0 or config["use_amp"]:
        raise ValueError("This one pilot supports no RL, no perceptual assets, and FP32 only")
    for key in ("autoencoder_updates", "transformer_updates", "autoencoder_batch_size", "transformer_batch_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"Positive integer required: {key}")
    if config["environment"]["id"] != "ALE/Pong-v5":
        raise ValueError("Only the agreed Pong environment is supported")
    if not 1 <= config["collection_steps"] <= 1000:
        raise ValueError("Pilot collection must be bounded to 1..1000 transitions")
    if config["autoencoder_updates"] > 10 or config["transformer_updates"] > 10:
        raise ValueError("Pilot update budgets must remain tiny")
    context = config["model"]["context_transitions"]
    if config["collection_steps"] < context or config["environment"]["max_episode_steps"] < context:
        raise ValueError("Collection and episode budgets must support a full context window")
    if type(config["rollout_horizon"]) is not int or not 1 <= config["rollout_horizon"] <= 32:
        raise ValueError("Pilot rollout horizon must be an integer in 1..32")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("A finite positive learning rate is required")
    if not 0 < config["max_wall_seconds"] <= 1800:
        raise ValueError("Pilot wall-clock target must be at most 1800 seconds")
    return config


def parameter_hash(parameters):
    digest = hashlib.sha256()
    for parameter in parameters:
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def safe_run_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / "runs") or path == ROOT / "runs":
        raise ValueError("Pilot artifacts must stay in a child directory of workspace runs/")
    return path


def transformer_optimizer(model, learning_rate):
    # Reuse the pinned matrix-only decay grouping, without constructing an agent.
    from simulusion.models.iris_agent import IRISAgent
    return torch.optim.AdamW(IRISAgent._decay_param_groups(model.transformer, 0.01), lr=learning_rate)


def make_model(config, device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        model = VideoWorldModel(config["model"], action_size=6)
    return model.to(device)


def collect_pilot(config, collection_id):
    settings = dict(config["environment"])
    settings.pop("id")
    env = make_pong_env(**settings)
    try:
        dataset, protocol = collect(env, config["collection_steps"], config["seed"],
                                    collection_id=collection_id)
    finally:
        env.close()
    protocol["environment"] = {"id": "ALE/Pong-v5", **ALE_SETTINGS, **settings}
    return dataset, protocol


def prepare(config):
    """Real collector -> sampled batch -> actual tokenizer/Transformer, forward only."""
    started = time.perf_counter()
    dataset, protocol = collect_pilot(config, "step_1_5_cpu")
    rng = np.random.default_rng(config["seed"])
    sample = dataset.sample(config["model"]["context_transitions"], config["transformer_batch_size"], rng)
    batch = tensor_batch(sample)
    model = make_model(config).eval()
    ae_optimizer = torch.optim.Adam(list(model.encoder.parameters()) + list(model.decoder.parameters()),
                                    lr=config["learning_rate"])
    tf_optimizer = transformer_optimizer(model, config["learning_rate"])
    empty_optimizer_states = len(ae_optimizer.state) + len(tf_optimizer.state)
    before = parameter_hash(model.parameters())
    trace = []
    original = model.transformer.generate_frame_cached

    def traced(action, *args, **kwargs):
        trace.append(action.detach().cpu().tolist())
        return original(action, *args, **kwargs)

    model.transformer.generate_frame_cached = traced
    with torch.inference_mode():
        loss, metrics = model.transformer_loss(batch)
        ae_loss, _ = model.autoencoder_loss(batch["observations"][:, 0])
        actions = torch.arange(32).remainder(model.action_size)
        rollout = model.rollout(batch["observations"][:1, 0], actions, config["seed"], 32)
    model.transformer.generate_frame_cached = original
    after = parameter_hash(model.parameters())
    parameter_count = sum(p.numel() for p in model.parameters())
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": UPSTREAM_SHA, "config": config, "protocol": protocol,
        "sample_episode_ids": sample["episode_ids"], "sample_starts": sample["starts"],
        "observation_batch_shape": list(batch["observations"].shape),
        "action_batch_shape": list(batch["actions"].shape),
        "termination_target_is_separate_from_truncation": True,
        "transformer_shapes": {k: v for k, v in metrics.items() if isinstance(v, list)},
        "random_weight_forward_losses_finite": bool(torch.isfinite(loss) and torch.isfinite(ae_loss)),
        "rollout_frames_shape": list(rollout["frames"].shape),
        "rollout_tokens_shape": list(rollout["tokens"].shape),
        "external_actions_at_transformer": trace,
        "action_trace_matches": trace == [[int(a)] for a in actions.tolist()],
        "initial_frame_alignment_matches": torch.equal(rollout["frames"][:, 0], batch["observations"][:1, 0]),
        "cache_reprime_count": rollout["reprime_count"],
        "largest_position": rollout["largest_position"],
        "cache_capacity_tokens": rollout["cache_capacity_tokens"],
        "parameter_count": parameter_count, "parameter_bytes_fp32": parameter_count * 4,
        "basic_checkpoint_bytes_estimate": parameter_count * 12,
        "estimate_scope": "FP32 weights plus two Adam moments; excludes allocator, activations, and metadata",
        "parameters_unchanged": before == after, "parameter_sha256": after,
        "optimizer_constructors_checked": True, "optimizer_state_entries_before_training": empty_optimizer_states,
        "cpu_elapsed_seconds": time.perf_counter() - started,
        "optimizer_updates": {"autoencoder": 0, "transformer": 0, "actor_critic": 0},
        "model_training_performed": False, "random_weight_video_quality_claim": False,
        "cuda_runtime_verified": False, "ready_to_execute_gpu_pilot": False,
    }


def execute(config, run_dir, device="cuda:0", *, resume=False, stop_after=None):
    """Explicit CUDA pilot; torchrun supplies the two-rank DDP environment."""
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory; silent CPU training fallback is forbidden")
    from .cuda_pilot import execute as cuda_execute
    return cuda_execute(config, run_dir, device, resume=resume, stop_after=stop_after)

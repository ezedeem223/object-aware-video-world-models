"""Shared fixed-data AE/TF steps for bounded Phase 2.5 feasibility work."""

import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import ROOT, UPSTREAM_SHA
from .checkpoint import cpu_tree, assert_equal, sha256
from .offline import load_archive, validation_frames, object_mask, BACKGROUND
from .pilot import make_model, transformer_optimizer, parameter_hash


def config():
    pilot = json.loads((ROOT / "configs/pilot.json").read_text())
    return {"seed": 20261117, "model": pilot["model"], "autoencoder_batch_size": 32,
            "transformer_batch_size": 8, "autoencoder_lr": 1e-3, "transformer_lr": 1e-4,
            "precision": "FP32", "context_transitions": 20, "vq_policy": "train-latent initialization then gradient VQ; no automatic forward revival",
            "foreground_alpha": 0.0, "history_frames": 5, "gradient_clip": 10.0}


def identity(dataset_path):
    files = sorted([*ROOT.glob("pollux/*.py"), ROOT / "scripts/readiness_gpu.py"])
    return {"upstream_sha": UPSTREAM_SHA, "dataset_sha256": sha256(dataset_path),
            "source_sha256_lf": {str(p.relative_to(ROOT)).replace("\\", "/"):
                                 hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}}


def optimizers(model, cfg):
    ae = torch.optim.Adam([*model.encoder.parameters(), *model.decoder.parameters()], lr=cfg["autoencoder_lr"])
    tf = transformer_optimizer(model, cfg["transformer_lr"])
    return ae, tf


def set_stage(model, stage):
    for p in model.encoder.parameters():
        p.requires_grad_(stage == "autoencoder")
    for p in model.decoder.parameters():
        p.requires_grad_(stage == "autoencoder")
    for p in model.transformer.parameters():
        p.requires_grad_(stage == "transformer")
    model.train()
    model.encoder.quantizer.eval()
    if stage == "transformer":
        model.encoder.eval()
        model.decoder.eval()


def ae_loss(model, frames, alpha):
    latent, _, vq = model.encoder(frames)
    reconstruction = model.decoder(latent)
    l1 = F.l1_loss(reconstruction, frames)
    bg = torch.tensor(BACKGROUND, device=frames.device)[None, :, None, None]
    foreground = ((frames - bg).abs().amax(1, keepdim=True) > .08).float()
    foreground[:, :, :10] = 0
    foreground[:, :, 60:] = 0
    foreground[:, :, :, :5] = 0
    foreground[:, :, :, 58:] = 0
    fg = ((reconstruction - frames).abs() * foreground).sum() / (3 * foreground.sum().clamp_min(1))
    return l1 + vq["vq_loss"] + alpha * fg


@torch.no_grad()
def initialize_codebook(model, train, cfg):
    """One train-only latent seeding; explicitly not counted as optimizer learning."""
    rng = np.random.default_rng(cfg["seed"])
    sample = train.sample(1, 64, rng)
    frames = torch.as_tensor(sample["observations"][:, 0], device=model.device).float() / 255
    captured = []
    hook = model.encoder.quantizer.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().cpu()))
    model.eval()
    before = parameter_hash(model.encoder.quantizer.parameters())
    model.encoder(frames)
    hook.remove()
    vectors = captured[0].permute(0, 2, 3, 1).reshape(-1, cfg["model"]["token_embedding_dim"]).numpy()
    centers = [vectors[0]]
    closest = np.full(len(vectors), np.inf)
    for _ in range(cfg["model"]["vocab_size"] - 1):
        closest = np.minimum(closest, ((vectors - centers[-1]) ** 2).sum(1))
        centers.append(vectors[int(closest.argmax())])
    centers = np.stack(centers)
    for _ in range(10):
        distance = ((vectors[:, None] - centers[None]) ** 2).sum(2)
        assignments = distance.argmin(1)
        for k in range(len(centers)):
            if np.any(assignments == k):
                centers[k] = vectors[assignments == k].mean(0)
    model.encoder.quantizer.codebook.weight.copy_(torch.as_tensor(centers, device=model.device))
    return {"policy": cfg["vq_policy"], "source_split": "train", "latent_vectors": len(vectors),
            "optimizer_updates": 0, "before_sha256": before,
            "after_sha256": parameter_hash(model.encoder.quantizer.parameters())}


@torch.no_grad()
def reconstruction_metrics(model, val, metadata, image_path=None):
    selected = validation_frames(val, metadata)
    frames = torch.as_tensor(np.stack([ep.observations[t] for ep, t, _ in selected]), device=model.device).float() / 255
    with model.evaluating():
        z, indices, vq = model.encoder(frames)
        recon = model.decoder(z).clamp(0, 1)
    actual, predicted = frames.cpu().numpy(), recon.cpu().numpy()
    metrics = {"global_mae": float(np.abs(predicted - actual).mean()),
               "perplexity_batch": float(vq["perplexity"]),
               "used_codes": int(indices.unique().numel()), "vocabulary": model.config["vocab_size"],
               "code_histogram": np.bincount(indices.cpu().numpy().reshape(-1), minlength=model.config["vocab_size"]).tolist(),
               "sample_ids": [{"episode_id": ep.episode_id, "t": t} for ep, t, _ in selected]}
    for name in ("ball", "player"):
        mask = np.stack([object_mask(ob[name], 0) for _, _, ob in selected])[:, None]
        denom = max(1, int(mask.sum()) * 3)
        metrics[name + "_mae"] = float((np.abs(predicted - actual) * mask).sum() / denom)
        bg = BACKGROUND[None, :, None, None]
        metrics[name + "_background_baseline_mae"] = float((np.abs(actual - bg) * mask).sum() / denom)
        if name == "ball":
            input_signal = np.maximum((actual - bg).min(1, keepdims=True), 0)
            pred_signal = np.maximum((predicted - bg).min(1, keepdims=True), 0)
            metrics["ball_signal_recovery"] = float((pred_signal * mask).sum() / max(1e-8, (input_signal * mask).sum()))
    if image_path:
        tiles = []
        for i, (_, _, ob) in enumerate(selected[:12]):
            source = (actual[i].transpose(1, 2, 0) * 255).astype(np.uint8)
            decoded = (predicted[i].transpose(1, 2, 0) * 255).astype(np.uint8)
            x0, y0, x1, y1 = ob["ball"]
            x, y = int((x0 + x1) * .2), int((y0 + y1) * 64 / 420)
            crop1 = source[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
            crop2 = decoded[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
            row = np.concatenate([cv2.resize(v, (128, 128), interpolation=cv2.INTER_NEAREST)
                                  for v in (source, decoded, crop1, crop2)], axis=1)
            tiles.append(row)
        grid = np.concatenate(tiles, axis=0)
        cv2.imwrite(str(image_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return metrics


@torch.no_grad()
def tokenize(model, dataset):
    before = cpu_tree(model.state_dict())
    cache = {}
    for ep in dataset.episodes:
        chunks = []
        for start in range(0, len(ep.observations), 64):
            frames = torch.as_tensor(ep.observations[start:start + 64].copy(), device=model.device).float() / 255
            chunks.append(model.encode(frames).cpu())
        cache[ep.episode_id] = torch.cat(chunks)
    assert_equal(before, cpu_tree(model.state_dict()))
    return cache


def sample_batch(dataset, rng, size, device, length=1, cache=None):
    windows = dataset.windows(length)
    if type(size) is not int or not 0 < size <= len(windows):
        raise ValueError("Unique global batch must fit the available within-episode windows")
    selected = [windows[int(i)] for i in rng.choice(len(windows), size=size, replace=False)]
    sample = {key: np.stack([getattr(dataset.episodes[i], key)[s:s + length + (key == "observations")]
                            for i, s in selected])
              for key in ("observations", "actions", "rewards", "terminated", "truncated")}
    sample["episode_ids"] = [dataset.episodes[i].episode_id for i, _ in selected]
    sample["starts"] = [s for _, s in selected]
    batch = {"actions": torch.as_tensor(sample["actions"], device=device).long(),
             "rewards": torch.as_tensor(sample["rewards"], device=device).float(),
             "terminated": torch.as_tensor(sample["terminated"], device=device).long()}
    if cache is None:
        batch["observations"] = torch.as_tensor(sample["observations"], device=device).float() / 255
    else:
        batch["tokens"] = torch.stack([cache[eid][start:start + length + 1] for eid, start in
                                         zip(sample["episode_ids"], sample["starts"])]).to(device)
    batch["sample_ids"] = list(zip(sample["episode_ids"], sample["starts"]))
    return batch


def token_loss(model, batch):
    tokens = batch["tokens"]
    logits, rewards, terms = model.transformer(tokens, batch["actions"])
    return (F.cross_entropy(logits.reshape(-1, model.config["vocab_size"]), tokens[:, 1:].reshape(-1)) +
            F.cross_entropy(rewards.reshape(-1, 3), (batch["rewards"].sign().long() + 1).reshape(-1)) +
            F.cross_entropy(terms.reshape(-1, 2), batch["terminated"].reshape(-1)))


def payload(model, ae, tf, cfg, rng, progress, dataset_path, metrics, cursor):
    return {"format_version": 2, "stage": "diagnostic_autoencoder", "world_size": 1,
            "model": model.state_dict(), "autoencoder_optimizer": ae.state_dict(),
            "transformer_optimizer": tf.state_dict(), "scheduler": None, "scaler": None,
            "config": cfg, "progress": dict(progress), "identity": identity(dataset_path),
            "sampler_rng": rng.bit_generator.state, "sampler_cursor_frames": cursor,
            "torch_cpu_rng": torch.get_rng_state(),
            "torch_cuda_rng": torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None,
            "metrics": metrics, "main_training": False}


def restore_state(saved, model, ae, tf, dataset_path, *, expected_identity=None):
    """One strict model/optimizer/data/source/RNG path for resumes and CPU integration."""
    expected = identity(dataset_path) if expected_identity is None else expected_identity
    if saved["identity"] != expected or saved["world_size"] != 1:
        raise ValueError("Resume source, data or world size differs")
    model.load_state_dict(saved["model"])
    ae.load_state_dict(saved["autoencoder_optimizer"])
    tf.load_state_dict(saved["transformer_optimizer"])
    assert_equal(saved["model"], cpu_tree(model.state_dict()))
    assert_equal(saved["autoencoder_optimizer"], cpu_tree(ae.state_dict()))
    assert_equal(saved["transformer_optimizer"], cpu_tree(tf.state_dict()))
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["sampler_rng"]
    torch.set_rng_state(saved["torch_cpu_rng"])
    if model.device.type == "cuda":
        if saved["torch_cuda_rng"] is None:
            raise ValueError("CUDA resume requires the saved CUDA RNG")
        torch.cuda.set_rng_state(saved["torch_cuda_rng"], model.device)
        assert_equal(saved["torch_cuda_rng"], torch.cuda.get_rng_state(model.device))
    elif saved["torch_cuda_rng"] is not None:
        raise ValueError("This diagnostic does not support CUDA-to-CPU migration")
    return rng

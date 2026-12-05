"""One pre-registered width64 AE experiment; original losses and gates are reused."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from . import ROOT, UPSTREAM_SHA
from .checkpoint import assert_equal, cpu_tree, sha256
from .offline import BACKGROUND, load_archive, object_mask, validation_frames
from .readiness import identity, reconstruction_metrics

sys.path.insert(0, str(ROOT / "scripts"))
from readiness_evaluation import ball_evidence, viability_checks


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    before, after = cfg["baseline_config"], cfg["candidate_config"]
    expected = copy.deepcopy(before)
    expected["model"]["encoder_channels"] = 64
    if before["model"]["encoder_channels"] != 16 or after != expected:
        raise ValueError("The only candidate recipe change must be AE width 16 -> 64")
    if (cfg["target_ae_updates"] != 768 or cfg["transformer_updates"] != 0 or cfg["world_size"] != 1
            or cfg["precision"] != "FP32" or cfg["main_training_execution_allowed"]):
        raise ValueError("One 768-update, single-rank FP32 AE diagnostic only")
    if cfg["foreground_schedule"] != [{"first_update": 1, "last_update": 256, "alpha": 0.0},
                                       {"first_update": 257, "last_update": 768, "alpha": 1.0}]:
        raise ValueError("Preserve the actual reference loss schedule")
    if any(cfg[k] != 20261117 for k in ("model_seed", "sampler_seed", "latent_initialization_seed")):
        raise ValueError("Frozen reference seeds required")
    return cfg


def experiment_identity(data, config_path, contract_path):
    result = identity(data)
    normalized = lambda p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    result.update(config_sha256_lf=normalized(config_path), validation_contract_sha256_lf=normalized(contract_path),
                  runner_sha256_lf=hashlib.sha256((ROOT / "scripts/capacity_gpu.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                  gate_source_sha256_lf=hashlib.sha256((ROOT / "scripts/readiness_evaluation.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    return result


def alpha_at(step):
    if not 1 <= step <= 770:
        raise ValueError("Unexpected bounded AE counter")
    return 0.0 if step <= 256 else 1.0


def optimizer_contract(model, ae, tf):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return {label: [{"lr": group["lr"], "weight_decay": group.get("weight_decay", 0),
                     "parameters": [{"name": names[id(p)], "shape": list(p.shape), "dtype": str(p.dtype)}
                                    for p in group["params"]]} for group in optimizer.param_groups]
            for label, optimizer in (("autoencoder", ae), ("transformer", tf))}


def trace_next(previous, sample_ids):
    return hashlib.sha256(bytes.fromhex(previous) + json.dumps(sample_ids, separators=(",", ":")).encode()).hexdigest()


def selected_validation(data_path, contract_path):
    val, meta = load_archive(data_path, "validation")
    selected = validation_frames(val, meta)
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    ids = [{"episode_id": ep.episode_id, "t": int(t)} for ep, t, _ in selected]
    if ids != contract["primary_sample_ids"] or sha256(data_path) != contract["dataset_sha256"]:
        raise ValueError("The exact pre-registered original validation set must match")
    return val, meta, selected, contract


def _object_metrics(actual, predicted, masks):
    result = {"global_mae": float(np.abs(predicted - actual).mean())}
    for name in ("ball", "player"):
        mask = masks[name][:, None]
        denominator = max(1, int(mask.sum()) * 3)
        result[name + "_mae"] = float((np.abs(predicted - actual) * mask).sum() / denominator)
        result[name + "_background_baseline_mae"] = float((np.abs(actual - BACKGROUND[None, :, None, None]) * mask).sum() / denominator)
    result.update(ball_evidence(actual, predicted, masks["ball"]))
    return result


@torch.no_grad()
def evaluate(model, data, contract_path, preview=None):
    val, metadata, selected, contract = selected_validation(data, contract_path)
    state_before = cpu_tree(model.state_dict())
    # Keep the original primary metric implementation, including masks and precision.
    metrics = reconstruction_metrics(model, val, metadata)
    frames = torch.as_tensor(np.stack([ep.observations[t] for ep, t, _ in selected]), device=model.device).float() / 255
    captured = []
    hook = model.encoder.quantizer.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    try:
        with model.evaluating():
            quantized, indices, _ = model.encoder(frames)
            raw_decoded = model.decoder(quantized)
            decoded = raw_decoded.clamp(0, 1)
    finally:
        hook.remove()
    actual, predicted = frames.cpu().numpy(), decoded.cpu().numpy()
    masks = {name: np.stack([object_mask(objects[name], 0) for _, _, objects in selected]) for name in ("ball", "player")}
    recomputed = _object_metrics(actual, predicted, masks)
    for key in ("global_mae", "ball_mae", "player_mae", "ball_background_baseline_mae", "ball_signal_recovery"):
        if not np.isclose(metrics[key], recomputed[key], rtol=1e-5, atol=1e-7):
            raise ValueError("Primary metric parity failed: " + key)
    metrics.update(ball_evidence(actual, predicted, masks["ball"]))
    flat = indices.reshape(len(frames), -1).cpu().numpy()
    metrics.update(unique_token_grids=len(np.unique(flat, axis=0)),
                   input_variance_across_frames=float(frames.var(0).mean()),
                   encoder_variance_across_frames=float(captured[-1].var(0).mean()),
                   quantized_variance_across_frames=float(quantized.var(0).mean()),
                   decoded_variance_across_frames=float(raw_decoded.var(0).mean()),
                   clamped_decoded_variance_across_frames=float(decoded.var(0).mean()))
    family_of = {row["episode_id"]: row["family_id"] for row in metadata["episodes"]}
    families = {}
    for family in contract["validation_families"]:
        subset = [i for i, (ep, _, _) in enumerate(selected) if family_of[ep.episode_id] == family]
        if not subset:
            raise ValueError("Missing pre-registered family")
        family_metrics = _object_metrics(actual[subset], predicted[subset], {k: v[subset] for k, v in masks.items()})
        family_metrics.update(used_codes=int(np.unique(flat[subset]).size), unique_token_grids=len(np.unique(flat[subset], axis=0)),
                              sample_ids=[contract["primary_sample_ids"][i] for i in subset])
        family_metrics["descriptive_concerns"] = [name for name, flag in {
            "constant_token_grid": family_metrics["unique_token_grids"] == 1,
            "constant_reconstruction": family_metrics["unique_reconstructed_frames"] == 1,
            "zero_ball_signal": family_metrics["ball_signal_recovery"] == 0,
            "no_matched_input_ball_advantage": family_metrics["ball_signal_matched_minus_shuffled"] <= 0,
        }.items() if flag]
        families[family] = family_metrics
    assert_equal(state_before, cpu_tree(model.state_dict()))
    if preview:
        preview = Path(preview)
        preview.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (episode, t, objects) in enumerate(selected):
            source, reconstruction = [(value[i].transpose(1, 2, 0) * 255).astype(np.uint8) for value in (actual, predicted)]
            x0, y0, x1, y1 = objects["ball"]
            x, y = int((x0 + x1) * .2), int((y0 + y1) * 64 / 420)
            crops = [v[max(0, y - 4):y + 5, max(0, x - 4):x + 5] for v in (source, reconstruction)]
            tiles = [cv2.resize(v, (128, 128), interpolation=cv2.INTER_NEAREST) for v in (source, reconstruction, *crops)]
            row = np.concatenate(tiles, axis=1)
            label = np.zeros((22, row.shape[1], 3), dtype=np.uint8)
            cv2.putText(label, f"{episode.episode_id} t={t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
            rows.append(np.concatenate((label, row)))
        if not cv2.imwrite(str(preview), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR)):
            raise OSError("Preview write failed")
    return metrics, {"families": families, "pre_registered_contract_sha256": sha256(contract_path),
                     "rule": "Descriptive per-family audit of the SAME 24 primary frames; no eighth numeric gate"}


def decision(initial, final, gradients_finite, family_audit):
    checks = viability_checks({"initial_validation": initial, "final_validation": final,
                               "all_gradients_finite_positive": gradients_finite})
    concerns = {k: v["descriptive_concerns"] for k, v in family_audit["families"].items() if v["descriptive_concerns"]}
    status = "AE_CAPACITY_FAIL"
    if all(checks.values()):
        status = "PRIMARY_GATE_PASS_WITH_REPRESENTATIVENESS_CONCERN" if concerns else "AE_CAPACITY_PASS"
    return {"status": status, "primary_checks": checks, "primary_gate_pass": all(checks.values()),
            "family_concerns": concerns, "recovery_eligible": status == "AE_CAPACITY_PASS", "main_execution_allowed": False}

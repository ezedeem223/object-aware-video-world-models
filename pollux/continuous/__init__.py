"""One diagnostic continuous AE stage; the historical discrete path is unchanged."""
import copy
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from pollux import ROOT, UPSTREAM_SHA
from pollux.capacity import _object_metrics, selected_validation, trace_next
from pollux.checkpoint import assert_equal, atomic_json, cpu_tree, sha256
from pollux.offline import BACKGROUND, object_mask
from pollux.pilot import make_model
from pollux.readiness import sample_batch

STAGE = "continuous_ae_control"
FORMAT = "pollux.continuous.v1"


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    expected_model = {"vocab_size": 64, "token_embedding_dim": 64, "encoder_channels": 64,
                      "residual_blocks": 1, "transformer_embed_dim": 64, "transformer_layers": 2,
                      "transformer_heads": 4, "context_transitions": 20, "dropout": .1}
    if (cfg["stage"] != STAGE or cfg["execution_allowed"] or cfg["main_training"]
            or not cfg["requires_manual_budget"] or cfg["approved_training_budget_seconds"] is not None
            or cfg["model"] != expected_model or cfg["target_updates"] != 768
            or cfg["batch_size"] != 32 or cfg["transformer_updates"] != 0
            or cfg["precision"] != "FP32" or cfg["world_size"] != 1 or cfg["seed"] != 20261117
            or cfg["gradient_clip"] != 10.0 or cfg["primary_endpoint_update"] != 768
            or cfg["upstream_sha"] != UPSTREAM_SHA):
        raise ValueError("C1 frozen scientific recipe or execution interlock differs")
    if cfg["optimizer"] != {"lr": .001, "betas": [.9, .999], "eps": 1e-8, "weight_decay": 0, "amsgrad": False}:
        raise ValueError("C1 must preserve the initial reference Adam options")
    if cfg["foreground_schedule"] != [{"first_update": 1, "last_update": 256, "alpha": 0.0},
                                       {"first_update": 257, "last_update": 768, "alpha": 1.0}]:
        raise ValueError("C1 foreground schedule differs")
    if cfg["checkpoint_updates"] != [0, 32, 64, 128, 256, 512, 768] or cfg["validation_updates"] != [0, 1, 4, 32, 64, 128, 256, 257, 512, 768]:
        raise ValueError("C1 fixed checkpoints and diagnostic evaluation points differ")
    return cfg


def encode_continuous(encoder, frames):
    """Exact pinned IRISEncoder backbone/projection, before quantizer invocation."""
    hidden = frames
    for index, (conv, residuals) in enumerate(zip(encoder.conv_blocks, encoder.layer_residuals)):
        hidden = residuals(conv(hidden))
        name = encoder.attention_at_layer.get(index)
        if name is not None:
            hidden = encoder.attentions[name](hidden)
    return encoder.projection(hidden)


def active_named_parameters(model):
    return [(name, parameter) for name, parameter in model.named_parameters()
            if (name.startswith("encoder.") and not name.startswith("encoder.quantizer.")) or name.startswith("decoder.")]


def set_stage(model):
    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    for _, parameter in active_named_parameters(model):
        parameter.requires_grad_(True)
    model.encoder.quantizer.eval()
    model.transformer.eval()


def new_optimizer(model, cfg):
    set_stage(model)
    options = dict(cfg["optimizer"])
    options["betas"] = tuple(options["betas"])
    return torch.optim.Adam([p for _, p in active_named_parameters(model)], **options)


def optimizer_contract(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [{"parameters": [{"name": names[id(p)], "shape": list(p.shape), "dtype": str(p.dtype)} for p in g["params"]],
             "lr": g["lr"], "betas": list(g["betas"]), "eps": g["eps"],
             "weight_decay": g["weight_decay"], "amsgrad": g["amsgrad"]} for g in optimizer.param_groups]


def fresh_model(initial, cfg, device="cpu"):
    if sha256(initial) != cfg["initial_checkpoint_sha256"]:
        raise ValueError("C1 initial checkpoint SHA differs")
    saved = torch.load(initial, map_location="cpu", weights_only=True)
    if (saved["progress"] != {"autoencoder": 0, "transformer": 0}
            or saved["config"]["model"] != cfg["model"] or saved["config"]["seed"] != cfg["seed"]
            or saved["autoencoder_optimizer"]["state"] or saved["transformer_optimizer"]["state"]):
        raise ValueError("C1 requires original untrained ae0/tf0 weights and no inherited moments")
    old_options = saved["autoencoder_optimizer"]["param_groups"][0]
    for name, expected in cfg["optimizer"].items():
        actual = list(old_options[name]) if name == "betas" else old_options[name]
        if actual != expected:
            raise ValueError("Reference Adam option mismatch: " + name)
    model = make_model(saved["config"], device)
    model.load_state_dict(saved["model"], strict=True)
    assert_equal(cpu_tree(model.state_dict()), saved["model"])
    return model, new_optimizer(model, cfg)


def loss_parts(model, frames, alpha):
    latents = encode_continuous(model.encoder, frames)
    reconstruction = model.decoder(latents)
    global_l1 = F.l1_loss(reconstruction, frames)
    bg = torch.tensor(BACKGROUND, device=frames.device)[None, :, None, None]
    foreground = ((frames - bg).abs().amax(1, keepdim=True) > .08).float()
    foreground[:, :, :10] = 0
    foreground[:, :, 60:] = 0
    foreground[:, :, :, :5] = 0
    foreground[:, :, :, 58:] = 0
    fg = ((reconstruction - frames).abs() * foreground).sum() / (3 * foreground.sum().clamp_min(1))
    return global_l1 + alpha * fg, {"global_l1": global_l1, "foreground_l1": fg,
                                   "latent_variance": latents.var(0).mean(), "output_variance": reconstruction.var(0).mean()}


def update(model, optimizer, batch, step, cfg):
    alpha = 0.0 if step <= 256 else 1.0
    optimizer.zero_grad(set_to_none=True)
    loss, parts = loss_parts(model, batch["observations"][:, 0], alpha)
    if not torch.isfinite(loss):
        raise ValueError("C1 nonfinite loss before optimizer update")
    parameters = [p for _, p in active_named_parameters(model)]
    if [id(p) for g in optimizer.param_groups for p in g["params"]] != [id(p) for p in parameters]:
        raise ValueError("C1 optimizer parameter membership differs")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"], error_if_nonfinite=True)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("C1 nonpositive or nonfinite gradient norm")
    optimizer.step()
    if not torch.stack([torch.isfinite(p).all() for p in parameters]).all():
        raise ValueError("C1 nonfinite parameters after update; retain preceding checkpoint")
    return {"update": step, "loss": float(loss.detach()), "gradient_norm": float(norm),
            "foreground_alpha": alpha, "lr": optimizer.param_groups[0]["lr"],
            **{k: float(v.detach()) for k, v in parts.items()}}


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def frozen_state(model):
    return {n: t for n, t in model.state_dict().items() if n.startswith(("encoder.quantizer.", "transformer."))}


def verify_reference_trace(dataset, trace_path, cfg):
    if sha256(trace_path) != cfg["reference_trace_sha256"]:
        raise ValueError("COMPARABILITY_BLOCKED: reference trace bytes differ")
    rows = [json.loads(s) for s in Path(trace_path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != 768:
        raise ValueError("COMPARABILITY_BLOCKED: reference must contain all 768 batches")
    windows = dataset.windows(1)
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    states, trace = [copy.deepcopy(rng.bit_generator.state)], "0" * 64
    for step, row in enumerate(rows, 1):
        indices = rng.choice(len(windows), size=32, replace=False)
        ids = [[dataset.episodes[windows[int(i)][0]].episode_id, windows[int(i)][1]] for i in indices]
        trace = trace_next(trace, ids)
        if row["update"] != step or row["sample_ids"] != ids or row["chain_sha256"] != trace:
            raise ValueError("COMPARABILITY_BLOCKED: batch ID/order/chain mismatch at " + str(step))
        states.append(copy.deepcopy(rng.bit_generator.state))
    if trace != cfg["reference_final_chain_sha256"]:
        raise ValueError("COMPARABILITY_BLOCKED: final reference chain differs")
    return rows, states


def matched_batch(dataset, rng, step, reference, trace, device):
    batch = sample_batch(dataset, rng, 32, device)
    ids = [list(x) for x in batch["sample_ids"]]
    trace = trace_next(trace, ids)
    if ids != reference[step - 1]["sample_ids"] or trace != reference[step - 1]["chain_sha256"]:
        raise ValueError("COMPARABILITY_BLOCKED: actual training batch differs at " + str(step))
    return batch, trace


def rng_state():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": {"name": state[0], "keys": torch.from_numpy(state[1].astype(np.int64)),
             "position": state[2], "has_gauss": state[3], "cached_gaussian": state[4]}, "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(0) if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n["name"], n["keys"].numpy().astype(np.uint32), n["position"], n["has_gauss"], n["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"])
    if (state["torch_cuda"] is None) != (not torch.cuda.is_available()):
        raise ValueError("C1 exact resume does not support CPU/CUDA migration")
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state(state["torch_cuda"], 0)


def identity(data, config, contract, trace):
    cfg = load_config(config)
    if sha256(data) != cfg["dataset_sha256"] or sha256(contract) != cfg["validation_contract_sha256"] or sha256(trace) != cfg["reference_trace_sha256"]:
        raise ValueError("C1 source data/validation/reference identity mismatch")
    files = [*ROOT.glob("pollux/*.py"), *ROOT.glob("pollux/continuous/*.py"), ROOT / "scripts/readiness_evaluation.py",
             ROOT / "scripts/continuous_control_gpu.py"]
    normalized = lambda p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return {"stage": STAGE, "upstream_sha": UPSTREAM_SHA, "initial_checkpoint_sha256": cfg["initial_checkpoint_sha256"],
            "dataset_sha256": sha256(data), "config_sha256_lf": normalized(config), "validation_contract_sha256": sha256(contract),
            "reference_trace_sha256": sha256(trace), "source_sha256_lf": {p.relative_to(ROOT).as_posix(): normalized(p) for p in sorted(files)}}


def save(directory, model, optimizer, cfg, sampler, count, trace, ident, details):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"checkpoint_continuous_ae{count}_tf0.pt"
    path = directory / name
    if path.exists():
        raise FileExistsError("C1 refuses to overwrite a retained stage checkpoint")
    value = {"format": FORMAT, "stage": STAGE, "config": cfg, "identity": ident, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "optimizer_contract": optimizer_contract(model, optimizer),
             "progress": {"continuous_ae": count, "transformer": 0}, "sampler_rng": sampler.bit_generator.state,
             "sampler_cursor_frames": count * 32, "sample_chain_sha256": trace, "rng": rng_state(), "details": details,
             "main_training": False, "discrete_tokenizer_accepted": False}
    temp = path.with_suffix(".pt.tmp")
    torch.save(cpu_tree(value), temp)
    temp.replace(path)
    pointer = {"stage": STAGE, "file": name, "sha256": sha256(path), "bytes": path.stat().st_size, "updates": count,
               "elapsed_active_stage_seconds": details.get("elapsed_active_stage_seconds"),
               "user_budget_seconds": details.get("user_budget_seconds"), "terminal": details.get("terminal", False)}
    atomic_json(directory / "latest.json", pointer)
    return pointer


def restore(saved, model, optimizer, cfg, ident, states, reference):
    if saved.get("format") != FORMAT or saved.get("stage") != STAGE or saved.get("discrete_tokenizer_accepted") is not False:
        raise ValueError("C1 stage-specific format rejects discrete or mislabeled checkpoints")
    if saved["config"] != cfg or saved["identity"] != ident or saved["main_training"]:
        raise ValueError("C1 config/source/data/stage mismatch")
    count = saved["progress"].get("continuous_ae")
    if type(count) is not int or not 0 <= count <= 768 or saved["progress"].get("transformer") != 0:
        raise ValueError("C1 invalid progress")
    expected_trace = reference[count - 1]["chain_sha256"] if count else "0" * 64
    if (saved["optimizer_contract"] != optimizer_contract(model, optimizer) or saved["sampler_rng"] != states[count]
            or saved["sampler_cursor_frames"] != count * 32 or saved["sample_chain_sha256"] != expected_trace):
        raise ValueError("C1 optimizer mapping or sampler counter/trace differs")
    opt_states = saved["optimizer"]["state"]
    if (count == 0 and opt_states) or (count > 0 and (len(opt_states) != len(active_named_parameters(model))
            or any(float(v["step"]) != count for v in opt_states.values()))):
        raise ValueError("C1 optimizer step counters differ")
    if state_hash({n:t for n,t in saved["model"].items() if n.startswith(("encoder.quantizer.", "transformer."))}) != state_hash(frozen_state(model)):
        raise ValueError("C1 frozen codebook/Transformer state differs from initialization")
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    if optimizer_contract(model, optimizer) != saved["optimizer_contract"]:
        raise ValueError("C1 restored optimizer options differ from frozen contract")
    assert_equal(cpu_tree(model.state_dict()), saved["model"])
    assert_equal(cpu_tree(optimizer.state_dict()), saved["optimizer"])
    sampler = np.random.Generator(np.random.PCG64())
    sampler.bit_generator.state = saved["sampler_rng"]
    restore_rng(saved["rng"])
    set_stage(model)
    return sampler


class BlockedEvaluator(ValueError):
    pass


@torch.inference_mode()
def evaluate(model, data, contract_path, preview=None):
    before, random_before = state_hash(model.state_dict()), rng_state()
    _, metadata, selected, contract = selected_validation(data, contract_path)
    frames = torch.as_tensor(np.stack([ep.observations[t] for ep, t, _ in selected]), device=model.device).float() / 255
    try:
        with model.evaluating():
            latent = encode_continuous(model.encoder, frames)
            raw = model.decoder(latent)
            predicted_tensor = raw.clamp(0, 1)
            shuffled = model.decoder(encode_continuous(model.encoder, frames.roll(1, 0))).clamp(0, 1)
            try:
                torch.testing.assert_close(shuffled, predicted_tensor.roll(1, 0), rtol=1e-5, atol=1e-7)
            except AssertionError as error:
                raise BlockedEvaluator("BLOCKED_EVALUATOR: changed-input continuous path violates original roll definition") from error
        if before != state_hash(model.state_dict()):
            raise BlockedEvaluator("BLOCKED_EVALUATOR: evaluation mutated model state")
        actual, predicted = frames.cpu().numpy(), predicted_tensor.cpu().numpy()
        if not np.any(actual != np.roll(actual, 1, axis=0)):
            raise BlockedEvaluator("BLOCKED_EVALUATOR: permutation did not change input")
        masks = {name: np.stack([object_mask(objects[name], 0)
                                for _, _, objects in selected]) for name in ("ball", "player")}
        metrics = _object_metrics(actual, predicted, masks)
        metrics.update(encoder_variance_across_frames=float(latent.var(0).mean()), decoded_variance_across_frames=float(raw.var(0).mean()),
                       clamped_decoded_variance_across_frames=float(predicted_tensor.var(0).mean()),
                       unique_latent_frames=len(torch.unique(latent.reshape(len(frames), -1), dim=0)),
                       sample_ids=contract["primary_sample_ids"], forward_route="continuous_pre_vq", vq_metrics="N/A",
                       shuffled_input_indices=np.roll(np.arange(len(frames)), 1).tolist(), shuffled_input_path_verified=True)
        family_of = {e["episode_id"]: e["family_id"] for e in metadata["episodes"]}
        families = {}
        for family in contract["validation_families"]:
            subset = [i for i, (ep, _, _) in enumerate(selected) if family_of[ep.episode_id] == family]
            item = _object_metrics(actual[subset], predicted[subset], {k: v[subset] for k, v in masks.items()})
            item["unique_latent_frames"] = len(torch.unique(latent[subset].reshape(len(subset), -1), dim=0))
            item["sample_ids"] = [contract["primary_sample_ids"][i] for i in subset]
            item["descriptive_concerns"] = [key for key, flag in {
                "constant_reconstruction": item["unique_reconstructed_frames"] <= 1,
                "constant_latent": item["unique_latent_frames"] <= 1,
                "zero_ball_signal": item["ball_signal_recovery"] <= 0,
                "no_matched_ball_advantage": item["ball_signal_matched_minus_shuffled"] <= 0}.items() if flag]
            families[family] = item
        if preview:
            rows = []
            for i, (ep, t, objects) in enumerate(selected):
                a, p = [(v[i].transpose(1, 2, 0) * 255).astype(np.uint8) for v in (actual, predicted)]
                x0, y0, x1, y1 = objects["ball"]
                x, y = int((x0 + x1) * .2), int((y0 + y1) * 64 / 420)
                tiles = [a, p, a[max(0, y-4):y+5, max(0, x-4):x+5], p[max(0, y-4):y+5, max(0, x-4):x+5]]
                row = np.concatenate([cv2.resize(v, (128, 128), interpolation=cv2.INTER_NEAREST) for v in tiles], axis=1)
                label = np.zeros((22, 512, 3), dtype=np.uint8)
                cv2.putText(label, f"{ep.episode_id} t={t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
                rows.append(np.concatenate((label, row)))
            Path(preview).parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(preview), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR)):
                raise OSError("C1 preview write failed")
        return metrics, {"families": families, "optional_secondary_audit": "NOT_RUN_OPTIONAL", "primary_frames": 24}
    finally:
        restore_rng(random_before)


def decision(initial, final, completed, valid_gradients, encoder_changed, decoder_changed, family):
    checks = {"completed_768": completed == 768, "finite_positive_gradients": bool(valid_gradients),
              "encoder_and_decoder_updated": bool(encoder_changed and decoder_changed),
              "global_mae_improved": final["global_mae"] < initial["global_mae"],
              "ball_beats_background_by_10pct": final["ball_mae"] < .9 * final["ball_background_baseline_mae"],
              "ball_signal_recovery_at_least_25pct": final["ball_signal_recovery"] >= .25,
              "ball_signal_depends_on_matching_input": final["ball_signal_matched_minus_shuffled"] >= .1,
              "input_dependent_latents_and_reconstructions": final["unique_latent_frames"] > 1 and final["unique_reconstructed_frames"] > 1,
              "family_audit_no_constant_or_lost_ball": not any(x["descriptive_concerns"] for x in family["families"].values())}
    status = "INCOMPLETE" if completed < 768 else ("CONTINUOUS_CONTROL_PASS" if all(checks.values()) else "CONTINUOUS_CONTROL_FAIL")
    return {"status": status, "checks": checks, "vq_code_and_grid_criteria": "N/A", "discrete_gate_C": "FAIL",
            "main_training": "NO_GO", "recovery_eligible": False, "primary_endpoint_update": 768}

"""One fixed CUDA pilot, optionally two DDP ranks, with update-boundary snapshots."""

from datetime import datetime, timezone, timedelta
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from . import ROOT, UPSTREAM_SHA
from .checkpoint import (assert_equal, atomic_json, cpu_tree, load_snapshot, pack_dataset,
                         partition_sample, save_snapshot, sha256, unpack_dataset)
from .data import make_pong_env, tensor_batch
from .pilot import collect_pilot, make_model, parameter_hash, safe_run_path, transformer_optimizer


def source_identity():
    paths = sorted([*ROOT.glob("pollux/*.py"), ROOT / "configs/pilot.json",
                    ROOT / "scripts/run_pilot.py", ROOT / "scripts/verify_pilot_checkpoint.py",
                    ROOT / "requirements-pilot-runtime.txt"])
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"):
              __import__("hashlib").sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in paths}
    return {"upstream_sha": UPSTREAM_SHA, "project_sha256_lf": hashes}


def audit_optimizers(model, ae, tf):
    intended = {"autoencoder": list(model.encoder.parameters()) + list(model.decoder.parameters()),
                "transformer": list(model.transformer.parameters())}
    all_ids = []
    report = {}
    names = {id(p): name for name, p in model.named_parameters()}
    for name, optimizer in (("autoencoder", ae), ("transformer", tf)):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        ids = [id(p) for p in parameters]
        if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in intended[name] if p.requires_grad}:
            raise ValueError("Missing, duplicate, or unintended optimizer parameters")
        all_ids.extend(ids)
        report[name] = {"parameter_tensors": len(ids), "parameter_count": sum(p.numel() for p in parameters),
                        "groups": [{"weight_decay": g.get("weight_decay", 0),
                                    "names": [names[id(p)] for p in g["params"]]} for g in optimizer.param_groups]}
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Optimizer overlap or incomplete model coverage")
    report["complete_disjoint_unique_coverage"] = True
    return report


class PilotLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, component, batch):
        if component == "autoencoder":
            return self.model.autoencoder_loss(batch["observations"][:, 0])[0]
        return self.model.transformer_loss(batch)[0]


def runtime_sanity(config, device, model, dataset):
    """Actual CUDA kernels, ALE ROM, imports and one episode-safe CUDA window."""
    from .data import preprocess
    env = make_pong_env(frameskip=4, repeat_action_probability=0.0)
    try:
        raw, _ = env.reset(seed=config["seed"])
        successor, _, _, _, _ = env.step(1)
        assert raw.shape == successor.shape == (210, 160, 3) and env.action_space.n == 6
        assert preprocess(raw).shape == (3, 64, 64)
        meanings = env.unwrapped.get_action_meanings()
    finally:
        env.close()
    kernel = torch.ones((8, 8), device=device) @ torch.ones((8, 8), device=device)
    assert torch.equal(kernel, torch.full_like(kernel, 8))
    sample = dataset.sample(20, 2, np.random.default_rng(config["seed"]))
    batch = tensor_batch(sample, device)
    model.eval()
    before = cpu_tree(model.state_dict())
    with torch.no_grad():
        ae, _ = model.autoencoder_loss(batch["observations"][:, 0])
        tf, _ = model.transformer_loss(batch)
    torch.cuda.synchronize(device)
    assert torch.isfinite(ae) and torch.isfinite(tf)
    assert_equal(before, cpu_tree(model.state_dict()))
    assert batch["observations"].shape == (2, 21, 3, 64, 64)
    modules = {}
    for name in ("torch", "numpy", "cv2", "gymnasium", "ale_py", "pollux.data", "pollux.model",
                 "simulusion.vision.iris_encoder", "simulusion.models.iris_transformer"):
        module = importlib.import_module(name)
        modules[name] = {"file": str(module.__file__), "version": str(getattr(module, "__version__", "unspecified"))}
    roms = list(Path(importlib.import_module("ale_py").__file__).parent.rglob("pong.bin"))
    prop = torch.cuda.get_device_properties(device)
    assert "T4" in prop.name
    return {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "rank": device.index,
            "python": __import__("sys").version, "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
            "device_count": torch.cuda.device_count(), "device_name": prop.name,
            "capability": list(torch.cuda.get_device_capability(device)), "vram_total_bytes": prop.total_memory,
            "vram_free_bytes": torch.cuda.mem_get_info(device)[0], "disk_free_bytes": shutil.disk_usage(ROOT).free,
            "modules": modules, "rom_sha256": [sha256(p) for p in roms], "action_meanings": meanings,
            "observation_shape": list(raw.shape), "cuda_batch_shape": list(batch["observations"].shape),
            "episode_ids": sample["episode_ids"], "starts": sample["starts"],
            "finite_cuda_forward": True, "eval_parameters_and_buffers_unchanged": True,
            "cpu_fallback": False, "precision": "FP32", "rom_distributed_in_artifacts": False}


def execute(config, run_dir, device="cuda:0", *, resume=False, stop_after=None):
    started = time.perf_counter()
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory; silent CPU training fallback is forbidden")
    import resource  # Linux target only; keep CPU review imports portable on Windows.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world not in (1, 2) or (world == 2 and torch.cuda.device_count() != 2):
        raise ValueError("Pilot supports one GPU or exactly two local CUDA DDP ranks")
    device = torch.device(f"cuda:{rank}" if world == 2 else device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=180), device_id=device)
    run_dir = safe_run_path(run_dir)
    identity = source_identity()
    for key in ("autoencoder_batch_size", "transformer_batch_size"):
        if config[key] % world or config[key] < world:
            raise ValueError("Preserved global batch must divide across both GPUs")
    payload = None
    if resume:
        payload, entry = load_snapshot(run_dir)
        if payload["config"] != config or payload["source_identity"] != identity or payload["world_size"] != world:
            raise ValueError("Resume requires identical code, config and rank count")
        if payload["run_id"] != run_dir.name:
            raise ValueError("Resume run identity mismatch")
    elif rank == 0:
        run_dir.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    torch.manual_seed(config["seed"] + rank)
    random.seed(config["seed"] + rank)
    rng = np.random.default_rng(config["seed"])
    collection_start = time.perf_counter()
    if payload is not None:
        dataset, protocol = unpack_dataset(payload["dataset"]), payload["protocol"]
    else:
        shared = [None]
        if rank == 0:
            data, protocol = collect_pilot(config, run_dir.name)
            shared[0] = {"dataset": pack_dataset(data), "protocol": protocol}
        if world > 1:
            dist.broadcast_object_list(shared, src=0, device=device)
        dataset, protocol = unpack_dataset(shared[0]["dataset"]), shared[0]["protocol"]
    collection_seconds = time.perf_counter() - collection_start
    model_start = time.perf_counter()
    model = make_model(config, device)
    assert sum(p.numel() for p in model.parameters()) == 222684
    ae_params = list(model.encoder.parameters()) + list(model.decoder.parameters())
    tf_params = list(model.transformer.parameters())
    ae = torch.optim.Adam(ae_params, lr=config["learning_rate"])
    tf = transformer_optimizer(model, config["learning_rate"])
    audit = audit_optimizers(model, ae, tf)
    model_optimizer_initialization_seconds = time.perf_counter() - model_start
    if payload:
        model.load_state_dict(payload["model"])
        ae.load_state_dict(payload["autoencoder_optimizer"])
        tf.load_state_dict(payload["transformer_optimizer"])
        assert_equal(payload["model"], cpu_tree(model.state_dict()))
        assert_equal(payload["autoencoder_optimizer"], cpu_tree(ae.state_dict()))
        assert_equal(payload["transformer_optimizer"], cpu_tree(tf.state_dict()))
    sanity = runtime_sanity(config, device, model, dataset)
    atomic_json(run_dir / f"runtime_rank{rank}{'_resumed' if resume else ''}.json", sanity)
    loss_module = PilotLoss(model)
    trainer = DistributedDataParallel(loss_module, device_ids=[device.index], find_unused_parameters=True) if world > 1 else loss_module
    progress = dict(payload["progress"]) if payload else {"autoencoder": 0, "transformer": 0}
    metrics = list(payload["metrics"]) if payload else []
    initial = payload["initial_parameter_sha256"] if payload else {
        "autoencoder": parameter_hash(ae_params), "transformer": parameter_hash(tf_params)}
    elapsed_prior = payload["elapsed_training_process_seconds"] if payload else 0
    if payload:
        state = payload["rank_states"][rank]
        rng.bit_generator.state = state["sampler_rng"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_cpu_rng"])
        torch.cuda.set_rng_state(state["torch_cuda_rng"], device)
        assert_equal(state["torch_cpu_rng"], torch.get_rng_state())
        assert_equal(state["torch_cuda_rng"], torch.cuda.get_rng_state(device))
        atomic_json(run_dir / f"resume_rank{rank}.json", {"checkpoint": entry, "progress_restored": progress,
                    "model_optimizer_tensor_values_equal": True, "rng_restored": True,
                    "fixed_replay_restored": True, "fresh_emulator_episode_if_collecting_again": True})
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for component, target, optimizer, parameters in (
            ("autoencoder", config["autoencoder_updates"], ae, ae_params),
            ("transformer", config["transformer_updates"], tf, tf_params)):
            while progress[component] < target:
                if elapsed_prior + time.perf_counter() - started > config["max_wall_seconds"] - 60:
                    raise TimeoutError("Save/retrieval margin reached between updates")
                trainer.train()
                # FP32 gradient VQ still trains; suppress data-dependent forward writes on both ranks.
                # This pilot-only mode avoids independently revived, divergent DDP codebooks.
                model.encoder.quantizer.eval()
                model.zero_grad(set_to_none=True)
                length = 1 if component == "autoencoder" else config["model"]["context_transitions"]
                size = config[component + "_batch_size"]
                global_sample = dataset.sample(length, size, rng)
                local = partition_sample(global_sample, rank, world)
                batch = tensor_batch(local, device)
                before_forward = cpu_tree(model.state_dict())
                torch.cuda.synchronize(device)
                mark = time.perf_counter()
                loss = trainer(component, batch)
                assert_equal(before_forward, cpu_tree(model.state_dict()))
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite pilot loss")
                loss.backward()
                gradients = [p.grad for p in parameters if p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                    raise RuntimeError("Missing or nonfinite gradients")
                norm = torch.nn.utils.clip_grad_norm_(parameters, 10.0, error_if_nonfinite=True)
                if norm <= 0:
                    raise RuntimeError("Zero aggregate gradient")
                before_step = [p.detach().clone() for p in parameters]
                optimizer.step()
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - mark
                changed = sum(not torch.equal(a, b) for a, b in zip(before_step, parameters))
                max_delta = max(float((a - b).abs().max()) for a, b in zip(before_step, parameters))
                if not changed or max_delta <= 0:
                    raise RuntimeError("Optimizer did not change intended parameters")
                if component == "transformer":
                    for key, value in model.state_dict().items():
                        if key.startswith(("encoder.", "decoder.")):
                            assert_equal(before_forward[key], value.detach().cpu())
                progress[component] += 1
                row = {"rank": rank, "device": str(device), "component": component, "update": progress[component],
                       "global_batch_size": size, "local_batch_size": size // world,
                       "episode_ids": local["episode_ids"], "starts": local["starts"],
                       "loss": float(loss.detach()), "grad_norm_before_clip": float(norm),
                       "finite_gradients": True, "gradient_parameter_tensors": len(gradients),
                       "optimizer_changed_parameter_tensors": changed, "optimizer_max_abs_delta": max_delta,
                       "forward_parameters_and_buffers_unchanged": True,
                       "tf_did_not_change_ae": component == "transformer",
                       "synchronized_forward_backward_step_seconds": seconds,
                       "model_parameter_sha256": parameter_hash(model.parameters())}
                rows = [None] * world
                if world > 1:
                    dist.all_gather_object(rows, row)
                else:
                    rows = [row]
                if len({item["model_parameter_sha256"] for item in rows}) != 1:
                    raise RuntimeError("DDP model replicas diverged")
                metrics.append({"component": component, "update": progress[component], "ranks": rows})
                state = {"sampler_rng": rng.bit_generator.state, "python_rng": random.getstate(),
                         "torch_cpu_rng": torch.get_rng_state(), "torch_cuda_rng": torch.cuda.get_rng_state(device)}
                states = [None] * world
                if world > 1:
                    dist.all_gather_object(states, state)
                else:
                    states = [state]
                snapshot_start = time.perf_counter()
                if rank == 0:
                    snapshot = {"format_version": 1, "run_id": run_dir.name, "world_size": world,
                                "model": model.state_dict(), "autoencoder_optimizer": ae.state_dict(),
                                "transformer_optimizer": tf.state_dict(), "config": config,
                                "progress": dict(progress), "source_identity": identity,
                                "initial_parameter_sha256": initial, "rank_states": states,
                                "dataset": pack_dataset(dataset), "protocol": protocol, "metrics": metrics,
                                "elapsed_training_process_seconds": elapsed_prior + time.perf_counter() - started,
                                "quantizer_policy": "gradient codebook; revival/usage writes disabled for pilot only",
                                "restart_policy": "same fixed replay and per-rank RNG; no live emulator continuation"}
                    entry = save_snapshot(run_dir, snapshot)
                    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(item) + "\n" for item in metrics), encoding="utf-8")
                    print(json.dumps({"saved": entry["file"], "progress": progress}), flush=True)
                if world > 1:
                    dist.barrier()
                with (run_dir / f"checkpoint_timings_rank{rank}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"progress": progress, "seconds": time.perf_counter() - snapshot_start}) + "\n")
                if stop_after is not None and sum(progress.values()) == stop_after:
                    atomic_json(run_dir / f"paused_rank{rank}.json", {
                        "progress": progress, "controlled_stop": True,
                        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device),
                        "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device),
                        "elapsed_process_seconds": time.perf_counter() - started,
                        "collection_seconds": collection_seconds,
                        "model_optimizer_initialization_seconds": model_optimizer_initialization_seconds})
                    return {"controlled_stop": True, "progress": progress}
        steps = {name: sorted({int(s["step"].item()) for s in opt.state.values()})
                 for name, opt in (("autoencoder", ae), ("transformer", tf))}
        assert steps == {"autoencoder": [2], "transformer": [2]}
        after = {"autoencoder": parameter_hash(ae_params), "transformer": parameter_hash(tf_params)}
        report = {"run_id": run_dir.name, "world_size": world, "rank": rank,
                  "source_identity": identity, "config": config, "protocol": protocol,
                  "model_training_performed": True, "quality_claim": False,
                  "progress": progress, "optimizer_steps": steps, "actor_critic_updates": 0,
                  "initial_parameter_sha256": initial, "final_parameter_sha256": after,
                  "both_components_changed": all(initial[k] != after[k] for k in initial),
                  "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device),
                  "peak_host_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  "disk_free_bytes": shutil.disk_usage(ROOT).free, "collection_seconds_this_process": collection_seconds,
                  "model_optimizer_initialization_seconds": model_optimizer_initialization_seconds,
                  "elapsed_training_process_seconds": elapsed_prior + time.perf_counter() - started,
                  "optimizer_audit": audit, "resume_exercised": resume,
                  "quantizer_policy": "gradient VQ, forward revival disabled during this pilot",
                  "gpu_usage_evidence": "each rank's local batch, finite backward, optimizer delta and equal replica hash",
                  "utilization_or_speedup_claim": False}
        atomic_json(run_dir / f"training_rank{rank}.json", report)
        return report
    except Exception as error:
        atomic_json(run_dir / f"failure_rank{rank}.json", {"error_type": type(error).__name__, "progress": progress})
        raise
    finally:
        if world > 1:
            dist.destroy_process_group()

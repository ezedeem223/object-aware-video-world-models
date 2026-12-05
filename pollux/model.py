"""Reuse upstream tokenizer/Transformer components without constructing a policy."""

import contextlib
import math
import torch
from torch import nn
from torch.nn import functional as F

from . import use_upstream

use_upstream()
from simulusion.vision.iris_encoder import IRISEncoder
from simulusion.vision.iris_decoder import IRISDecoder
from simulusion.models.iris_transformer import IRISTransformer


class VideoWorldModel(nn.Module):
    def __init__(self, config: dict, action_size: int):
        super().__init__()
        self.config = dict(config)
        self.action_size = action_size
        self.context_transitions = int(config["context_transitions"])
        self.tokens_per_frame = 16
        self.encoder = IRISEncoder(
            vocab_size=config["vocab_size"], embedding_dim=config["token_embedding_dim"],
            base_channels=config["encoder_channels"], num_residual_blocks=config["residual_blocks"],
            tokens_per_frame=16, num_layers=4, frame_shape=(3, 64, 64), quantizer="gradient")
        self.decoder = IRISDecoder(
            vocab_size=config["vocab_size"], embedding_dim=config["token_embedding_dim"],
            base_channels=config["encoder_channels"], num_residual_blocks=config["residual_blocks"],
            frame_shape=(3, 64, 64))
        self.transformer = IRISTransformer(
            vocab_size=config["vocab_size"], tokens_per_frame=16, action_size=action_size,
            embed_dim=config["transformer_embed_dim"], num_layers=config["transformer_layers"],
            num_heads=config["transformer_heads"], dropout=config["dropout"], reward_classes=3)
        capacity = 16 + self.context_transitions * 17
        if self.context_transitions < 1 or capacity > self.transformer.max_seq_len:
            raise ValueError("Context exceeds upstream positional capacity")

    @property
    def device(self):
        return next(self.parameters()).device

    @contextlib.contextmanager
    def evaluating(self):
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            yield
        finally:
            for module, mode in modes:
                module.training = mode

    def encode(self, frames):
        with torch.no_grad():
            modes = [(module, module.training) for module in self.encoder.modules()]
            self.encoder.eval()
            try:
                _, indices, _ = self.encoder(frames)
            finally:
                for module, mode in modes:
                    module.training = mode
        return indices.reshape(frames.shape[0], 16)

    def decode(self, tokens):
        grid = tokens.reshape(tokens.shape[0], 4, 4)
        return self.decoder(self.encoder.quantizer.decode_indices(grid)).clamp(0, 1)

    def autoencoder_loss(self, frames):
        z, _, vq = self.encoder(frames)
        recon = self.decoder(z)
        reconstruction = F.l1_loss(recon, frames)
        return reconstruction + vq["vq_loss"], {"reconstruction": reconstruction, **vq}

    def transformer_loss(self, batch):
        frames, actions = batch["observations"], batch["actions"]
        b, length = actions.shape
        if length > self.context_transitions:
            raise ValueError("Training batch exceeds configured context")
        tokens = self.encode(frames.reshape(b * (length + 1), 3, 64, 64)).reshape(b, length + 1, 16)
        logits, rewards, terms = self.transformer(tokens, actions)
        token_loss = F.cross_entropy(logits.reshape(-1, self.config["vocab_size"]), tokens[:, 1:].reshape(-1))
        reward_loss = F.cross_entropy(rewards.reshape(-1, 3), (batch["rewards"].sign().long() + 1).reshape(-1))
        term_loss = F.cross_entropy(terms.reshape(-1, 2), batch["terminated"].reshape(-1))
        return token_loss + reward_loss + term_loss, {
            "token_loss": token_loss, "reward_loss": reward_loss, "termination_loss": term_loss,
            "tokens_shape": list(tokens.shape), "logits_shape": list(logits.shape)}

    def rollout(self, initial_obs, action_ids, seed: int, horizon: int, *, sample=True, temperature=1.0,
                observed_history=None, observed_actions=None):
        """frames[:,0] is input; action_ids[:,t] produces frames[:,t+1].

        Keep at most the trained context's positions. Re-prime recent history
        before the next action would exceed that range, even if upstream supports
        more positional slots. No actor or agent.act() is instantiated or called.
        """
        if initial_obs.ndim != 4 or initial_obs.shape[1:] != (3, 64, 64):
            raise ValueError("initial_obs must have shape (B,3,64,64)")
        if not initial_obs.is_floating_point() or not torch.isfinite(initial_obs).all():
            raise ValueError("Observations must be finite floating point values")
        if initial_obs.min() < 0 or initial_obs.max() > 1:
            raise ValueError("Observations must be in [0,1]")
        if not isinstance(horizon, int) or horizon < 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Positive horizon and finite positive temperature required")
        actions = torch.as_tensor(action_ids, device=self.device)
        if actions.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("External action IDs must be integers")
        if actions.ndim == 1:
            actions = actions.unsqueeze(0).expand(initial_obs.shape[0], -1)
        if actions.shape != (initial_obs.shape[0], horizon):
            raise ValueError("Action length must equal horizon for every batch item")
        if (actions < 0).any() or (actions >= self.action_size).any():
            raise ValueError("Action ID outside the configured action space")
        actions = actions.long()
        initial_obs = initial_obs.to(self.device)
        if observed_history is None:
            if observed_actions is not None:
                raise ValueError("Observed actions require observed history")
            observed_history = initial_obs[:, None]
        else:
            observed_history = torch.as_tensor(observed_history, device=self.device)
            if (observed_history.ndim != 5 or observed_history.shape[0] != initial_obs.shape[0]
                    or observed_history.shape[2:] != (3, 64, 64)
                    or not 1 <= observed_history.shape[1] <= self.context_transitions + 1
                    or not observed_history.is_floating_point() or not torch.isfinite(observed_history).all()
                    or observed_history.min() < 0 or observed_history.max() > 1
                    or not torch.equal(observed_history[:, -1], initial_obs)):
                raise ValueError("History must be finite observed frames ending at initial_obs within trained context")
        observed_count = observed_history.shape[1]
        if observed_actions is None:
            if observed_count != 1:
                raise ValueError("Supply observed actions between history frames")
            past_actions = torch.empty((initial_obs.shape[0], 0), dtype=torch.long, device=self.device)
        else:
            past_actions = torch.as_tensor(observed_actions, device=self.device)
            if past_actions.ndim == 1:
                past_actions = past_actions[None].expand(initial_obs.shape[0], -1)
            if (past_actions.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
                    or past_actions.shape != (initial_obs.shape[0], observed_count - 1)
                    or (past_actions < 0).any() or (past_actions >= self.action_size).any()):
                raise ValueError("Observed actions must be the valid integer actions between history frames")
            past_actions = past_actions.long()
        devices = list(range(torch.cuda.device_count())) if self.device.type == "cuda" else []
        with self.evaluating(), torch.inference_mode(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            observed_tokens = self.encode(observed_history.reshape(-1, 3, 64, 64)).reshape(initial_obs.shape[0], observed_count, 16)
            current = observed_tokens[:, -1]
            outputs = [initial_obs.clone()]
            output_tokens = [current]
            history = list(observed_tokens.unbind(dim=1))
            history_actions = list(past_actions.unbind(dim=1))
            max_tokens = 16 + 17 * self.context_transitions
            cache = self.transformer.init_cache(initial_obs.shape[0], self.device, max_len=max_tokens)
            pos = self.transformer.prime_cache(observed_tokens, past_actions if observed_count > 1 else None, cache, start_pos=0)
            reprimes = 0
            largest_pos = pos
            for t in range(horizon):
                if pos + 17 > max_tokens:
                    history = history[-self.context_transitions:]
                    keep = len(history) - 1
                    history_actions = history_actions[-keep:] if keep else []
                    cache.reset()
                    pos = self.transformer.prime_cache(
                        torch.stack(history, dim=1),
                        torch.stack(history_actions, dim=1) if history_actions else None,
                        cache, start_pos=0)
                    reprimes += 1
                action = actions[:, t]
                _, current, _, pos = self.transformer.generate_frame_cached(
                    action, cache, start_pos=pos, sample=sample, temperature=temperature)
                largest_pos = max(largest_pos, pos)
                outputs.append(self.decode(current))
                output_tokens.append(current)
                history.append(current)
                history_actions.append(action)
            return {"frames": torch.stack(outputs, dim=1),
                    "tokens": torch.stack(output_tokens, dim=1), "actions": actions.clone(),
                    "context_transitions": self.context_transitions,
                    "cache_capacity_tokens": max_tokens, "largest_position": largest_pos,
                    "reprime_count": reprimes, "external_actions": True,
                    "observed_history_frames": observed_count,
                    "observed_history_actions": past_actions.clone()}

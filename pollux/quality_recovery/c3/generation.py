"""The single C3 step/reset API: no future tape or target-bearing batch.

The driver owns the action tape. This object accepts only the next supplied
action. It reuses the native 20-block production model and generated-only
rollover policy without changing its weights, positional conventions or mask.
"""
import hashlib
import time


class Session:
    def __init__(self, model, codec, observed_ids, historical_actions, *, meter,
                 cached=True, reference_steps=()):
        import torch
        if model.training or codec.training or torch.is_grad_enabled():
            raise ValueError('Session construction inside eval/no_grad')
        if observed_ids.shape != (1, 5, 64) or historical_actions.shape != (1, 4):
            raise ValueError('Only five observed grids and four historical actions')
        if observed_ids.dtype != torch.int64 or historical_actions.dtype != torch.int64:
            raise ValueError('Ordinary int64 production IDs/actions')
        if bool((observed_ids < 0).any() | (observed_ids > 511).any()):
            raise ValueError('Observed FSQ ID range')
        if bool((historical_actions < 0).any() | (historical_actions > 5).any()):
            raise ValueError('Historical native action range')
        self.model, self.codec, self.meter = model, codec, meter
        self.observed = observed_ids.detach().clone()
        self.history = historical_actions.detach().clone()
        self.cached = cached
        self.reference_steps = frozenset(reference_steps)
        self.reset()

    def reset(self):
        import torch
        self.frames = list(self.observed.unbind(1))
        self.used_actions = list(self.history.unbind(1))
        self.generated = []
        self.cache = self.model.new_cache(1) if self.cached else None
        self.step_index = 0
        self.reprime_count = 0
        self.trace = []
        self.sampling_state = None  # Registered greedy path consumes no RNG.
        self.primed = False
        self.last_reference = None
        self.prefix_sha = hashlib.sha256(self.observed.cpu().numpy().tobytes() +
            self.history.cpu().numpy().tobytes()).hexdigest()
        if torch.is_grad_enabled():
            raise ValueError('Reset must not create a model graph')

    def _synchronize(self):
        import torch
        device = self.observed.device
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def step(self, action, *, decode=True):
        import torch
        if self.model.training or self.codec.training or torch.is_grad_enabled():
            raise ValueError('Production generation is eval/no_grad')
        if type(action) is not int or not 0 <= action < 6 or self.step_index >= 32:
            raise ValueError('One native action per step, bounded H32 request')
        self.meter.reserve('generated_steps')
        self._synchronize()
        started = time.perf_counter()
        forwards = 0
        prime_seconds=0.
        reprime_seconds=0.
        if not self.primed:
            if self.cached:
                self.model(torch.stack(self.frames[:4], 1), self.history, cache=self.cache)
                self._synchronize()
                prime_seconds=time.perf_counter()-started
                forwards += 1
            self.primed = True
        current = torch.tensor([[action]], dtype=torch.int64, device=self.observed.device)
        reprime = len(self.frames) > 20
        if reprime:
            self.frames = list(self.generated[-20:])
            self.used_actions = self.used_actions[-(len(self.frames)-1):]
            self.reprime_count += 1
            if self.cached:
                reprime_tick=time.perf_counter()
                self.cache = self.model.new_cache(1)
                self.model(torch.stack(self.frames[:-1], 1),
                    torch.stack(self.used_actions, 1), cache=self.cache)
                forwards += 1
                self._synchronize()
                reprime_seconds=time.perf_counter()-reprime_tick
        # The context and action passed here contain only observed/generated
        # history and this call's one action; no scorer or teacher object exists.
        if self.cached:
            result = self.model(self.frames[-1][:, None], current, cache=self.cache)
        else:
            result = self.model(torch.stack(self.frames, 1),
                torch.cat([torch.stack(self.used_actions, 1), current], 1))
        forwards += 1
        logits, reward, end = (value[:, -1] for value in result)
        if not all(bool(torch.isfinite(value).all()) for value in result):
            raise FloatingPointError('Finite complete generated readouts')
        ids = logits.argmax(-1)
        top2 = logits.topk(2, dim=-1).values
        gap = (top2[..., 0] - top2[..., 1]).min().item()
        h = self.step_index + 1
        self.last_reference = None
        if h in self.reference_steps:
            # An expressly counted independent uncached forward on exactly the
            # retained context, not a second rollout or unbounded old history.
            reference = self.model(torch.stack(self.frames, 1),
                torch.cat([torch.stack(self.used_actions, 1), current], 1))
            self.meter.reserve('uncached_reference_comparisons')
            residuals = [float((x-y[:, -1]).abs().max()) for x, y in zip((logits,reward,end), reference)]
            checks = [bool(torch.allclose(x, y[:, -1], atol=1e-5, rtol=1e-4))
                for x, y in zip((logits,reward,end), reference)]
            exact_ids = bool(torch.equal(ids, reference[0][:, -1].argmax(-1)))
            self.last_reference = dict(h=h, max_abs=residuals, atol=1e-5,
                rtol=1e-4, exact_greedy_IDs=exact_ids, minimum_logit_gap=gap,
                retained_context_frames=len(self.frames))
            if not all(checks) or not exact_ids:
                raise ValueError('Native cached/uncached production parity failed')
        rgb = self.codec.decode(ids) if decode else None
        self._synchronize()
        elapsed = time.perf_counter() - started
        occupancy = self.cache.length if self.cached else 65*len(self.frames)
        kv_bytes = sum(x.numel()*x.element_size() for x in self.cache.keys+self.cache.values) if self.cached else 0
        row = dict(h=h, action=action, native_action_index=h+3,
            generated_observation_index=h+4, context_frames=len(self.frames),
            cache_positions=occupancy, cache_capacity_payload_bytes=kv_bytes,
            reprime=reprime, reprime_count=self.reprime_count,
            actual_generation_forwards=forwards, measured_action_to_decoded_seconds=elapsed,
            initial_history_prime_seconds=prime_seconds,generated_history_reprime_seconds=reprime_seconds,
            active_KV_payload_bytes=kv_bytes*occupancy//1300,
            minimum_logit_gap=gap, observed_prefix_sha=self.prefix_sha,
            source_future_used=False, generated_RGB_reencoded=False,
            input_provenance=['OBSERVED_PREFIX' if h <= 16 and i < 5 else 'GENERATED'
                for i in range(len(self.frames))],
            parity=self.last_reference)
        self.generated.append(ids)
        self.frames.append(ids)
        self.used_actions.append(current[:, 0])
        self.step_index = h
        self.trace.append(row)
        self.meter.check()
        return dict(tokens=ids, frame=rgb, reward_logits=reward,
            end_logits=end, trace=row)


def drive_tape(session, actions):
    """Driver boundary: the session itself never receives the future tape."""
    if len(actions) != 32:
        raise ValueError('One registered H32 action tape')
    return [session.step(int(action)) for action in actions]

"""Episode-structured data: true successors, explicit boundaries, no ring buffer."""

from dataclasses import dataclass
import numpy as np
import torch

ALE_SETTINGS = dict(obs_type="rgb", frameskip=4, repeat_action_probability=0.0,
                    full_action_space=False, max_episode_steps=27000)


def make_pong_env(**overrides):
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    return gym.make("ALE/Pong-v5", **{**ALE_SETTINGS, **overrides})


def preprocess(raw: np.ndarray, *, interpolation="linear") -> np.ndarray:
    """Match IRISTrainer's RGB OpenCV INTER_LINEAR resize, CHW uint8 output."""
    import cv2
    raw = np.asarray(raw)
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3:
        raise ValueError("Expected an HWC uint8 RGB observation")
    if interpolation not in ("linear", "area"):
        raise ValueError("Supported interpolation is linear or area")
    mode = cv2.INTER_LINEAR if interpolation == "linear" else cv2.INTER_AREA
    return np.ascontiguousarray(cv2.resize(raw, (64, 64), interpolation=mode).transpose(2, 0, 1))


@dataclass(frozen=True)
class Episode:
    episode_id: str
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    end_reason: str
    reset_seed: int

    def __post_init__(self):
        fields = {k: np.asarray(getattr(self, k)).copy()
                  for k in ("observations", "actions", "rewards", "terminated", "truncated")}
        n = len(fields["actions"])
        obs = fields["observations"]
        if n < 1 or obs.ndim != 4 or len(obs) != n + 1 or obs.dtype != np.uint8:
            raise ValueError("An episode needs N actions and N+1 initialized CHW uint8 observations")
        if fields["actions"].shape != (n,) or fields["actions"].dtype.kind not in "iu":
            raise ValueError("Actions must be a one-dimensional integer array")
        for key in ("rewards", "terminated", "truncated"):
            if fields[key].shape != (n,):
                raise ValueError("Transition metadata length must equal the action count")
        if not np.isfinite(fields["rewards"]).all():
            raise ValueError("Non-finite rewards")
        for key in ("terminated", "truncated"):
            if fields[key].dtype != np.bool_:
                raise ValueError("Boundary flags must be boolean")
        if (fields["terminated"][:-1] | fields["truncated"][:-1]).any():
            raise ValueError("An episode cannot contain an internal reset boundary")
        if not self.episode_id or not self.end_reason:
            raise ValueError("Episode identity and closure reason are required")
        for key, value in fields.items():
            value.setflags(write=False)
            object.__setattr__(self, key, value)


class NoValidSequence(ValueError):
    pass


class EpisodeDataset:
    def __init__(self, episodes):
        self.episodes = tuple(episodes)
        ids = [ep.episode_id for ep in self.episodes]
        if len(set(ids)) != len(ids):
            raise ValueError("Episode IDs must be unique, including across restarts")

    def windows(self, length: int):
        if not isinstance(length, int) or length < 1:
            raise ValueError("Sequence length must be positive")
        return [(i, start) for i, ep in enumerate(self.episodes)
                for start in range(len(ep.actions) - length + 1)]

    def sample(self, length: int, batch_size: int, rng: np.random.Generator) -> dict:
        windows = self.windows(length)
        if not windows:
            raise NoValidSequence(f"No within-episode sequence of {length} transitions")
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        selected = [windows[int(i)] for i in rng.integers(len(windows), size=batch_size)]
        result = {}
        for key in ("observations", "actions", "rewards", "terminated", "truncated"):
            extra = 1 if key == "observations" else 0
            result[key] = np.stack([getattr(self.episodes[i], key)[s:s + length + extra]
                                    for i, s in selected])
        result["episode_ids"] = [self.episodes[i].episode_id for i, _ in selected]
        result["starts"] = [s for _, s in selected]
        return result


def tensor_batch(batch: dict, device="cpu") -> dict:
    return {
        "observations": torch.as_tensor(batch["observations"], device=device).float().div(255),
        "actions": torch.as_tensor(batch["actions"], device=device).long(),
        "rewards": torch.as_tensor(batch["rewards"], device=device).float(),
        "terminated": torch.as_tensor(batch["terminated"], device=device).long(),
        "truncated": torch.as_tensor(batch["truncated"], device=device).bool(),
    }


def collect(env, max_steps: int, seed: int, *, collection_id: str, action_ids=None, action_policy=None):
    """Collect from a non-autoresetting Gymnasium env; never infer next_obs by adjacency.

    Each call starts a fresh, explicitly identified collection. A budget cut closes
    an episode fragment without inventing a termination or a truncation target.
    """
    if max_steps < 1 or not collection_id:
        raise ValueError("A positive collection budget and unique collection ID are required")
    if action_ids is not None and action_policy is not None:
        raise ValueError("Use explicit actions or one collection policy, not both")
    if action_ids is not None:
        action_ids = np.asarray(action_ids)
        if action_ids.shape != (max_steps,) or action_ids.dtype.kind not in "iu":
            raise ValueError("Provide exactly max_steps integer action IDs")
        if ((action_ids < 0) | (action_ids >= env.action_space.n)).any():
            raise ValueError("Action outside the environment's action space")
    rng = np.random.default_rng(seed)
    episode_index = 0
    raw, _ = env.reset(seed=seed)
    obs = [preprocess(raw)]
    acts, rewards, terms, truncs = [], [], [], []
    episodes = []
    for step in range(max_steps):
        chosen = (action_policy(raw, step, rng) if action_policy is not None else
                  action_ids[step] if action_ids is not None else rng.integers(env.action_space.n))
        if not isinstance(chosen, (int, np.integer)) or not 0 <= chosen < env.action_space.n:
            raise ValueError("Collection policy must return a valid integer action")
        action = int(chosen)
        next_raw, reward, terminated, truncated, info = env.step(action)
        raw = next_raw
        if "final_observation" in info or "final_obs" in info:
            raise ValueError("Auto-reset wrappers are unsupported; supply a non-autoresetting environment")
        obs.append(preprocess(next_raw))  # preserve true successor BEFORE reset
        acts.append(action)
        rewards.append(float(reward))
        terms.append(bool(terminated))
        truncs.append(bool(truncated))
        cut = step == max_steps - 1
        if terminated or truncated or cut:
            reason = "terminated+truncated" if terminated and truncated else (
                "terminated" if terminated else "truncated" if truncated else "collection_cut")
            episodes.append(Episode(
                f"{collection_id}:{episode_index}", np.stack(obs), np.asarray(acts, dtype=np.int64),
                np.asarray(rewards, dtype=np.float32), np.asarray(terms, dtype=bool),
                np.asarray(truncs, dtype=bool), reason, seed + episode_index))
            if not cut:
                episode_index += 1
                raw, _ = env.reset(seed=seed + episode_index)
                obs = [preprocess(raw)]
                acts, rewards, terms, truncs = [], [], [], []
    metadata = {
        "collection_id": collection_id, "steps": max_steps, "initial_reset_seed": seed,
        "episode_reset_seeds": [ep.reset_seed for ep in episodes],
        "episode_ids": [ep.episode_id for ep in episodes],
        "episode_lengths": [len(ep.actions) for ep in episodes],
        "closure_reasons": [ep.end_reason for ep in episodes],
        "preprocessing": "RGB uint8 -> cv2.INTER_LINEAR 64x64 -> CHW uint8; /255 at model input",
        "action_meanings": env.unwrapped.get_action_meanings(),
        "action_counts": np.bincount(np.concatenate([ep.actions for ep in episodes]),
                                     minlength=env.action_space.n).tolist(),
    }
    return EpisodeDataset(episodes), metadata

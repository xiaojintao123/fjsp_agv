# src/agents/base_agent.py
# ============================================================
# Base classes & utilities for agents (OA, TS, MS, AS)
# PPO-friendly:
#   - act(obs, mask=None, deterministic=None) -> (action, logprob, value, info)
#   - evaluate_actions(obs, actions, mask=None) -> (logprob, entropy, value, extra)
#
# Supports both:
#   - Discrete Categorical (optional, legacy)
#   - Continuous Normal (used for TS/MS/AS paper-style PDR-weight agents)
# ============================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal


# -----------------------------
# Config
# -----------------------------

@dataclass
class AgentConfig:
    device: str = "cpu"
    seed: int = 0

    # PPO / actor-critic common params
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # action behavior
    deterministic_eval: bool = True


# -----------------------------
# Helpers
# -----------------------------

def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # safe even if no CUDA


def to_tensor(x, device=None, dtype=torch.float32):
    """
    Robust converter:
    - np.ndarray / list / tuple -> torch tensor
    - dict -> flatten each value then concat (sorted by key for determinism)
    """
    def _to_1d_np(v):
        if v is None:
            return np.zeros((0,), dtype=np.float32)
        # kalau ternyata masih dict bersarang, ini bug upstream
        if isinstance(v, dict):
            raise TypeError(f"Nested dict in obs is not supported. Got keys={list(v.keys())}")
        a = np.asarray(v, dtype=np.float32).reshape(-1)
        return a

    # NEW: handle dict obs
    if isinstance(x, dict):
        parts = []
        for k in sorted(x.keys()):
            parts.append(_to_1d_np(x[k]))
        x = np.concatenate(parts, axis=0) if len(parts) else np.zeros((0,), dtype=np.float32)

    else:
        x = np.asarray(x, dtype=np.float32)

    t = torch.as_tensor(x, dtype=dtype, device=device)
    return t


def masked_categorical_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Apply a 0/1 mask to logits: invalid positions get very negative logits.
    logits: [B, A]
    mask:   [B, A] (float/bool)
    """
    if mask.dtype != torch.float32:
        mask = mask.float()
    # invalid -> -1e9
    neg_inf = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
    return torch.where(mask > 0.5, logits, neg_inf)


# -----------------------------
# Base Agent
# -----------------------------

class BaseAgent(ABC):
    """
    Common interface for all agents.
    Works with PPO-like loop:
      - act(obs, mask) -> (action, logprob, value, extra)
      - evaluate_actions(obs, actions, mask) -> (logprob, entropy, value, extra)
    """

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        set_global_seed(cfg.seed)

        self.actor: Optional[nn.Module] = None
        self.critic: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None

    @abstractmethod
    def build_models(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def _distribution(
        self,
        obs_t: torch.Tensor,
        mask_t: Optional[torch.Tensor] = None
    ) -> Union[Categorical, Normal]:
        raise NotImplementedError

    @abstractmethod
    def value(self, obs: Any) -> torch.Tensor:
        raise NotImplementedError

    # -----------------------------
    # Main API
    # -----------------------------

    def _is_training(self) -> bool:
        if self.actor is None:
            return False
        return self.actor.training

    def act(
        self,
        obs: Any,
        mask: Optional[Any] = None,
        deterministic: Optional[bool] = None
    ) -> Tuple[Any, float, float, Dict[str, Any]]:
        """
        Sample or pick action from policy.
        Returns:
          action: python scalar/int/np.ndarray
          logprob: float
          value: float
          info: dict (e.g., entropy)
        """
        if deterministic is None:
            deterministic = self.cfg.deterministic_eval and (not self._is_training())

        obs_t = to_tensor(obs, device=self.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)  # [1, obs_dim]

        mask_t = None
        if mask is not None:
            mask_t = to_tensor(mask, device=self.device, dtype=torch.float32)
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)

        dist = self._distribution(obs_t, mask_t)
        v = self.value(obs_t)

        if isinstance(dist, Categorical):
            if deterministic:
                action_t = torch.argmax(dist.logits, dim=-1)
            else:
                action_t = dist.sample()
            logprob_t = dist.log_prob(action_t)
            entropy_t = dist.entropy()
            action = int(action_t.item())
        else:
            # Normal
            if deterministic:
                action_t = dist.mean
            else:
                action_t = dist.sample()
            logprob_t = dist.log_prob(action_t).sum(dim=-1)  # sum over action dims
            entropy_t = dist.entropy().sum(dim=-1)
            action = action_t.squeeze(0).detach().cpu().numpy()

        info = {
            "entropy": float(entropy_t.mean().item()),
        }
        return action, float(logprob_t.mean().item()), float(v.mean().item()), info

    def sample_action(
        self,
        obs: Any,
        mask: Optional[Any] = None,
        deterministic: Optional[bool] = None
    ):
        """
        Backward-compatible API.
        Mengikuti pola lama: return (action, logprob, entropy, value)
        """
        a, lp, v, info = self.act(obs, mask=mask, deterministic=deterministic)
        ent = float(info.get("entropy", 0.0)) if isinstance(info, dict) else 0.0
        return a, lp, ent, v


    def evaluate_actions(
        self,
        obs: Any,
        actions: Any,
        mask: Optional[Any] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Used in PPO update:
          given obs and actions, compute (logprob, entropy, value)
        """
        obs_t = to_tensor(obs, device=self.device)
        actions_t = to_tensor(actions, device=self.device)

        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)

        mask_t = None
        if mask is not None:
            mask_t = to_tensor(mask, device=self.device, dtype=torch.float32)
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)

        dist = self._distribution(obs_t, mask_t)
        v = self.value(obs_t)

        if isinstance(dist, Categorical):
            if actions_t.ndim > 1:
                actions_t = actions_t.squeeze(-1)
            logprob = dist.log_prob(actions_t)
            entropy = dist.entropy()
        else:
            if actions_t.ndim == 1:
                actions_t = actions_t.unsqueeze(0)
            logprob = dist.log_prob(actions_t).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)

        extra: Dict[str, Any] = {}
        return logprob, entropy, v.squeeze(-1), extra

    # -----------------------------
    # Mode / device / persistence
    # -----------------------------

    def train(self) -> None:
        if self.actor is not None:
            self.actor.train()
        if self.critic is not None:
            self.critic.train()

    def eval(self) -> None:
        if self.actor is not None:
            self.actor.eval()
        if self.critic is not None:
            self.critic.eval()

    def to(self, device: Union[str, torch.device]) -> None:
        self.device = torch.device(device)
        if self.actor is not None:
            self.actor.to(self.device)
        if self.critic is not None:
            self.critic.to(self.device)

    def save(self, path: str) -> None:
        payload = {
            "actor": self.actor.state_dict() if self.actor is not None else None,
            "critic": self.critic.state_dict() if self.critic is not None else None,
            "optimizer": self.optimizer.state_dict() if self.optimizer is not None else None,
            "cfg": self.cfg.__dict__,
        }
        torch.save(payload, path)

    def load(self, path: str, map_location: Optional[str] = None) -> None:
        ckpt = torch.load(path, map_location=map_location or self.device)
        if self.actor is not None and ckpt.get("actor") is not None:
            self.actor.load_state_dict(ckpt["actor"])
        if self.critic is not None and ckpt.get("critic") is not None:
            self.critic.load_state_dict(ckpt["critic"])
        if self.optimizer is not None and ckpt.get("optimizer") is not None:
            self.optimizer.load_state_dict(ckpt["optimizer"])

"""``bc_state``: an MLP on the teacher's full 25-d observation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from ila.policies.encoder import mlp


@dataclass(frozen=True)
class StateMLPConfig:
    """``bc_state`` architecture (``configs/train/bc_state.yaml`` key ``model``)."""

    obs_dim: int = 25
    hidden: tuple[int, ...] = (256, 256)
    out: int = 3
    activation: str = "tanh"

    def __post_init__(self) -> None:
        """Validate."""
        if self.activation != "tanh":
            raise ValueError(f"only a tanh output is implemented, got {self.activation!r}")
        if self.obs_dim < 1 or self.out < 1 or (self.hidden and min(self.hidden) < 1):
            raise ValueError("widths must be positive")

    @classmethod
    def from_mapping(cls, train_cfg: Mapping[str, Any], obs_dim: int) -> StateMLPConfig:
        """Build from a parsed ``configs/train/bc_state.yaml``."""
        if train_cfg.get("input_norm") != "train_mean_std":
            raise ValueError(f"unsupported input_norm {train_cfg.get('input_norm')!r}")
        model = train_cfg["model"]
        return cls(
            obs_dim=int(obs_dim),
            hidden=tuple(int(w) for w in model["hidden"]),
            out=int(model["out"]),
            activation=str(model["activation"]),
        )


class StateMLP(nn.Module):
    """``obs (25-d) -> action`` in ``[-1, 1]``, standardised by fixed buffers."""

    obs_mean: torch.Tensor
    obs_std: torch.Tensor

    def __init__(self, cfg: StateMLPConfig) -> None:
        """Build the MLP."""
        super().__init__()
        self.cfg = cfg
        self.mlp = mlp((cfg.obs_dim, *cfg.hidden, cfg.out), final_activation=False)
        self.register_buffer("obs_mean", torch.zeros(cfg.obs_dim))
        self.register_buffer("obs_std", torch.ones(cfg.obs_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict actions."""
        if obs.ndim != 2 or obs.shape[1] != self.cfg.obs_dim:
            raise ValueError(f"obs must be [B, {self.cfg.obs_dim}], got {tuple(obs.shape)}")
        x = (obs.to(torch.float32) - self.obs_mean) / self.obs_std
        return torch.tanh(self.mlp(x))


class StateMLPStudent:
    """``reset``/``act`` interface around a :class:`StateMLP`."""

    def __init__(self, net: StateMLP, device: torch.device | str = "cpu") -> None:
        """Wrap a network for closed-loop evaluation."""
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()

    def reset(self, seed: int, context: object | None = None) -> None:
        """Start an episode (the MLP keeps no state)."""
        del seed, context

    def act(self, obs: NDArray[Any]) -> NDArray[np.float32]:
        """Return the action for one observation."""
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        action: NDArray[np.float32] = self.act_batch(x)[0]
        return action

    def act_batch(self, obs: NDArray[Any]) -> NDArray[np.float32]:
        """Return actions for ``float[B, obs_dim]`` observations."""
        x = torch.from_numpy(np.array(obs, dtype=np.float32, order="C")).to(self.device)
        with torch.inference_mode():
            out = self.net(x)
        actions: NDArray[np.float32] = out.cpu().numpy().astype(np.float32)
        return actions

"""Behaviour-cloning vision student: shared encoder + MLP head."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from ila.policies.encoder import EncoderConfig, VisionEncoder, VisionStudentBase, mlp


@dataclass(frozen=True)
class BCHeadConfig:
    """BC head architecture (``configs/train/bc.yaml`` key ``head``)."""

    hidden: tuple[int, ...] = (256, 256)
    out: int = 3
    activation: str = "tanh"

    def __post_init__(self) -> None:
        """Validate."""
        if self.activation != "tanh":
            raise ValueError(f"only a tanh output is implemented, got {self.activation!r}")
        if self.out < 1 or (self.hidden and min(self.hidden) < 1):
            raise ValueError("widths must be positive")

    @classmethod
    def from_mapping(cls, train_cfg: Mapping[str, Any]) -> BCHeadConfig:
        """Build from a parsed ``configs/train/bc*.yaml``."""
        head = train_cfg["head"]
        return cls(
            hidden=tuple(int(w) for w in head["hidden"]),
            out=int(head["out"]),
            activation=str(head["activation"]),
        )


class BCNet(nn.Module):
    """``(images, proprio) -> action`` in ``[-1, 1]``."""

    def __init__(self, encoder_cfg: EncoderConfig, head_cfg: BCHeadConfig) -> None:
        """Build the encoder and head."""
        super().__init__()
        self.encoder = VisionEncoder(encoder_cfg)
        self.head = mlp(
            (encoder_cfg.feature_dim, *head_cfg.hidden, head_cfg.out), final_activation=False
        )

    def forward(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        crop_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Predict actions."""
        return torch.tanh(self.head(self.encoder(images, proprio, crop_generator)))


class BCStudent(VisionStudentBase):
    """A :class:`BCNet` as a closed-loop policy."""

    def __init__(self, net: BCNet, device: torch.device | str = "cpu") -> None:
        """Wrap a network for closed-loop evaluation."""
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.cfg = net.encoder.cfg

    def _reset_episode(self, seed: int) -> None:
        """BC keeps no per-episode state."""
        del seed

    def act_vision(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Return the action for one window."""
        images, prop = self._single_to_batch(image_stack, proprio)
        with torch.inference_mode():
            out = self.net(images, prop)
        action: NDArray[np.float32] = out[0].cpu().numpy().astype(np.float32)
        return action

    def act_batch(
        self, images: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Batched entry point for a GPU server (one row per lockstep slot)."""
        img_t, prop_t = self._to_device(np.asarray(images), np.asarray(proprio, np.float32))
        with torch.inference_mode():
            out = self.net(img_t, prop_t)
        actions: NDArray[np.float32] = out.cpu().numpy().astype(np.float32)
        return actions

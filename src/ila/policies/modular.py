"""Modular student: image -> privileged-state estimate -> frozen teacher."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn import functional

from ila.policies.encoder import EncoderConfig, VisionEncoder, VisionStudentBase, mlp

PRIV_FIELDS: Final[tuple[str, ...]] = (
    "rel_position",
    "rel_velocity",
    "deck_normal",
    "rel_tilt",
    "height",
)


@dataclass(frozen=True)
class ModularHeadConfig:
    """Estimator head and loss (``modular.yaml`` keys ``estimator_head`` and ``loss``)."""

    hidden: tuple[int, ...] = (256, 256)
    out_dim: int = 11
    loss_delta: float = 1.0

    @classmethod
    def from_mapping(cls, train_cfg: Mapping[str, Any]) -> ModularHeadConfig:
        """Build from a parsed ``configs/train/modular.yaml``."""
        from ila.obs.split import load_contract  # lazy: imports the simulator

        head, loss = train_cfg["estimator_head"], train_cfg["loss"]
        contract = load_contract()
        if loss["name"] != "huber":
            raise ValueError(f"modular's loss is Huber, got {loss['name']!r}")
        if tuple(head["out_fields"]) != contract.privileged:
            raise ValueError(f"out_fields {head['out_fields']} != {contract.privileged}")
        return cls(
            hidden=tuple(int(w) for w in head["hidden"]),
            out_dim=contract.priv_dim,
            loss_delta=float(loss["delta"]),
        )


class ModularEstimator(nn.Module):
    """``(images, proprio) -> normalised privileged-state estimate``; no clock input."""

    target_mean: torch.Tensor
    target_std: torch.Tensor

    def __init__(self, encoder_cfg: EncoderConfig, head_cfg: ModularHeadConfig) -> None:
        """Build the encoder and head."""
        super().__init__()
        self.encoder = VisionEncoder(encoder_cfg)
        self.head_cfg = head_cfg
        self.head = mlp(
            (encoder_cfg.feature_dim, *head_cfg.hidden, head_cfg.out_dim), final_activation=False
        )
        self.register_buffer("target_mean", torch.zeros(head_cfg.out_dim))
        self.register_buffer("target_std", torch.ones(head_cfg.out_dim))

    def forward(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        crop_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Estimate the normalised privileged state."""
        out: torch.Tensor = self.head(self.encoder(images, proprio, crop_generator))
        return out

    def normalise(self, priv: torch.Tensor) -> torch.Tensor:
        """Standardise a privileged state with the training statistics."""
        return (priv.to(torch.float32) - self.target_mean) / self.target_std

    def denormalise(self, z: torch.Tensor) -> torch.Tensor:
        """Invert :meth:`normalise`."""
        return z.to(torch.float32) * self.target_std + self.target_mean


def estimator_loss(
    net: ModularEstimator,
    images: torch.Tensor,
    proprio: torch.Tensor,
    target: torch.Tensor,
    crop_generator: torch.Generator | None,
) -> torch.Tensor:
    """Per-sample Huber loss on normalised targets."""
    z = net(images, proprio, crop_generator).float()
    per = functional.huber_loss(
        z, net.normalise(target), reduction="none", delta=net.head_cfg.loss_delta
    )
    return per.mean(dim=-1)


class ModularStudent(VisionStudentBase):
    """The estimator followed by the frozen teacher, as a closed-loop policy."""

    def __init__(
        self,
        net: ModularEstimator,
        device: torch.device | str = "cpu",
        teacher: Any | None = None,
    ) -> None:
        """Wrap a trained estimator; the PPO teacher is built unless one is given."""
        from ila import rld_adapter
        from ila.obs.split import load_contract

        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.cfg = net.encoder.cfg
        self.contract = load_contract()
        self.teacher = rld_adapter.teacher("ppo") if teacher is None else teacher

    def _reset_episode(self, seed: int) -> None:
        self.teacher.reset(seed, None)

    def act_vision(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Not available: the teacher also needs the clock (:meth:`act_modular`)."""
        del image_stack, proprio
        raise TypeError("modular needs a ModularInput (act_modular): the teacher reads the clock")

    def estimate(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Privileged-state estimate for one window, in physical units."""
        images, prop = self._single_to_batch(image_stack, proprio)
        with torch.inference_mode():
            est = self.net.denormalise(self.net(images, prop))
        out: NDArray[np.float32] = est[0].cpu().numpy().astype(np.float32)
        return out

    def act_modular(self, mi: Any) -> NDArray[np.float32]:
        """Estimate the state, add the true clock, and query the frozen teacher."""
        si = mi.student_input
        est = self.estimate(si.images, si.proprio)
        teacher_obs = self.contract.assemble_teacher_obs(si.proprio[-1], est, mi.time_fraction[-1])
        return np.asarray(self.teacher.act(teacher_obs), dtype=np.float32).reshape(-1)

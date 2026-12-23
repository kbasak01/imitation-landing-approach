"""Shared ResNet-18 (GroupNorm) + spatial-softmax image encoder, and the vision-student contract."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torchvision
from numpy.typing import NDArray
from torch import nn


@dataclass(frozen=True)
class EncoderConfig:
    """Architecture of the shared vision encoder."""

    trunk: str = "resnet18"
    pretrained: bool = False
    norm: str = "groupnorm"
    groups: int = 16
    keypoints: int = 32
    proprio_dim: int = 13
    proprio_mlp: tuple[int, ...] = (64, 64)
    n_obs_steps: int = 2
    input_px: int = 96
    crop_px: int = 88

    def __post_init__(self) -> None:
        """Validate."""
        if self.trunk != "resnet18":
            raise ValueError(f"only trunk 'resnet18' is implemented, got {self.trunk!r}")
        if self.pretrained:
            raise ValueError("pretrained trunks are not implemented")
        if self.norm != "groupnorm":
            raise ValueError(f"only norm 'groupnorm' is implemented, got {self.norm!r}")
        if self.groups < 1 or 64 % self.groups:
            raise ValueError(f"groups must divide 64 (the trunk's narrowest width): {self.groups}")
        if self.keypoints < 1 or self.proprio_dim < 1 or self.n_obs_steps < 1:
            raise ValueError("keypoints, proprio_dim and n_obs_steps must be >= 1")
        if not self.proprio_mlp or min(self.proprio_mlp) < 1:
            raise ValueError(f"proprio_mlp must be non-empty positive widths: {self.proprio_mlp}")
        if not 0 < self.crop_px <= self.input_px:
            raise ValueError(f"need 0 < crop_px <= input_px, got {self.crop_px}, {self.input_px}")

    @classmethod
    def from_mappings(
        cls,
        train_cfg: Mapping[str, Any],
        camera_cfg: Mapping[str, Any],
        *,
        proprio_dim: int,
        n_obs_steps: int,
    ) -> EncoderConfig:
        """Build from a ``configs/train/<arm>.yaml`` and ``configs/render/camera.yaml``."""
        enc = train_cfg["encoder"]
        cam = camera_cfg["camera"]
        if int(cam["width_px"]) != int(cam["height_px"]):
            raise ValueError("the encoder assumes a square frame")
        return cls(
            trunk=str(enc["trunk"]),
            pretrained=bool(enc["pretrained"]),
            norm=str(enc["norm"]),
            groups=int(enc["groups"]),
            keypoints=int(enc["spatial_softmax_keypoints"]),
            proprio_dim=proprio_dim,
            proprio_mlp=tuple(int(w) for w in train_cfg["proprio_mlp"]),
            n_obs_steps=n_obs_steps,
            input_px=int(cam["width_px"]),
            crop_px=int(camera_cfg["train_augmentation"]["random_crop_px"]),
        )

    @property
    def frame_feature_dim(self) -> int:
        """Per-frame feature width: ``2 * keypoints`` (64)."""
        return 2 * self.keypoints

    @property
    def proprio_feature_dim(self) -> int:
        """Per-step proprio feature width: the proprio MLP's last width (64)."""
        *_, last = self.proprio_mlp
        return last

    @property
    def feature_dim(self) -> int:
        """Encoder output width: ``To * (2 * keypoints + proprio_feature_dim)`` (256)."""
        return self.n_obs_steps * (self.frame_feature_dim + self.proprio_feature_dim)


def centre_crop(images: torch.Tensor, size: int) -> torch.Tensor:
    """Take the centre ``size x size`` crop of ``(N, C, H, W)`` images."""
    h, w = images.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return images[..., top : top + size, left : left + size]


def random_crop(images: torch.Tensor, size: int, generator: torch.Generator) -> torch.Tensor:
    """Take an independent random ``size x size`` crop of each ``(N, C, H, W)`` image."""
    n = images.shape[0]
    h, w = images.shape[-2:]
    tops = torch.randint(0, h - size + 1, (n,), generator=generator).tolist()
    lefts = torch.randint(0, w - size + 1, (n,), generator=generator).tolist()
    return torch.stack(
        [
            images[i, :, t : t + size, s : s + size]
            for i, (t, s) in enumerate(zip(tops, lefts, strict=True))
        ]
    )


class SpatialSoftmax(nn.Module):
    """1 x 1 conv to ``K`` maps, softmax over positions, expected ``(x, y)`` per map."""

    def __init__(self, in_channels: int, keypoints: int) -> None:
        """Create the keypoint projection."""
        super().__init__()
        self.keypoints = keypoints
        self.proj = nn.Conv2d(in_channels, keypoints, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map ``(N, C, h, w)`` features to ``(N, 2K)`` keypoint coordinates."""
        maps = self.proj(features)
        n, k, h, w = maps.shape
        attn = torch.softmax(maps.reshape(n, k, h * w), dim=-1)
        ys = torch.linspace(-1.0, 1.0, h, device=maps.device, dtype=maps.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=maps.device, dtype=maps.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        ex = (attn * grid_x.reshape(1, 1, h * w)).sum(-1)
        ey = (attn * grid_y.reshape(1, 1, h * w)).sum(-1)
        return torch.stack([ex, ey], dim=-1).reshape(n, 2 * k)


def _group_norm(groups: int, channels: int) -> nn.GroupNorm:
    """Return ``GroupNorm(groups, channels)`` (torchvision ``norm_layer`` factory)."""
    return nn.GroupNorm(groups, channels)


def _resnet18_trunk(groups: int) -> nn.Sequential:
    """Return torchvision's ResNet-18 up to ``layer4`` (no pooling, no fc), GroupNorm'd."""
    net = torchvision.models.resnet18(
        weights=None, norm_layer=functools.partial(_group_norm, groups)
    )
    return nn.Sequential(
        net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4
    )


def mlp(widths: Sequence[int], *, final_activation: bool) -> nn.Sequential:
    """Return ``Linear-ReLU-...-Linear`` over ``widths`` (input first)."""
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
        layers.append(nn.Linear(a, b))
        if i < len(widths) - 2 or final_activation:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class VisionEncoder(nn.Module):
    """``(images, proprio) -> feature``, shared by every vision arm."""

    proprio_mean: torch.Tensor
    proprio_std: torch.Tensor

    def __init__(self, cfg: EncoderConfig) -> None:
        """Build the trunk, keypoint head and proprio MLP."""
        super().__init__()
        self.cfg = cfg
        self.trunk = _resnet18_trunk(cfg.groups)
        self.keypoints = SpatialSoftmax(512, cfg.keypoints)
        self.proprio_mlp = mlp((cfg.proprio_dim, *cfg.proprio_mlp), final_activation=False)
        self.register_buffer("proprio_mean", torch.zeros(cfg.proprio_dim))
        self.register_buffer("proprio_std", torch.ones(cfg.proprio_dim))

    @property
    def feature_dim(self) -> int:
        """Output width (``cfg.feature_dim``)."""
        return self.cfg.feature_dim

    def forward(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        crop_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Encode a batch of observation windows."""
        c = self.cfg
        if images.dtype != torch.uint8:
            raise ValueError(f"images must be uint8, got {images.dtype}")
        b = images.shape[0]
        if images.shape[1:] != (c.n_obs_steps, c.input_px, c.input_px, 3):
            raise ValueError(
                f"images must be [B, {c.n_obs_steps}, {c.input_px}, {c.input_px}, 3], "
                f"got {tuple(images.shape)}"
            )
        if proprio.shape != (b, c.n_obs_steps, c.proprio_dim):
            raise ValueError(
                f"proprio must be [{b}, {c.n_obs_steps}, {c.proprio_dim}], "
                f"got {tuple(proprio.shape)}"
            )
        x = images.reshape(b * c.n_obs_steps, c.input_px, c.input_px, 3).permute(0, 3, 1, 2)
        x = x.to(torch.float32) / 255.0
        if self.training:
            if crop_generator is None:
                raise ValueError("training-mode crop needs an explicit crop_generator")
            x = random_crop(x, c.crop_px, crop_generator)
        else:
            x = centre_crop(x, c.crop_px)
        kp = self.keypoints(self.trunk(x)).reshape(b, c.n_obs_steps * c.frame_feature_dim)
        p = (proprio.to(torch.float32) - self.proprio_mean) / self.proprio_std
        pf = self.proprio_mlp(p).reshape(b, c.n_obs_steps * c.proprio_feature_dim)
        return torch.cat([kp, pf], dim=-1)


class VisionStudentBase:
    """``reset``/``act`` interface shared by the vision students."""

    cfg: EncoderConfig
    device: torch.device

    def reset(self, seed: int, context: object | None = None) -> None:
        """Clear per-episode state."""
        if context is not None:
            raise ValueError("a vision student never receives a privileged context")
        self._reset_episode(int(seed))

    def _reset_episode(self, seed: int) -> None:
        raise NotImplementedError

    def act(self, obs: object) -> NDArray[np.float32]:
        """Act on a ``StudentInput``."""
        from ila.obs.split import StudentInput  # lazy: imports the simulator

        if not isinstance(obs, StudentInput):
            raise TypeError(f"a vision student takes a StudentInput, got {type(obs).__name__}")
        return self.act_vision(obs.images, obs.proprio)

    def act_vision(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Return the action for one observation window."""
        raise NotImplementedError

    def _check_window(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
        """Validate one observation window."""
        c = self.cfg
        img = np.asarray(image_stack)
        prop = np.asarray(proprio)
        if img.dtype != np.uint8 or img.shape != (c.n_obs_steps, c.input_px, c.input_px, 3):
            raise ValueError(
                f"image_stack must be uint8[{c.n_obs_steps}, {c.input_px}, {c.input_px}, 3], "
                f"got {img.dtype} {img.shape}"
            )
        if prop.dtype != np.float32 or prop.shape != (c.n_obs_steps, c.proprio_dim):
            raise ValueError(
                f"proprio must be float32[{c.n_obs_steps}, {c.proprio_dim}], "
                f"got {prop.dtype} {prop.shape}"
            )
        return img, prop

    def _single_to_batch(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate one window and return ``(1, To, ...)`` tensors on the device."""
        img, prop = self._check_window(image_stack, proprio)
        return self._to_device(img[None], prop[None])

    def _to_device(
        self, images: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy stacked numpy windows to the device (read-only inputs are copied first)."""
        img = np.array(
            images, dtype=np.uint8, order="C", copy=True if not images.flags.writeable else None
        )
        prop = np.array(
            proprio, dtype=np.float32, order="C", copy=True if not proprio.flags.writeable else None
        )
        return torch.from_numpy(img).to(self.device), torch.from_numpy(prop).to(self.device)

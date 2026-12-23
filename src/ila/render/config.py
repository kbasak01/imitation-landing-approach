"""``configs/render/camera.yaml`` as frozen dataclasses, with the appearance-shift variants."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import yaml

from ila.rld_adapter import REPO_ROOT

RENDER_CONFIG_PATH: Final[Path] = REPO_ROOT / "configs" / "render" / "camera.yaml"

# Evaluation-only variants.
APPEARANCE_SHIFTS: Final[tuple[str, ...]] = (
    "light_rot_60",
    "bg_hue",
    "low_contrast",
    "mount_tilt_p2",
    "mount_tilt_m2",
)

type Vec3 = tuple[float, float, float]


def _vec(values: Sequence[Any]) -> Any:
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class CameraConfig:
    """The body-fixed downward camera (metres at model scale, degrees)."""

    look_axis_body: Vec3
    up_axis_body: Vec3
    offset_body_m: Vec3
    fov_vertical_deg: float
    near_m: float
    far_m: float
    width_px: int
    height_px: int
    shadow: bool
    light_direction: Vec3
    mount_tilt_deg: float = 0.0

    @property
    def aspect(self) -> float:
        """Width / height."""
        return self.width_px / self.height_px


@dataclass(frozen=True)
class MarkingConfig:
    """The helipad drawn on the deck."""

    texture_px: int
    ring_radius_m: float
    base: Vec3
    ring: Vec3
    letter: Vec3
    band: Vec3
    contrast_scale: float = 1.0


@dataclass(frozen=True)
class RenderConfig:
    """Camera, marking and ground colour, for the default look or one appearance shift."""

    camera: CameraConfig
    marking: MarkingConfig
    ground_rgba: tuple[float, float, float, float]
    random_crop_px: int
    appearance_shift: str | None = None


def _apply_shift(cfg: RenderConfig, name: str, spec: Mapping[str, Any]) -> RenderConfig:
    camera, marking, ground = cfg.camera, cfg.marking, cfg.ground_rgba
    for key, value in spec.items():
        if key == "light_direction":
            camera = replace(camera, light_direction=_vec(value))
        elif key == "mount_tilt_deg":
            camera = replace(camera, mount_tilt_deg=float(value))
        elif key == "ground_rgba":
            ground = _vec(value)
        elif key == "marking_contrast_scale":
            marking = replace(marking, contrast_scale=float(value))
        else:
            raise ValueError(f"appearance shift {name!r}: unknown key {key!r}")
    return replace(cfg, camera=camera, marking=marking, ground_rgba=ground, appearance_shift=name)


@functools.cache
def load_render_config(
    path: Path = RENDER_CONFIG_PATH, appearance_shift: str | None = None
) -> RenderConfig:
    """Load the render config, optionally with one appearance shift applied."""
    raw: Mapping[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cam, mk = raw["camera"], raw["marking"]
    if cam["mount"] != "body_fixed" or cam["renderer"] != "ER_TINY_RENDERER":
        raise ValueError("only a body-fixed ER_TINY_RENDERER camera is supported")
    camera = CameraConfig(
        look_axis_body=_vec(cam["look_axis_body"]),
        up_axis_body=_vec(cam["up_axis_body"]),
        offset_body_m=_vec(cam["offset_body_m"]),
        fov_vertical_deg=float(cam["fov_vertical_deg"]),
        near_m=float(cam["near_m"]),
        far_m=float(cam["far_m"]),
        width_px=int(cam["width_px"]),
        height_px=int(cam["height_px"]),
        shadow=bool(cam["shadow"]),
        light_direction=_vec(cam["light_direction"]),
    )
    marking = MarkingConfig(
        texture_px=int(mk["texture_px"]),
        ring_radius_m=float(mk["ring_radius_m"]),
        **{k: _vec(v) for k, v in mk["colours"].items()},
    )
    cfg = RenderConfig(
        camera=camera,
        marking=marking,
        ground_rgba=_vec(raw["background"]["ground_rgba"]),
        random_crop_px=int(raw["train_augmentation"]["random_crop_px"]),
    )
    if appearance_shift is None:
        return cfg
    shifts: Mapping[str, Mapping[str, Any]] = raw["appearance_shift"]
    if appearance_shift not in shifts:
        raise ValueError(f"unknown appearance shift {appearance_shift!r}; have {sorted(shifts)}")
    return _apply_shift(cfg, appearance_shift, shifts[appearance_shift])

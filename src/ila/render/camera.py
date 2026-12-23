"""Body-fixed downward camera, rendered with PyBullet's TinyRenderer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pybullet as pyb
from numpy.typing import ArrayLike, NDArray

from ila.render.config import CameraConfig


@dataclass(frozen=True)
class CameraPose:
    """Camera centre, a point one metre along the optical axis, and image-up (world frame)."""

    eye: NDArray[np.float64]
    target: NDArray[np.float64]
    up: NDArray[np.float64]


@dataclass(frozen=True)
class Frame:
    """The camera frame a student sees: ``uint8[H, W, 3]``, row 0 at the top."""

    rgb: NDArray[np.uint8]


@dataclass(frozen=True)
class RenderMeta:
    """Camera matrices (row-major 4 x 4) and the optional body-id mask. Never a student input."""

    view: NDArray[np.float64]
    projection: NDArray[np.float64]
    segmentation: NDArray[np.int32] | None


def _mount_rotation(tilt_deg: float) -> NDArray[np.float64]:
    """Rotation about body y; a positive tilt pitches the look axis (body -z) toward +x."""
    t = np.radians(tilt_deg)
    c, s = float(np.cos(t)), float(np.sin(t))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def camera_pose(position_m: ArrayLike, quaternion: ArrayLike, cfg: CameraConfig) -> CameraPose:
    """Return the camera pose for a drone pose (quaternion x, y, z, w)."""
    p = np.asarray(position_m, dtype=np.float64).reshape(3)
    q = [float(v) for v in np.asarray(quaternion, dtype=np.float64).reshape(4)]
    rot = np.asarray(pyb.getMatrixFromQuaternion(q), dtype=np.float64).reshape(3, 3)
    mount = _mount_rotation(cfg.mount_tilt_deg)
    eye = p + rot @ np.asarray(cfg.offset_body_m, dtype=np.float64)
    look = rot @ mount @ np.asarray(cfg.look_axis_body, dtype=np.float64)
    up = rot @ mount @ np.asarray(cfg.up_axis_body, dtype=np.float64)
    return CameraPose(eye=eye, target=eye + look, up=up)


def _as_matrix(flat: Any) -> NDArray[np.float64]:
    """Convert PyBullet's column-major 16-tuple into a row-major 4 x 4 array."""
    return np.asarray(flat, dtype=np.float64).reshape(4, 4).T


def view_matrix(pose: CameraPose) -> tuple[float, ...]:
    """PyBullet's (column-major) view matrix."""
    return tuple(
        pyb.computeViewMatrix(
            [float(v) for v in pose.eye],
            [float(v) for v in pose.target],
            [float(v) for v in pose.up],
        )
    )


def projection_matrix(cfg: CameraConfig) -> tuple[float, ...]:
    """PyBullet's (column-major) projection matrix."""
    return tuple(
        pyb.computeProjectionMatrixFOV(cfg.fov_vertical_deg, cfg.aspect, cfg.near_m, cfg.far_m)
    )


def render_pose(
    client: int,
    position_m: ArrayLike,
    quaternion: ArrayLike,
    cfg: CameraConfig,
    *,
    segmentation: bool = False,
) -> tuple[Frame, RenderMeta]:
    """Render one frame from the camera on a drone at a given pose."""
    view = view_matrix(camera_pose(position_m, quaternion, cfg))
    proj = projection_matrix(cfg)
    h, w = cfg.height_px, cfg.width_px
    _, _, rgba, _, seg = pyb.getCameraImage(
        w,
        h,
        viewMatrix=list(view),
        projectionMatrix=list(proj),
        shadow=int(cfg.shadow),
        lightDirection=list(cfg.light_direction),
        renderer=pyb.ER_TINY_RENDERER,
        flags=0 if segmentation else pyb.ER_NO_SEGMENTATION_MASK,
        physicsClientId=client,
    )
    rgb = np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8).reshape(h, w, 4)[..., :3])
    rgb.setflags(write=False)
    mask = np.asarray(seg, dtype=np.int32).reshape(h, w) if segmentation else None
    return Frame(rgb), RenderMeta(_as_matrix(view), _as_matrix(proj), mask)

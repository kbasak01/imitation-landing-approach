"""Visual-only scene edits and the per-step render.

After every ``env.reset()``, :func:`attach` recolours the ground, hides the simulator's pad marker
and adds a textured quad without collision on top of the deck plate. Physics is unchanged.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Final

import numpy as np
import pybullet as pyb
from numpy.typing import NDArray

from ila import rld_adapter
from ila.render.camera import Frame, RenderMeta, render_pose
from ila.render.config import MarkingConfig, RenderConfig, load_render_config
from ila.render.texture import helipad_texture, texture_png

TEXTURE_CACHE_DIR: Final[Path] = rld_adapter.REPO_ROOT / "artifacts" / "render"

# Height of the textured quad above the plate's top surface, m at model scale.
TWIN_LIFT_M: Final[float] = 1.0e-3


class StaleSceneError(RuntimeError):
    """The environment was reset since :func:`attach`; call :func:`attach` again."""


@functools.cache
def _texture(marking: MarkingConfig, half_extents_m: tuple[float, float]) -> NDArray[np.uint8]:
    """Return the (cached, read-only) helipad texture for a plate face."""
    tex = helipad_texture(marking, half_extents_m)
    tex.setflags(write=False)
    return tex


class Scene:
    """The render-side scene of one episode; build it with :func:`attach`."""

    def __init__(
        self,
        env: rld_adapter.DeckLandingAviary,
        cfg: RenderConfig,
        handles: rld_adapter.SceneHandles,
        twin: int,
        texture_id: int,
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.handles = handles
        self.twin = twin
        self.texture_id = texture_id
        self._n_bodies = int(pyb.getNumBodies(physicsClientId=handles.client))

    def _check_fresh(self) -> None:
        """Raise if the env was reset after :func:`attach` (the twin no longer exists)."""
        if pyb.getNumBodies(physicsClientId=self.handles.client) != self._n_bodies:
            raise StaleSceneError("the environment was reset; call attach(env) again")

    def _plate_pose(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the plate's physics pose: position (m model, world), quaternion (x, y, z, w)."""
        pos, quat = pyb.getBasePositionAndOrientation(
            self.handles.plate, physicsClientId=self.handles.client
        )
        return tuple(pos), tuple(quat)

    def pre_render(self) -> None:
        """Re-pose the twin to the plate's current physics pose (visual only)."""
        self._check_fresh()
        pos, quat = self._plate_pose()
        pyb.resetBasePositionAndOrientation(
            self.twin, list(pos), list(quat), physicsClientId=self.handles.client
        )

    def render(self) -> Frame:
        """Render the student's frame from the current physics state."""
        frame, _ = self.render_with_meta()
        return frame

    def render_with_meta(self, *, segmentation: bool = False) -> tuple[Frame, RenderMeta]:
        """Render the frame and its camera matrices (and the body-id mask, if asked)."""
        self.pre_render()
        pos, quat = pyb.getBasePositionAndOrientation(
            self.handles.drone, physicsClientId=self.handles.client
        )
        return render_pose(
            self.handles.client, pos, quat, self.cfg.camera, segmentation=segmentation
        )


def attach(
    env: rld_adapter.DeckLandingAviary,
    cfg: RenderConfig | None = None,
    *,
    cache_dir: Path = TEXTURE_CACHE_DIR,
) -> Scene:
    """Apply the visual-only scene edits to a freshly reset environment."""
    if int(env._substep) != 0:
        raise RuntimeError("attach() must run right after env.reset(), before any env.step()")
    cfg = load_render_config() if cfg is None else cfg
    h = rld_adapter.scene_handles(env)
    c = h.client

    # Ground: texture removed, uniform colour.
    pyb.changeVisualShape(
        h.plane,
        -1,
        textureUniqueId=-1,
        rgbaColor=list(cfg.ground_rgba),
        physicsClientId=c,
    )
    pyb.changeVisualShape(
        h.pad_marker, -1, rgbaColor=[*rld_adapter.PAD_MARKER_RGBA[:3], 0.0], physicsClientId=c
    )
    # Visual twin: collision-less, mass-0 textured quad on the plate's top face. It is created
    # last, so the simulator's own body ids do not change.
    hx, hy, _ = h.plate_half_extents_m
    tex = _texture(cfg.marking, (hx, hy))
    texture_id = int(pyb.loadTexture(str(texture_png(tex, cache_dir)), physicsClientId=c))
    z = TWIN_LIFT_M
    visual = int(
        pyb.createVisualShape(
            pyb.GEOM_MESH,
            vertices=[[-hx, -hy, z], [hx, -hy, z], [hx, hy, z], [-hx, hy, z]],
            indices=[0, 1, 2, 0, 2, 3],
            uvs=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            normals=[[0.0, 0.0, 1.0]] * 4,
            rgbaColor=[1.0, 1.0, 1.0, 1.0],
            physicsClientId=c,
        )
    )
    pos, quat = pyb.getBasePositionAndOrientation(h.plate, physicsClientId=c)
    twin = int(
        pyb.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=visual,
            basePosition=list(pos),
            baseOrientation=list(quat),
            physicsClientId=c,
        )
    )
    pyb.changeVisualShape(twin, -1, textureUniqueId=texture_id, physicsClientId=c)
    return Scene(env, cfg, h, twin, texture_id)

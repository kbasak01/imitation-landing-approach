"""Interface to rl-land-on-moving-deck (``rld``): environment, episode lists, teachers, statistics.

No other module imports ``rld`` or ``dmf``.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pybullet as pyb
import yaml
from dmf.data.splits import realization_key
from rld.config import REPO_ROOT as RLD_ROOT
from rld.control.base import PrivilegedContext
from rld.deck.splits import dev_pool
from rld.envs.landing_env import ACTION_DIM, DeckLandingAviary
from rld.envs.observation import ObsField
from rld.envs.observation import obs_fields as _rld_obs_fields
from rld.envs.platform import PAD_MARKER_HEIGHT_M, PAD_MARKER_RGBA
from rld.eval import stats
from rld.eval.envs import EvalConfigs, load_eval_configs, motion_for, pad_offset_for
from rld.eval.envs import make_env as _rld_make_env
from rld.eval.episodes import EpisodeDraw, ListedEpisode, list_names, read_list, resolve_draws
from rld.eval.runner import (
    LIST_ROW_COLUMNS,
    EpisodeListMismatchError,
    EvalPolicy,
    PolicySpec,
    callable_spec,
    controller_spec,
)
from rld.eval.truth import td_in_quiescent_window, touchdown_rule
from rld.rl.train import build_policy
from rld.viz.gifs import Camera as OutsideCamera

__all__ = [
    "ACTION_DIM",
    "LIST_ROW_COLUMNS",
    "PAD_MARKER_HEIGHT_M",
    "PAD_MARKER_RGBA",
    "REPO_ROOT",
    "RLD_ROOT",
    "TEACHERS",
    "DeckLandingAviary",
    "EpisodeDraw",
    "EpisodeListMismatchError",
    "EvalConfigs",
    "EvalPolicy",
    "ListedEpisode",
    "ObsField",
    "OutsideCamera",
    "PolicySpec",
    "PrivilegedContext",
    "SceneHandles",
    "callable_spec",
    "dev_pool",
    "grab_outside_view",
    "list_names",
    "list_path",
    "load_eval_configs",
    "load_paths",
    "make_env",
    "obs_fields",
    "read_list",
    "realization_key",
    "resolve_draws",
    "scene_handles",
    "set_motion",
    "stats",
    "td_in_quiescent_window",
    "teacher",
    "teacher_spec",
    "touchdown_rule",
]

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

_VAR = re.compile(r"\$\{(\w+)\}")

#: Policies used as teachers: the PPO policy (seed 0) and two classical controllers.
TEACHERS: Final[tuple[str, ...]] = ("ppo", "pid_feedforward", "gated")


def load_paths() -> dict[str, Path]:
    """Read ``configs/paths.yaml``, then ``configs/paths.local.yaml``; expand ``${key}``."""
    raw: dict[str, Any] = {}
    for name in ("paths.yaml", "paths.local.yaml"):
        path = REPO_ROOT / "configs" / name
        if path.is_file():
            raw.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    resolved: dict[str, str] = {}
    for key, value in raw.items():
        resolved[key] = _VAR.sub(lambda m: resolved[m.group(1)], str(value))
    return {k: (REPO_ROOT / Path(v).expanduser()).resolve() for k, v in resolved.items()}


def list_path(name: str) -> Path:
    """Path of one of the five evaluation episode lists, e.g. ``id``."""
    return Path(RLD_ROOT) / "results" / "episodes" / f"{name}.parquet"


def make_env(cfgs: EvalConfigs, listed: ListedEpisode) -> DeckLandingAviary:
    """Build the landing environment for one listed episode."""
    motion = motion_for(
        cfgs,
        listed.vessel,
        listed.ss,
        listed.heading_deg,
        listed.speed_kn,
        listed.realization_seed,
        episode_seed=listed.episode_seed,
    )
    return _rld_make_env(cfgs, motion, listed.vessel, listed.pad, listed.episode_seed)


def set_motion(
    env: DeckLandingAviary, cfgs: EvalConfigs, listed: ListedEpisode
) -> tuple[str, tuple[float, float, float]]:
    """Point a reused environment at another listed episode; return its pad and pad offset (m)."""
    offset = pad_offset_for(cfgs, listed.vessel, listed.pad)
    motion = motion_for(
        cfgs,
        listed.vessel,
        listed.ss,
        listed.heading_deg,
        listed.speed_kn,
        listed.realization_seed,
        kind="jonswap",
        episode_seed=listed.episode_seed,
    )
    env.set_motion(motion, listed.pad, offset)
    return listed.pad, offset


@functools.cache
def obs_fields() -> tuple[ObsField, ...]:
    """The simulator's 25-d observation layout."""
    return _rld_obs_fields(load_eval_configs().observation)


def teacher(name: str, cfgs: EvalConfigs | None = None) -> EvalPolicy:
    """Build a teacher: the PPO policy (seed 0) or one of the classical controllers."""
    if name not in TEACHERS:
        raise ValueError(f"unknown teacher {name!r}; expected one of {TEACHERS}")
    cfgs = load_eval_configs() if cfgs is None else cfgs
    if name == "ppo":
        policy: EvalPolicy = build_policy(cfgs, run_dir=load_paths()["teacher_run"], ckpt="final")
        return policy
    return controller_spec(name).build(cfgs)


def teacher_spec(name: str) -> PolicySpec:
    """Return a picklable spec that builds :func:`teacher` in a worker."""
    return callable_spec(name, functools.partial(teacher, name), run_seed=0)


@dataclass(frozen=True)
class SceneHandles:
    """PyBullet ids of the simulator's bodies, valid until the next ``env.reset()``."""

    client: int
    drone: int
    plate: int
    plane: int
    pad_marker: int
    pad_radius_m: float
    plate_half_extents_m: tuple[float, float, float]


def _is_pad_marker(client: int, body: int, pad_radius_m: float) -> bool:
    """Whether a body is the painted-pad disc: no collision shape, one matching cylinder."""
    if pyb.getCollisionShapeData(body, -1, physicsClientId=client):
        return False
    visuals = pyb.getVisualShapeData(body, physicsClientId=client)
    if len(visuals) != 1:
        return False
    geometry, dims = int(visuals[0][2]), visuals[0][3]
    # PyBullet 3.2.7 reports cylinder dimensions as (length, radius, 0).
    return (
        geometry == pyb.GEOM_CYLINDER
        and abs(float(dims[0]) - PAD_MARKER_HEIGHT_M) < 1e-9
        and abs(float(dims[1]) - pad_radius_m) < 1e-9
    )


def scene_handles(env: DeckLandingAviary) -> SceneHandles:
    """Return the body ids of the current episode (call after ``env.reset()``)."""
    client = int(env.CLIENT)
    platform = env._platform
    plate = int(platform.body_id)
    if plate < 0:
        raise RuntimeError("scene_handles() before env.reset(): the plate is not spawned")
    drone, plane = int(env.DRONE_IDS[0]), int(env.PLANE_ID)
    radius = float(platform.pad_radius_m)
    bodies = [
        pyb.getBodyUniqueId(i, physicsClientId=client)
        for i in range(pyb.getNumBodies(physicsClientId=client))
    ]
    markers = [
        b for b in bodies if b not in (drone, plate, plane) and _is_pad_marker(client, b, radius)
    ]
    if len(markers) != 1:
        raise RuntimeError(f"expected exactly one pad marker, found {markers}")
    hx, hy, hz = (float(v) for v in platform.cfg.half_extents_m)
    return SceneHandles(client, drone, plate, plane, int(markers[0]), radius, (hx, hy, hz))


def grab_outside_view(
    env: DeckLandingAviary, camera: OutsideCamera, drone_rgba: Sequence[float]
) -> npt.NDArray[np.uint8]:
    """Render one third-person frame with the drone tinted; physics is untouched."""
    h = scene_handles(env)
    own = list(pyb.getVisualShapeData(h.drone, physicsClientId=h.client)[0][7])
    pyb.changeVisualShape(h.drone, -1, rgbaColor=list(drone_rgba), physicsClientId=h.client)
    try:
        img = np.asarray(camera.grab(h.client), dtype=np.uint8)
    finally:
        pyb.changeVisualShape(h.drone, -1, rgbaColor=own, physicsClientId=h.client)
    return np.ascontiguousarray(img)

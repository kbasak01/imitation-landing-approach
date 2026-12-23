"""Splits the simulator's 25-d observation into student, privileged and teacher-only blocks.

Fields are always selected by name through ``configs/obs/student.yaml``.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from ila import rld_adapter

CONTRACT_PATH: Final[Path] = rld_adapter.REPO_ROOT / "configs" / "obs" / "student.yaml"

NEVER_STUDENT: Final[frozenset[str]] = frozenset(
    {"rel_position", "rel_velocity", "deck_normal", "rel_tilt", "height"}
)

# The episode clock: a student input only in the ``plus_clock`` variant.
CLOCK_FIELD: Final[str] = "time_fraction"

VARIANTS: Final[tuple[str, ...]] = ("default", "plus_clock", "minus_last_action")


def _index(layout: Mapping[str, tuple[int, int]], names: Sequence[str]) -> NDArray[np.intp]:
    """Vector indices of ``names``, concatenated in the given order."""
    parts = [np.arange(layout[n][0], layout[n][0] + layout[n][1], dtype=np.intp) for n in names]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.intp)


@dataclass(frozen=True)
class ObsContract:
    """Which observation fields a student, an estimator and only the teacher see."""

    layout: Mapping[str, tuple[int, int]]  # field -> (offset, size)
    student_proprio: tuple[str, ...]
    privileged: tuple[str, ...]
    teacher_only: tuple[str, ...]
    n_obs_steps: int
    variant: str = "default"
    _proprio_idx: NDArray[np.intp] = field(init=False, repr=False, compare=False)
    _priv_idx: NDArray[np.intp] = field(init=False, repr=False, compare=False)
    _extras_idx: NDArray[np.intp] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Check that every field is classified exactly once; precompute the indices."""
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown contract variant {self.variant!r}; expected {VARIANTS}")
        if self.n_obs_steps < 1:
            raise ValueError(f"n_obs_steps must be >= 1, got {self.n_obs_steps}")
        classified = [*self.student_proprio, *self.privileged, *self.teacher_only]
        if sorted(classified) != sorted(self.layout):
            raise ValueError(f"fields {classified} do not cover {list(self.layout)} exactly once")
        if private := sorted(NEVER_STUDENT & set(self.student_proprio)):
            raise ValueError(f"privileged fields in the student proprio: {private}")
        if CLOCK_FIELD in self.student_proprio and self.variant != "plus_clock":
            raise ValueError(f"{CLOCK_FIELD!r} is a student input only in 'plus_clock'")
        object.__setattr__(self, "_proprio_idx", _index(self.layout, self.student_proprio))
        object.__setattr__(self, "_priv_idx", _index(self.layout, self.privileged))
        object.__setattr__(self, "_extras_idx", _index(self.layout, self.teacher_only))

    @property
    def obs_dim(self) -> int:
        """Width of the full observation (25)."""
        return sum(size for _, size in self.layout.values())

    @property
    def proprio_dim(self) -> int:
        """Width of the student proprio vector (13; 14 with the clock, 10 without last_action)."""
        return int(self._proprio_idx.size)

    @property
    def priv_dim(self) -> int:
        """Width of the privileged block (11)."""
        return int(self._priv_idx.size)

    def _full(self, obs: ArrayLike) -> NDArray[np.float32]:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim < 1 or arr.shape[-1] != self.obs_dim:
            raise ValueError(f"expected an observation of width {self.obs_dim}, got {arr.shape}")
        return arr

    def split_privileged(
        self, obs: ArrayLike
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Split observation(s) into ``(proprio, priv, teacher-only)``."""
        arr = self._full(obs)
        return (
            np.take(arr, self._proprio_idx, axis=-1),
            np.take(arr, self._priv_idx, axis=-1),
            np.take(arr, self._extras_idx, axis=-1),
        )

    def proprio(self, obs: ArrayLike) -> NDArray[np.float32]:
        """Return the student proprio part of observation(s)."""
        return np.take(self._full(obs), self._proprio_idx, axis=-1)

    def named_field(self, obs: ArrayLike, name: str) -> NDArray[np.float32]:
        """Return one named field of observation(s)."""
        offset, size = self.layout[name]
        return self._full(obs)[..., offset : offset + size]

    def student_input(self, images: ArrayLike, obs_window: ArrayLike) -> StudentInput:
        """Build a :class:`StudentInput` from ``To`` images and the matching observations."""
        window = self._full(obs_window)
        if window.shape != (self.n_obs_steps, self.obs_dim):
            raise ValueError(
                f"expected an observation window ({self.n_obs_steps}, {self.obs_dim}), "
                f"got {window.shape}"
            )
        return StudentInput(images=np.asarray(images), proprio=self.proprio(window))

    def modular_input(self, images: ArrayLike, obs_window: ArrayLike) -> ModularInput:
        """Build the ``modular`` arm's input: a student input plus the clock for the teacher."""
        student = self.student_input(images, obs_window)
        clock = self.named_field(obs_window, CLOCK_FIELD).reshape(-1)
        return ModularInput(student_input=student, time_fraction=clock)

    def assemble_teacher_obs(
        self, proprio_t: ArrayLike, priv_estimate_t: ArrayLike, time_fraction_t: ArrayLike
    ) -> NDArray[np.float32]:
        """Assemble one 25-d teacher observation from its three blocks."""
        if self.teacher_only != (CLOCK_FIELD,):
            raise ValueError(f"teacher-only block {self.teacher_only} is not ({CLOCK_FIELD!r},)")
        out = np.empty(self.obs_dim, dtype=np.float32)
        for value, idx in (
            (proprio_t, self._proprio_idx),
            (priv_estimate_t, self._priv_idx),
            (time_fraction_t, self._extras_idx),
        ):
            arr = np.atleast_1d(np.asarray(value, dtype=np.float32))
            if arr.shape != (idx.size,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"expected {idx.size} finite values, got {arr}")
            out[idx] = arr
        return out


@dataclass(frozen=True)
class StudentInput:
    """What a vision student receives at one control step, oldest step first."""

    images: NDArray[np.uint8]  # [To, H, W, 3]
    proprio: NDArray[np.float32]  # [To, D]

    def __post_init__(self) -> None:
        """Validate shapes and dtypes."""
        if self.images.dtype != np.uint8 or self.images.ndim != 4 or self.images.shape[-1] != 3:
            raise ValueError(f"images must be uint8[To, H, W, 3], got {self.images.shape}")
        if self.proprio.dtype != np.float32 or self.proprio.ndim != 2:
            raise ValueError(f"proprio must be float32[To, D], got {self.proprio.shape}")
        if self.images.shape[0] != self.proprio.shape[0]:
            raise ValueError("images and proprio hold different numbers of steps")


@dataclass(frozen=True)
class ModularInput:
    """What the ``modular`` arm receives: a student input and the clock ``float32[To]``."""

    student_input: StudentInput
    time_fraction: NDArray[np.float32]


@functools.cache
def load_contract(path: Path = CONTRACT_PATH, variant: str = "default") -> ObsContract:
    """Load the observation contract, optionally with one ablation applied."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown contract variant {variant!r}; expected {VARIANTS}")
    raw: Mapping[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    proprio, privileged, teacher_only = (
        [str(n) for n in raw[key]] for key in ("student_proprio", "privileged", "teacher_only")
    )
    if variant != "default":
        spec = raw["ablations"][variant]
        for name in spec.get("remove", []):
            proprio.remove(name)
            teacher_only.append(name)
        for name in spec.get("add", []):
            teacher_only.remove(name)
            proprio.append(name)
    layout: dict[str, tuple[int, int]] = {}
    offset = 0
    for f in rld_adapter.obs_fields():
        layout[f.name] = (offset, int(f.size))
        offset += int(f.size)
    return ObsContract(
        layout=MappingProxyType(layout),
        student_proprio=tuple(proprio),
        privileged=tuple(privileged),
        teacher_only=tuple(teacher_only),
        n_obs_steps=int(raw["frames"]["n_obs_steps"]),
        variant=variant,
    )

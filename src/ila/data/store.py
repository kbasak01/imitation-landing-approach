"""HDF5 demonstration store: one group per episode, lzf compression.

Per control step ``t``: the frame and observation the policy acted on, the teacher's action for
that observation (``label``) and the action that was executed (``action_exec``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self

import h5py
import numpy as np
from numpy.typing import NDArray

from ila.obs.split import ObsContract, load_contract

FORMAT: Final[str] = "ila-demos/1"
STORE_KEYS: Final[tuple[str, ...]] = (
    "images",
    "proprio",
    "priv",
    "teacher_obs",
    "action_exec",
    "label",
    "t_model_s",
)
IMAGE_SHAPE: Final[tuple[int, int, int]] = (96, 96, 3)
CTRL_HZ: Final[float] = 30.0
ACTION_DIM: Final[int] = 3


class StoreSchemaError(ValueError):
    """An episode does not follow the store's schema or its time alignment."""


def schema(contract: ObsContract) -> dict[str, tuple[np.dtype[Any], tuple[int, ...]]]:
    """Return ``key -> (dtype, per-step shape)``."""
    f32 = np.dtype(np.float32)
    return {
        "images": (np.dtype(np.uint8), IMAGE_SHAPE),
        "proprio": (f32, (contract.proprio_dim,)),
        "priv": (f32, (contract.priv_dim,)),
        "teacher_obs": (f32, (contract.obs_dim,)),
        "action_exec": (f32, (ACTION_DIM,)),
        "label": (f32, (ACTION_DIM,)),
        "t_model_s": (np.dtype(np.float64), ()),
    }


def episode_group(demo_index: int) -> str:
    """Group name of an episode, from its index in the demo stream."""
    return f"ep_{int(demo_index):05d}"


@dataclass(frozen=True)
class EpisodeMeta:
    """Per-episode attributes."""

    collection: str
    demo_index: int
    ss: str
    index: int
    vessel: str
    heading_deg: float
    speed_kn: float
    realization_seed: int
    episode_seed: int
    t0_model_s: float
    teacher: str
    episode_teacher: str
    beta: float
    dart_sigma: float
    dagger_iteration: int
    outcome: str
    steps: int

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> EpisodeMeta:
        """Rebuild from HDF5 attributes."""
        cast = {"int": int, "float": float, "str": str}
        return cls(**{f.name: cast[str(f.type)](attrs[f.name]) for f in fields(cls)})


@dataclass(frozen=True)
class EpisodeRecord:
    """One episode in memory (arrays per :data:`STORE_KEYS`)."""

    arrays: Mapping[str, NDArray[Any]]
    meta: EpisodeMeta

    @classmethod
    def build(
        cls,
        *,
        images: NDArray[np.uint8],
        teacher_obs: NDArray[np.float32],
        action_exec: NDArray[np.float32],
        label: NDArray[np.float32],
        t_model_s: NDArray[np.float64],
        meta: EpisodeMeta,
    ) -> EpisodeRecord:
        """Assemble and validate one episode."""
        obs = np.ascontiguousarray(teacher_obs, dtype=np.float32)
        proprio, priv, _ = load_contract().split_privileged(obs)
        arrays: dict[str, NDArray[Any]] = {
            "images": np.ascontiguousarray(images, dtype=np.uint8),
            "proprio": proprio,
            "priv": priv,
            "teacher_obs": obs,
            "action_exec": np.ascontiguousarray(action_exec, dtype=np.float32),
            "label": np.ascontiguousarray(label, dtype=np.float32),
            "t_model_s": np.ascontiguousarray(t_model_s, dtype=np.float64),
        }
        validate(arrays, meta)
        return cls(arrays=arrays, meta=meta)


def validate(arrays: Mapping[str, NDArray[Any]], meta: EpisodeMeta) -> None:
    """Check shapes, dtypes and the alignment of observations, actions and times."""
    contract = load_contract()
    t_len = int(meta.steps)
    if t_len < 1:
        raise StoreSchemaError(f"episode with {t_len} steps")
    for key, (dtype, shape) in schema(contract).items():
        arr = arrays[key]
        if arr.dtype != dtype or arr.shape != (t_len, *shape):
            raise StoreSchemaError(f"{key}: {arr.dtype} {arr.shape} != {dtype} {(t_len, *shape)}")
        if key != "images" and not np.all(np.isfinite(arr)):
            raise StoreSchemaError(f"{key}: non-finite values")
    last = contract.named_field(arrays["teacher_obs"], "last_action")
    executed = arrays["action_exec"]
    if np.any(last[0] != 0.0) or not np.array_equal(last[1:], executed[:-1]):
        raise StoreSchemaError("last_action[t] != action_exec[t-1] (or last_action[0] != 0)")
    if np.any(np.abs(executed) > 1.0):
        raise StoreSchemaError("action_exec outside [-1, 1]")
    expected = meta.t0_model_s + np.arange(t_len, dtype=np.float64) / CTRL_HZ
    if np.max(np.abs(arrays["t_model_s"] - expected)) > 1e-9:
        raise StoreSchemaError("t_model_s is not t0 + t / 30 s")


class _File:
    """Context manager over an open HDF5 file."""

    _h5: h5py.File

    def close(self) -> None:
        """Close the file."""
        self._h5.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class DemoWriter(_File):
    """Write episodes into a new store, in the order given."""

    def __init__(
        self, path: Path, file_attrs: Mapping[str, Any], *, overwrite: bool = False
    ) -> None:
        """Create the file and write its attributes."""
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._h5 = h5py.File(path, "w", track_order=True)
        for key, value in {"format": FORMAT, **file_attrs}.items():
            self._h5.attrs[key] = value
        self.n_episodes = 0

    def write(self, record: EpisodeRecord) -> None:
        """Write one episode as group ``ep_<demo index>``."""
        group = self._h5.create_group(episode_group(record.meta.demo_index), track_order=True)
        for key in STORE_KEYS:
            arr = record.arrays[key]
            chunks = (1, *arr.shape[1:]) if key == "images" else arr.shape
            group.create_dataset(key, data=arr, compression="lzf", chunks=chunks, track_times=False)
        for key, value in asdict(record.meta).items():
            group.attrs[key] = value
        self.n_episodes += 1


@dataclass(frozen=True)
class StudentEpisode:
    """One episode's student inputs: frames and proprioception."""

    images: NDArray[np.uint8]
    proprio: NDArray[np.float32]


class DemoStore(_File):
    """Read a demonstration store."""

    def __init__(self, path: Path) -> None:
        """Open the file read-only and check its format."""
        self.path = path
        self._h5 = h5py.File(path, "r")
        if self._h5.attrs.get("format") != FORMAT:
            self._h5.close()
            raise StoreSchemaError(f"{path}: not an {FORMAT} store")

    def episodes(self) -> list[str]:
        """Episode group names, in write order."""
        return list(self._h5.keys())

    def __len__(self) -> int:
        return len(self._h5)

    def _read(self, name: str, key: str, dtype: Any) -> NDArray[Any]:
        return np.asarray(self._h5[name][key][()], dtype=dtype)

    def meta(self, name: str) -> EpisodeMeta:
        """One episode's attributes."""
        return EpisodeMeta.from_attrs(self._h5[name].attrs)

    def student_inputs(self, name: str, variant: str = "default") -> StudentEpisode:
        """Images and the variant's proprioception."""
        images = self._read(name, "images", np.uint8)
        if variant == "default":
            return StudentEpisode(images, self._read(name, "proprio", np.float32))
        obs = self._read(name, "teacher_obs", np.float32)
        return StudentEpisode(images, load_contract(variant=variant).proprio(obs))

    def labels(self, name: str) -> NDArray[np.float32]:
        """Teacher actions ``float32[T, 3]``, normalised."""
        return self._read(name, "label", np.float32)

    def estimator_targets(self, name: str) -> NDArray[np.float32]:
        """Privileged state ``float32[T, 11]``: the ``modular`` estimator's target."""
        return self._read(name, "priv", np.float32)

    def privileged_observations(self, name: str) -> NDArray[np.float32]:
        """Full observations ``float32[T, 25]``, for ``bc_state``."""
        return self._read(name, "teacher_obs", np.float32)

    def validate_episode(self, name: str) -> None:
        """Re-validate one stored episode."""
        validate({k: self._h5[name][k][()] for k in STORE_KEYS}, self.meta(name))

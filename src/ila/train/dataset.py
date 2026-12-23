"""Training data, decompressed into RAM: one sample per stored frame."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ila.data.store import DemoStore
from ila.policies.dp import chunking

type Batch = dict[str, NDArray[np.generic]]


def mean_std(x: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per-dimension mean and std over frames; near-constant dimensions keep std 1."""
    x64 = x.astype(np.float64)
    std = x64.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return x64.mean(axis=0).astype(np.float32), std.astype(np.float32)


class FrameTable:
    """Several episodes' frames, proprioception and labels as contiguous arrays."""

    def __init__(
        self,
        images: NDArray[np.uint8],
        proprio: NDArray[np.float32],
        label: NDArray[np.float32],
        episode_len: NDArray[np.int64],
    ) -> None:
        self.images = images
        self.proprio = proprio
        self.label = label
        self.episode_len = np.asarray(episode_len, dtype=np.int64)
        self.episode_start = np.cumsum(self.episode_len) - self.episode_len
        if not images.shape[0] == proprio.shape[0] == label.shape[0] == self.episode_len.sum():
            raise ValueError("images, proprio and label must hold sum(episode_len) frames")

    @classmethod
    def from_store(
        cls, store: DemoStore, names: Sequence[str], variant: str = "default"
    ) -> FrameTable:
        """Read episodes from a store."""
        inputs = [store.student_inputs(n, variant) for n in names]
        labels = [store.labels(n) for n in names]
        return cls(
            np.concatenate([i.images for i in inputs]),
            np.concatenate([i.proprio for i in inputs]),
            np.concatenate(labels),
            np.asarray([y.shape[0] for y in labels]),
        )

    @classmethod
    def concat(cls, tables: Sequence[FrameTable]) -> FrameTable:
        """Concatenate tables in the order given."""
        return cls(
            np.concatenate([t.images for t in tables]),
            np.concatenate([t.proprio for t in tables]),
            np.concatenate([t.label for t in tables]),
            np.concatenate([t.episode_len for t in tables]),
        )

    @property
    def n_frames(self) -> int:
        """Frames in the table."""
        return int(self.images.shape[0])


class BCWindowDataset:
    """Samples of the BC arms: an observation window and the teacher's action."""

    def __init__(self, table: FrameTable, n_obs_steps: int) -> None:
        self.table = table
        self.n_obs_steps = int(n_obs_steps)
        self.window_index = np.asarray(
            [
                [start + s for s in chunking.obs_window_steps(t, self.n_obs_steps)]
                for start, t_len in zip(table.episode_start, table.episode_len, strict=True)
                for t in range(t_len)
            ],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return self.table.n_frames

    def target_rows(self, indices: NDArray[np.int64]) -> NDArray[np.float32]:
        """Targets of samples ``indices``."""
        return self.table.label[indices]

    def batch(self, indices: NDArray[np.int64]) -> Batch:
        """Gather samples into ``images [B, To, H, W, 3]``, ``proprio [B, To, D]``, ``target``."""
        win = self.window_index[indices]
        return {
            "images": self.table.images[win],
            "proprio": self.table.proprio[win],
            "target": self.target_rows(indices),
        }


class DPChunkDataset(BCWindowDataset):
    """Samples of the diffusion arms: a window and the label chunk, edge steps repeated."""

    def __init__(self, table: FrameTable, n_obs_steps: int, horizon: int) -> None:
        super().__init__(table, n_obs_steps)
        self.target_index = np.asarray(
            [
                [start + s for s in chunking.target_steps(t, self.n_obs_steps, horizon, int(t_len))]
                for start, t_len in zip(table.episode_start, table.episode_len, strict=True)
                for t in range(t_len)
            ],
            dtype=np.int64,
        )

    def target_rows(self, indices: NDArray[np.int64]) -> NDArray[np.float32]:
        """Target chunks ``float32[B, Tp, 3]``."""
        return self.table.label[self.target_index[indices]]


class EstimatorDataset(BCWindowDataset):
    """Samples of ``modular``: a window and the privileged state at the same step."""

    def __init__(self, table: FrameTable, targets: NDArray[np.float32], n_obs_steps: int) -> None:
        super().__init__(table, n_obs_steps)
        if targets.shape[0] != table.n_frames:
            raise ValueError(f"targets {targets.shape} for {table.n_frames} frames")
        self.targets = targets

    @classmethod
    def from_store(
        cls, store: DemoStore, names: Sequence[str], n_obs_steps: int
    ) -> EstimatorDataset:
        """Read episodes and their privileged states from a store."""
        targets = np.concatenate([store.estimator_targets(n) for n in names])
        return cls(FrameTable.from_store(store, names), targets, n_obs_steps)

    def target_rows(self, indices: NDArray[np.int64]) -> NDArray[np.float32]:
        """Privileged states ``float32[B, 11]``."""
        return self.targets[indices]


class StateDataset:
    """Samples of ``bc_state``: the teacher's full observation and its action."""

    def __init__(self, store: DemoStore, names: Sequence[str]) -> None:
        self.obs = np.concatenate([store.privileged_observations(n) for n in names])
        self.label = np.concatenate([store.labels(n) for n in names])

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    def batch(self, indices: NDArray[np.int64]) -> Batch:
        """Gather ``obs float32[B, 25]`` and ``target float32[B, 3]``."""
        return {"obs": self.obs[indices], "target": self.label[indices]}

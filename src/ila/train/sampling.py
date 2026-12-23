"""Episode choice and deterministic batch sampling."""

from __future__ import annotations

import hashlib
import struct
import threading
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ila.data.store import DemoStore

# One independent generator per purpose.
STREAM_PERM: Final[int] = 0
STREAM_CROP: Final[int] = 1
STREAM_NOISE: Final[int] = 2


def loader_seed(
    run_seed: int, stage: int, epoch: int, worker_id: int, batch: int, stream: int
) -> int:
    """Return a 64-bit generator seed for one data-loading draw."""
    packed = struct.pack("<qqqqqq", run_seed, stage, epoch, worker_id, batch, stream)
    digest = hashlib.blake2b(packed, digest_size=8, person=b"ila-loader/1").digest()
    return int.from_bytes(digest, "little")


class EpochSampler:
    """Uniform sampling without replacement within an epoch, a pure function of the step."""

    def __init__(self, n_samples: int, batch_size: int, run_seed: int, stage: int = 0) -> None:
        if batch_size < 1 or n_samples < batch_size:
            raise ValueError(f"need 1 <= batch_size <= n_samples, got {batch_size}, {n_samples}")
        self.n_samples = int(n_samples)
        self.batch_size = int(batch_size)
        self.run_seed = int(run_seed)
        self.stage = int(stage)
        self.batches_per_epoch = self.n_samples // self.batch_size
        self._perms: dict[int, NDArray[np.int64]] = {}
        self._lock = threading.Lock()

    def permutation(self, epoch: int) -> NDArray[np.int64]:
        """Sample order of an epoch (cached; called from the prefetch threads)."""
        with self._lock:
            if epoch not in self._perms:
                seed = loader_seed(self.run_seed, self.stage, epoch, 0, -1, STREAM_PERM)
                perm = np.random.Generator(np.random.PCG64(seed)).permutation(self.n_samples)
                self._perms = {k: v for k, v in self._perms.items() if k >= epoch - 2}
                self._perms[epoch] = perm.astype(np.int64)
            return self._perms[epoch]

    def indices(self, step: int) -> NDArray[np.int64]:
        """Sample indices of a step's batch (0-based step within the stage)."""
        epoch, b = divmod(int(step), self.batches_per_epoch)
        return self.permutation(epoch)[b * self.batch_size : (b + 1) * self.batch_size]

    def seed(self, step: int, stream: int) -> int:
        """Generator seed of a step's crop or noise draws."""
        epoch, b = divmod(int(step), self.batches_per_epoch)
        return loader_seed(self.run_seed, self.stage, epoch, 0, b, stream)


def choose_episodes(store: DemoStore, n: int, success_filter: bool, *, start: int = 0) -> list[str]:
    """Take stream indices ``start .. start + n - 1``, optionally keeping successes only."""
    by_index = {}
    for name in store.episodes():
        meta = store.meta(name)
        by_index[meta.demo_index] = (name, meta.outcome == "success")
    wanted = range(start, start + n)
    if missing := [i for i in wanted if i not in by_index]:
        raise ValueError(f"{store.path}: {len(missing)} episodes missing, e.g. {missing[:5]}")
    return [by_index[i][0] for i in wanted if by_index[i][1] or not success_filter]

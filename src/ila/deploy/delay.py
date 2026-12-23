"""Inference latency in the loop: actions take effect ``d`` control steps after the observation.

A new inference starts only when the previous one has finished. Until the first action arrives the
command is zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ila.policies.bc import BCStudent
from ila.policies.dp import chunking
from ila.policies.dp.policy import ChunkedDiffusionStudent
from ila.policies.encoder import VisionStudentBase


class DelayedBCStudent(VisionStudentBase):
    """A single-step student; the last finished action is held between inferences."""

    def __init__(self, inner: VisionStudentBase, delay: int) -> None:
        """Wrap ``inner`` with a delay of ``delay`` control steps."""
        if delay < 0:
            raise ValueError(f"delay must be >= 0 control steps, got {delay}")
        self.inner = inner
        self.delay = int(delay)
        self.cfg = inner.cfg
        self.device = inner.device

    def _reset_episode(self, seed: int) -> None:
        self.inner.reset(seed)
        self._t = 0
        self._held = np.zeros(3, np.float32)
        self._pending: tuple[int, NDArray[np.float32]] | None = None

    def act_vision(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Return the held action; start an inference if none is running."""
        t = self._t
        if self._pending is not None and self._pending[0] == t:
            self._held, self._pending = self._pending[1], None
        if self._pending is None:
            action = np.asarray(self.inner.act_vision(image_stack, proprio), np.float32)
            if self.delay == 0:
                self._held = action
            else:
                self._pending = (t + self.delay, action)
        self._t += 1
        return self._held.copy()


class DelayedDiffusionStudent(VisionStudentBase):
    """A chunked student; the next chunk is requested ``d`` steps before the current one ends."""

    def __init__(self, inner: ChunkedDiffusionStudent, delay: int) -> None:
        """Wrap ``inner`` with a delay of ``delay`` control steps."""
        if delay < 0:
            raise ValueError(f"delay must be >= 0 control steps, got {delay}")
        if inner.temporal_ensembling:
            raise ValueError("the delayed policy does not support temporal ensembling")
        self.inner = inner
        self.delay = int(delay)
        self.cfg = inner.cfg
        self.device = getattr(inner, "device", torch.device("cpu"))

    def _reset_episode(self, seed: int) -> None:
        self._seed = seed
        self._t = 0
        self._chunk: NDArray[np.float32] | None = None
        self._start = 0
        self._pending: tuple[int, NDArray[np.float32]] | None = None
        self._last = np.zeros(3, np.float32)

    def _chunk_start(self) -> int | None:
        return None if self._chunk is None else self._start

    def act_vision(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Return the current chunk's action for this step, or hold the last one."""
        spec = self.inner.chunk_spec
        ta, d, t = spec.n_action_steps, self.delay, self._t
        if self._pending is not None and self._pending[0] == t:
            self._chunk, self._start, self._pending = self._pending[1], t, None
        if self._pending is None and chunking.delayed_request_due(self._chunk_start(), ta, d, t):
            img, prop = self.inner._check_window(image_stack, proprio)
            key = (self.inner.run_seed, self._seed, t)
            chunk = self.inner.sample_batch(img[None], prop[None], [key])[0]
            if d == 0:
                self._chunk, self._start = chunk, t
            else:
                self._pending = (t + d, chunk)
        offset = chunking.delayed_chunk_offset(self._chunk_start(), ta, t)
        if self._chunk is not None and offset is not None:
            j = chunking.delayed_chunk_index(spec.n_obs_steps, spec.horizon, ta, d, offset)
            self._last = np.asarray(self._chunk[j], np.float32)
        self._t += 1
        return self._last.copy()


def with_delay(student: Any, delay: int) -> DelayedBCStudent | DelayedDiffusionStudent:
    """Wrap a synchronous student with a delay of ``delay`` control steps."""
    if isinstance(student, ChunkedDiffusionStudent):
        return DelayedDiffusionStudent(student, delay)
    if isinstance(student, BCStudent):
        return DelayedBCStudent(student, delay)
    raise TypeError(f"no delayed version of {type(student).__name__}")

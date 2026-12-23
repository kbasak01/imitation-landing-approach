"""Index arithmetic for action chunks.

``To`` observation steps, a predicted horizon of ``Tp`` steps and ``Ta`` executed steps. A chunk
planned at step ``t`` covers steps ``t - To + 1 .. t - To + Tp``; indices ``To - 1 .. To - 2 + Ta``
are executed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

# Temporal-ensembling decay per prediction.
ENSEMBLE_DECAY: Final[float] = 0.01


def max_action_steps(n_obs_steps: int, horizon: int) -> int:
    """Return the largest admissible ``Ta``: ``Tp - To + 1``."""
    if n_obs_steps < 1:
        raise ValueError(f"To must be >= 1, got {n_obs_steps}")
    if horizon < n_obs_steps:
        raise ValueError(f"Tp must be >= To, got Tp={horizon}, To={n_obs_steps}")
    return horizon - n_obs_steps + 1


@dataclass(frozen=True)
class ChunkSpec:
    """A validated ``(To, Tp, Ta)`` triple."""

    n_obs_steps: int
    horizon: int
    n_action_steps: int

    def __post_init__(self) -> None:
        """Validate the triple."""
        bound = max_action_steps(self.n_obs_steps, self.horizon)
        if not 1 <= self.n_action_steps <= bound:
            raise ValueError(
                f"Ta must satisfy 1 <= Ta <= Tp - To + 1 = {bound} "
                f"(To={self.n_obs_steps}, Tp={self.horizon}), got Ta={self.n_action_steps}"
            )

    def with_action_steps(self, n_action_steps: int) -> ChunkSpec:
        """Return the same ``To``/``Tp`` with another (validated) ``Ta``."""
        return ChunkSpec(self.n_obs_steps, self.horizon, n_action_steps)

    @property
    def executed(self) -> slice:
        """Chunk-index slice executed after a replan (:func:`executed_slice`)."""
        return executed_slice(self.n_obs_steps, self.horizon, self.n_action_steps)


def _check_step(t: int) -> None:
    if t < 0:
        raise ValueError(f"control step must be >= 0, got {t}")


def obs_window_steps(t: int, n_obs_steps: int) -> tuple[int, ...]:
    """Return the steps whose image and proprio the policy sees at step ``t``."""
    _check_step(t)
    if n_obs_steps < 1:
        raise ValueError(f"To must be >= 1, got {n_obs_steps}")
    return tuple(max(0, t - n_obs_steps + 1 + i) for i in range(n_obs_steps))


def chunk_steps(t: int, n_obs_steps: int, horizon: int) -> tuple[int, ...]:
    """Return the control step each chunk index refers to, for a chunk planned at ``t``."""
    _check_step(t)
    max_action_steps(n_obs_steps, horizon)
    return tuple(t - n_obs_steps + 1 + j for j in range(horizon))


def executed_slice(n_obs_steps: int, horizon: int, n_action_steps: int) -> slice:
    """Return the slice of chunk indices executed after a replan."""
    ChunkSpec(n_obs_steps, horizon, n_action_steps)
    return slice(n_obs_steps - 1, n_obs_steps - 1 + n_action_steps)


def delayed_chunk_index(
    n_obs_steps: int, horizon: int, n_action_steps: int, delay: int, offset: int
) -> int:
    """Return the chunk index executed ``offset`` steps after a delayed chunk lands."""
    ChunkSpec(n_obs_steps, horizon, n_action_steps)
    if delay < 0:
        raise ValueError(f"delay must be >= 0, got {delay}")
    if not 0 <= offset < n_action_steps:
        raise ValueError(f"offset must be in [0, {n_action_steps}), got {offset}")
    return min(n_obs_steps - 1 + delay + offset, horizon - 1)


def _check_delayed_schedule(start: int | None, n_action_steps: int, t: int) -> None:
    _check_step(t)
    if n_action_steps < 1:
        raise ValueError(f"Ta must be >= 1, got {n_action_steps}")
    if start is not None and not 0 <= start <= t:
        raise ValueError(f"chunk landing step must be in [0, t={t}], got {start}")


def delayed_chunk_offset(start: int | None, n_action_steps: int, t: int) -> int | None:
    """Return the offset into the executing delayed chunk at step ``t``, or ``None``."""
    _check_delayed_schedule(start, n_action_steps, t)
    if start is None or t >= start + n_action_steps:
        return None
    return t - start


def delayed_request_due(start: int | None, n_action_steps: int, delay: int, t: int) -> bool:
    """Return whether the a delayed policy requests a new chunk at step ``t``."""
    _check_delayed_schedule(start, n_action_steps, t)
    if delay < 0:
        raise ValueError(f"delay must be >= 0, got {delay}")
    return start is None or start + n_action_steps - t <= delay


def is_replan_step(t: int, n_action_steps: int) -> bool:
    """Return whether a new chunk is planned at step ``t`` (no ensembling)."""
    _check_step(t)
    if n_action_steps < 1:
        raise ValueError(f"Ta must be >= 1, got {n_action_steps}")
    return t % n_action_steps == 0


def target_steps(t: int, n_obs_steps: int, horizon: int, episode_len: int) -> tuple[int, ...]:
    """Return the label steps forming the training target of a sample anchored at ``t``."""
    if episode_len < 1 or not 0 <= t < episode_len:
        raise ValueError(f"anchor t={t} outside [0, {episode_len})")
    return tuple(min(max(s, 0), episode_len - 1) for s in chunk_steps(t, n_obs_steps, horizon))


def ensemble_sources(
    t: int, n_obs_steps: int, horizon: int, n_action_steps: int
) -> tuple[tuple[int, int], ...]:
    """Return the predictions temporal ensembling averages for step ``t``, oldest first."""
    _check_step(t)
    ChunkSpec(n_obs_steps, horizon, n_action_steps)
    first = max(0, t - n_action_steps + 1)
    return tuple((s, n_obs_steps - 1 + (t - s)) for s in range(first, t + 1))


def ensemble_weights(n: int, m: float = ENSEMBLE_DECAY) -> NDArray[np.float64]:
    """Return normalised temporal-ensembling weights for ``n`` predictions of one step."""
    if n < 1:
        raise ValueError(f"need at least one prediction, got {n}")
    w = np.exp(-m * np.arange(n, dtype=np.float64))
    out: NDArray[np.float64] = w / w.sum()
    return out

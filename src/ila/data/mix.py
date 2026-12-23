"""The mixed demonstration set: ``ppo`` or ``gated`` per episode, balanced per sea state."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np

from ila.data.episodes import label_entropy

MIX_LABEL: Final[str] = "T_mix"

MIX_POLICIES: Final[tuple[str, str]] = ("ppo", "gated")

# An episode's key: ``(realization key, episode seed)``.
type EpisodeKey = tuple[tuple[Any, ...], int]


def _canonical(keys: Sequence[EpisodeKey]) -> str:
    return json.dumps(
        [[list(key), int(seed)] for key, seed in keys], separators=(",", ":"), allow_nan=False
    )


def cell_entropy(seed: int, keys: Sequence[EpisodeKey]) -> list[int]:
    """Return the entropy words of one cell's permutation."""
    return [int(seed), label_entropy(MIX_LABEL), label_entropy(_canonical(keys))]


def balanced_assignment(seed: int, cells: Sequence[Sequence[EpisodeKey]]) -> list[list[str]]:
    """Assign ``ppo``/``gated`` to every episode, balanced within each cell."""
    out: list[list[str]] = []
    odd_seen = 0
    for keys in cells:
        n = len(keys)
        if n == 0 or len(set(keys)) != n:
            raise ValueError("a T_mix cell must be non-empty without repeated episodes")
        n_first = n // 2
        if n % 2:
            n_first += 1 if odd_seen % 2 == 0 else 0
            odd_seen += 1
        perm = np.random.default_rng(np.random.SeedSequence(cell_entropy(seed, keys))).permutation(
            n
        )
        policy = [MIX_POLICIES[1]] * n
        for position in perm[:n_first]:
            policy[int(position)] = MIX_POLICIES[0]
        out.append(policy)
    return out


def assign_rows(
    seed: int,
    rows: Sequence[Any],
    *,
    cell_of: Callable[[Any], str] = lambda r: str(r.ss),
) -> list[str]:
    """Assign ``ppo``/``gated`` to listed episodes, balanced per cell."""
    cells: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        cells.setdefault(cell_of(row), []).append(i)
    keys = [
        [(tuple(rows[i].key), int(rows[i].episode_seed)) for i in idx] for idx in cells.values()
    ]
    out = [""] * len(rows)
    for idx, policies in zip(cells.values(), balanced_assignment(seed, keys), strict=True):
        for i, policy in zip(idx, policies, strict=True):
            out[i] = policy
    return out

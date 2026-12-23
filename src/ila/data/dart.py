"""DART: Gaussian noise on the executed action, clean teacher label (Laskey et al., CoRL 2017)."""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

from ila.data.episodes import label_entropy

DART_LABEL: Final[str] = "dart"


def dart_entropy(seed: int, demo_index: int, episode_seed: int) -> list[int]:
    """Return the entropy words of one episode's DART generator."""
    return [int(seed), label_entropy(DART_LABEL), int(demo_index), int(episode_seed)]


def perturb(
    action: NDArray[np.float64], sigma: float, z: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the executed DART action ``clip(action + sigma * z, -1, 1)``."""
    return np.clip(np.asarray(action, np.float64) + float(sigma) * np.asarray(z), -1.0, 1.0)


class DartNoise:
    """One episode's noise stream: call :meth:`executed` once per control step, in order."""

    def __init__(self, sigma: float, seed: int, demo_index: int, episode_seed: int) -> None:
        """Seed the episode's generator."""
        if not (np.isfinite(sigma) and sigma > 0.0):
            raise ValueError(f"DART sigma must be positive, got {sigma}")
        self.sigma = float(sigma)
        self._rng = np.random.default_rng(
            np.random.SeedSequence(dart_entropy(seed, demo_index, episode_seed))
        )

    def executed(self, clean: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the executed action for the next step from the clean teacher action."""
        z = self._rng.standard_normal(3)
        return perturb(clean, self.sigma, z)

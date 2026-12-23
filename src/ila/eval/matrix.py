"""The evaluation matrix: ``configs/eval/matrix.yaml`` expanded into flights."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from ila.render.config import APPEARANCE_SHIFTS
from ila.rld_adapter import REPO_ROOT, ListedEpisode, list_path, read_list

MATRIX_YAML: Final[Path] = REPO_ROOT / "configs" / "eval" / "matrix.yaml"
DELAY_FILE: Final[Path] = REPO_ROOT / "results" / "latency" / "delay.json"

# The diffusion policy's standard inference: Ta = 8 executed actions, K = 10 DDIM steps, no
# temporal ensembling.
DP_INFERENCE: Final[tuple[int, int, bool]] = (8, 10, False)


@dataclass(frozen=True)
class Job:
    """One policy flown on some sea states of one episode list."""

    tag: str
    arm: str
    seed: int
    list_name: str
    sea_states: tuple[str, ...] | None = None  # None: the whole list
    inference: tuple[int, int, bool] | None = None
    appearance_shift: str | None = None
    delay: int | None = None

    @property
    def rel_path(self) -> Path:
        """Rows file relative to the output folder."""
        parts = ["-".join((self.list_name, *(self.sea_states or ())))]
        if self.appearance_shift is not None:
            parts.append(f"shift-{self.appearance_shift}")
        if self.inference is not None:
            ta, k, ensemble = self.inference
            parts.append(f"Ta{ta}_K{k}_ens{int(ensemble)}")
        if self.delay is not None:
            parts.append(f"delay{self.delay}")
        return Path(self.arm) / f"s{self.seed}" / ("__".join(parts) + ".csv.gz")

    def episodes(self) -> list[ListedEpisode]:
        """The job's episodes, in list order."""
        rows = read_list(list_path(self.list_name))
        return [e for e in rows if self.sea_states is None or e.ss in self.sea_states]


def is_diffusion(arm: str) -> bool:
    """Whether an arm samples action chunks by diffusion."""
    return arm == "dp" or arm.startswith("dp_")


def _inference(arm: str) -> tuple[int, int, bool] | None:
    return DP_INFERENCE if is_diffusion(arm) else None


def _cells(lists: Any, lists_all: list[str]) -> list[tuple[str, tuple[str, ...] | None]]:
    if lists == "all":
        return [(name, None) for name in lists_all]
    return [(name, tuple(cells)) for name, cells in lists.items()]


def read_delays(path: Path = DELAY_FILE) -> dict[str, int]:
    """Arm -> delay in control steps, from the latency benchmark."""
    record = json.loads(path.read_text(encoding="utf-8"))
    return {arm: int(entry["d"]) for arm, entry in record["arms"].items()}


def expand(raw: Mapping[str, Any], delays: Mapping[str, int]) -> Iterator[Job]:
    """Yield every flight of a parsed ``matrix.yaml``.

    Settings equal to the standard inference are flown once, as ``core``. Ta = 1 with ensembling
    averages a single prediction, so it equals Ta = 1 without and is not flown.
    """
    lists_all = list(raw["lists_all"])
    seeds = {e["arm"]: range(e["seeds"]) for e in raw["core_arms"]}
    for entry in raw["core_arms"]:
        arm = entry["arm"]
        for seed in seeds[arm]:
            for name, cells in _cells(entry["lists"], lists_all):
                yield Job("core", arm, seed, name, cells, _inference(arm))
    block = raw["ablations"]
    for arm in block["arms"]:
        for seed in range(block["seeds"]):
            for name, cells in _cells(block["lists"], lists_all):
                yield Job("ablation", arm, seed, name, cells, _inference(arm))
    ta, k, _ = DP_INFERENCE
    sweep = raw["sweeps"]["dp_Ta"]
    settings = [("dp_Ta", sweep, (t, k, e)) for t in sweep["Ta"] for e in sweep["ensembling"]]
    sweep = raw["sweeps"]["dp_K"]
    settings += [("dp_K", sweep, (ta, steps, False)) for steps in sweep["K"]]
    for tag, sweep, inference in settings:
        if inference == DP_INFERENCE or inference == (1, k, True):
            continue
        for seed in seeds[sweep["arm"]]:
            for name, cells in _cells(sweep["lists"], lists_all):
                yield Job(tag, sweep["arm"], seed, name, cells, inference)
    block = raw["appearance_shift"]
    for arm in block["arms"]:
        for seed in seeds[arm]:
            for name, cells in _cells(block["lists"], lists_all):
                for shift in APPEARANCE_SHIFTS:
                    yield Job("appearance_shift", arm, seed, name, cells, _inference(arm), shift)
    block = raw["latency_arm"]
    for arm in block["arms"]:
        for seed in seeds[arm]:
            for name, cells in _cells(block["lists"], lists_all):
                yield Job("latency", arm, seed, name, cells, _inference(arm), None, delays[arm])


def load_jobs(path: Path = MATRIX_YAML) -> list[Job]:
    """Read ``matrix.yaml`` and return its flights."""
    return list(expand(yaml.safe_load(path.read_text(encoding="utf-8")), read_delays()))

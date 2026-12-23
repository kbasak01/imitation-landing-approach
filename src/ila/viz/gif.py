"""Side-by-side GIF of several policies on one episode: outside view and onboard camera."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import matplotlib
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from ila import rld_adapter
from ila.eval import runner
from ila.obs.split import ObsContract

CAMERA: Final = rld_adapter.OutsideCamera(
    target_m=(0.0, 0.0, 1.40),
    distance_m=1.45,
    yaw_deg=35.0,
    pitch_deg=-20.0,
    fov_deg=50.0,
    width_px=300,
    height_px=330,
    supersample=2,
)
DRONE_RGBA: Final[tuple[float, float, float, float]] = (0.95, 0.42, 0.05, 1.0)
CTRL_HZ: Final[int] = 30
HOLD_MS: Final[int] = 1500

HEADER_H: Final[int] = 60
ONBOARD_PX: Final[int] = 192  # the 96 px frame, doubled
INK: Final = (20, 20, 20)
MUTED: Final = (82, 81, 78)
SURFACE: Final = (252, 252, 251)
SUCCESS: Final = (22, 120, 60)
FAILURE: Final = (176, 40, 38)


@dataclass(frozen=True)
class Panel:
    """One policy's flight: the frames of both views, one per control step."""

    label: str
    outcome: str
    outside: list[NDArray[np.uint8]]
    onboard: list[NDArray[np.uint8]]


class _Recorder:
    """Wraps an actor and grabs both views at every step."""

    def __init__(self, inner: runner.Actor, envs: list[rld_adapter.DeckLandingAviary]) -> None:
        self.inner = inner
        self.envs = envs
        self.outside: list[NDArray[np.uint8]] = []
        self.onboard: list[NDArray[np.uint8]] = []

    def begin(self, listed: rld_adapter.ListedEpisode) -> None:
        self.inner.begin(listed)

    def act(self, step: int, obs: NDArray[Any], frame: Any) -> NDArray[np.float64]:
        self.outside.append(rld_adapter.grab_outside_view(self.envs[0], CAMERA, DRONE_RGBA))
        self.onboard.append(frame.rgb)
        return self.inner.act(step, obs, frame)


def fly_panel(label: str, task: runner.FlightTask) -> Panel:
    """Fly a one-episode task and record it."""
    runner.init_worker()
    envs: list[rld_adapter.DeckLandingAviary] = []
    recorders: list[_Recorder] = []
    make_policy = runner.policy_actor(task.spec)

    def make(cfgs: rld_adapter.EvalConfigs, contract: ObsContract) -> runner.Actor:
        recorders.append(_Recorder(make_policy(cfgs, contract), envs))
        return recorders[0]

    (row,) = runner.fly_chunk(dataclasses.replace(task, render="full"), make, on_env=envs.append)
    return Panel(label, str(row["outcome"]), recorders[0].outside, recorders[0].onboard)


@functools.cache
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name, size)


def _compose(panels: Sequence[Panel], step: int) -> Image.Image:
    """Draw all panels at one control step; a finished panel keeps its last frame."""
    h, w = panels[0].outside[0].shape[:2]
    canvas = Image.new("RGB", (w * len(panels), HEADER_H + h + ONBOARD_PX + 16), SURFACE)
    draw = ImageDraw.Draw(canvas)
    for p, panel in enumerate(panels):
        i, x = min(step, len(panel.outside) - 1), p * w
        draw.text((x + 10, 6), panel.label, fill=INK, font=_font(18, True))
        if step >= len(panel.outside):
            text = panel.outcome.replace("_", " ")
            colour = SUCCESS if panel.outcome == "success" else FAILURE
            width = draw.textlength(text, font=_font(15, True))
            draw.rounded_rectangle((x + 10, 32, x + 26 + width, 55), 5, fill=colour)
            draw.text((x + 18, 34), text, fill=SURFACE, font=_font(15, True))
        canvas.paste(Image.fromarray(panel.outside[i]), (x, HEADER_H))
        y = HEADER_H + h + 8
        size = (ONBOARD_PX, ONBOARD_PX)
        onboard = Image.fromarray(panel.onboard[i]).resize(size, Image.Resampling.NEAREST)
        canvas.paste(onboard, (x + 10, y))
        draw.text((x + ONBOARD_PX + 18, y), "onboard\n96 px", fill=MUTED, font=_font(14))
    return canvas


def write_gif(panels: Sequence[Panel], path: Path) -> None:
    """Write the GIF, one frame per control step in real time at model scale."""
    frames = [_compose(panels, s) for s in range(max(len(p.outside) for p in panels) + 1)]
    ticks = [round(100 * s / CTRL_HZ) for s in range(len(frames) + 1)]  # GIF time unit: 10 ms
    durations = [10 * (b - a) for a, b in zip(ticks[:-1], ticks[1:], strict=True)]
    durations[-1] += HOLD_MS
    w, h = frames[0].size
    sample = Image.new("RGB", (w, h * 3))
    for k, i in enumerate((0, len(frames) // 2, len(frames) - 1)):
        sample.paste(frames[i], (0, k * h))
    palette = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    images = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )

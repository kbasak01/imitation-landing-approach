"""README figures from ``results/tables/success.csv``."""

from __future__ import annotations

import csv
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

SEA_STATES: Final[tuple[str, ...]] = ("SS3", "SS4", "SS5", "SS6")

# Arm -> (colour, marker); the same in every figure.
STYLE: Final[Mapping[str, tuple[str, str]]] = {
    "bc_state": ("#2a78d6", "D"),
    "bc": ("#eb6834", "o"),
    "bc_matched": ("#1baf7a", "s"),
    "bc_dart": ("#eda100", "^"),
    "bc_dagger": ("#e87ba4", "v"),
    "dp": ("#008300", "o"),
    "modular": ("#6250d6", "s"),
}
BASELINE_STYLE: Final[Mapping[str, tuple[str, str, str]]] = {
    "ppo": ("#0b0b0b", "-", "teacher (PPO)"),
    "pid_feedforward": ("#8b8a85", "--", "PID, feedforward"),
    "pid_track_descend": ("#8b8a85", ":", "PID, track and descend"),
    "oracle_gated": ("#8b8a85", "-.", "PID, gated on future motion"),
}
RC: Final[dict[str, Any]] = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#e6e5e1",
    "legend.frameon": False,
    "lines.linewidth": 1.6,
}

type Row = Mapping[str, str]


def read_success(path: Path) -> list[Row]:
    """Read ``success.csv``."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _curve(rows: Sequence[Row], x: Callable[[Row], float]) -> tuple[list[float], list[float], Any]:
    """Sorted x, success (%) and its error-bar lengths."""
    ordered = sorted(rows, key=x)
    y = [100 * float(r["success"]) for r in ordered]
    below = [v - 100 * float(r["ci_lo"]) for v, r in zip(y, ordered, strict=True)]
    above = [100 * float(r["ci_hi"]) - v for v, r in zip(y, ordered, strict=True)]
    return [x(r) for r in ordered], y, [below, above]


def success_by_sea_state(rows: Sequence[Row], path: Path) -> None:
    """Success on the ``id`` list for every core arm, teacher and baselines."""
    main = [r for r in rows if r["list"] == "id" and r["tag"] in ("core", "baseline")]
    panels = (("bc", "bc_matched", "bc_dart", "bc_dagger"), ("bc_state", "modular", "dp"))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), layout="constrained")
        for ax, arms, bottom in zip(axes, panels, (60, 20), strict=True):
            ax.axvspan(2.5, 3.5, color="#efeeea", zorder=0)
            ax.text(3, 101.5, "not trained on", ha="center", va="bottom", color="#52514e", size=9)
            for arm, (colour, line, label) in BASELINE_STYLE.items():
                x, y, _ = _curve(
                    [r for r in main if r["arm"] == arm], lambda r: SEA_STATES.index(r["ss"])
                )
                ax.plot(x, y, color=colour, linestyle=line, label=label if ax is axes[0] else None)
            for i, arm in enumerate(arms):
                x, y, err = _curve(
                    [r for r in main if r["arm"] == arm], lambda r: SEA_STATES.index(r["ss"])
                )
                x = [v + 0.1 * (i - (len(arms) - 1) / 2) for v in x]
                colour, marker = STYLE[arm]
                ax.errorbar(
                    x,
                    y,
                    err,
                    color=colour,
                    marker=marker,
                    markersize=6,
                    markeredgecolor="white",
                    label=arm,
                )
            ax.set_xticks(range(4), SEA_STATES)
            ax.set_xlim(-0.5, 3.5)
            ax.set_ylim(bottom, 101.5)
            ax.set_xlabel("sea state")
            ax.set_ylabel("successful landings (%)")
        axes[0].legend(loc="lower left", fontsize=8.5)
        axes[1].legend(loc="lower left", bbox_to_anchor=(0, 0.33))
        fig.savefig(path, dpi=160)
        plt.close(fig)


def success_by_action_steps(rows: Sequence[Row], path: Path) -> None:
    """``dp``: success against the number of executed actions, with and without ensembling."""
    runs = [
        r for r in rows if r["arm"] == "dp" and r["list"] == "id" and r["tag"] in ("core", "dp_Ta")
    ]
    one = [{**r, "ensemble": "True"} for r in runs if r["Ta"] == "1"]
    colour = STYLE["dp"][0]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4), sharey=True, layout="constrained")
        for ax, ss in zip(axes, SEA_STATES[1:], strict=True):
            for ensemble, line, face, label in (
                ("True", "--", "white", "temporal ensembling"),
                ("False", "-", colour, "no ensembling"),
            ):
                chosen = [r for r in (*runs, *one) if r["ss"] == ss and r["ensemble"] == ensemble]
                x, y, err = _curve(chosen, lambda r: float(r["Ta"]))
                ax.errorbar(
                    x,
                    y,
                    err,
                    color=colour,
                    linestyle=line,
                    marker="o",
                    markerfacecolor=face,
                    label=label,
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 12], ["1", "2", "4", "8", "12"])
            ax.set_ylim(0, 102)
            ax.set_title(ss if ss != "SS6" else "SS6 (not trained on)", size=10)
            ax.set_xlabel("$T_a$")
        axes[0].set_ylabel("successful landings (%)")
        axes[0].legend(loc="lower left")
        fig.savefig(path, dpi=160)
        plt.close(fig)

"""Result tables from ``results/episodes.parquet``, one row per flown episode."""

from __future__ import annotations

import csv
import gzip
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ila.eval import stats
from ila.eval.matrix import Job

OUTCOMES: Final[tuple[str, ...]] = (
    "success",
    "off_pad",
    "hard_landing",
    "bounce",
    "crash",
    "timeout",
)
SEA_STATES: Final[tuple[str, ...]] = ("SS3", "SS4", "SS5", "SS6")

ARM_LABELS: Final[dict[str, str]] = {
    "bc_state": "`bc_state`: BC on the teacher's 25-d state",
    "bc": "`bc`: BC, 1000 demonstrations",
    "bc_matched": "`bc_matched`: BC, 2000 demonstrations",
    "bc_dart": "`bc_dart`: BC with DART, 1000",
    "bc_dagger": "`bc_dagger`: BC with DAgger, 2000",
    "dp": "`dp`: Diffusion Policy, 1000",
    "modular": "`modular`: state estimator + teacher",
    "ppo": "Teacher: PPO on the 25-d state",
    "pid_feedforward": "PID with ship-motion feedforward",
    "pid_track_descend": "PID, track and descend",
    "oracle_gated": "PID, gated on future deck motion",
}
BASELINES: Final[tuple[str, ...]] = ("ppo", "pid_feedforward", "pid_track_descend", "oracle_gated")

# What identifies a flight setting, besides the episode.
SETTING: Final[tuple[str, ...]] = (
    "tag",
    "arm",
    "list",
    "ss",
    "Ta",
    "K",
    "ensemble",
    "appearance_shift",
    "delay",
)


def episode_records(job: Job, rows_file: Path) -> Iterable[dict[str, Any]]:
    """Reduce one job's rows to what the tables need."""
    ta, k, ensemble = job.inference or (None, None, None)
    with gzip.open(rows_file, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            yield {
                "tag": job.tag,
                "arm": job.arm,
                "seed": job.seed,
                "list": job.list_name,
                "ss": r["ss"],
                "index": int(r["index"]),
                "Ta": ta,
                "K": k,
                "ensemble": ensemble,
                "appearance_shift": job.appearance_shift,
                "delay": job.delay,
                "outcome": r["outcome"],
                "time_to_touchdown_s": float(r["time_to_touchdown_s"]),
                "tunnelled": r["tunnelled"] == "True",
            }


def write_episodes(records: Iterable[Mapping[str, Any]], path: Path) -> None:
    """Write episode records as parquet."""
    table = pa.Table.from_pylist(list(records))
    pq.write_table(table, path, compression="zstd", compression_level=19)


class Episodes:
    """Outcome matrices ``(seeds, episodes)`` by flight setting."""

    def __init__(self, table: pa.Table) -> None:
        self.table = table

    @classmethod
    def read(cls, path: Path) -> Episodes:
        """Read ``episodes.parquet``."""
        return cls(pq.read_table(path))

    def select(self, **setting: Any) -> pa.Table:
        """Rows of one setting, sorted by seed and episode."""
        mask = None
        for key, value in setting.items():
            column = self.table[key]
            this = pc.is_null(column) if value is None else pc.equal(column, value)
            this = pc.fill_null(this, False)
            mask = this if mask is None else pc.and_(mask, this)
        return self.table.filter(mask).sort_by([("seed", "ascending"), ("index", "ascending")])

    def matrix(self, column: str = "success", **setting: Any) -> npt.NDArray[np.float64]:
        """One column (or ``success``) as float64 ``(seeds, episodes)``."""
        rows = self.select(**setting)
        if rows.num_rows == 0:
            raise ValueError(f"no episodes for {setting}")
        if column == "success":
            values = np.asarray(rows["outcome"].to_pylist()) == "success"
        else:
            values = np.asarray(rows[column])
        n_seeds = len(set(rows["seed"].to_pylist()))
        return values.astype(np.float64).reshape(n_seeds, -1)

    def core(self, arm: str, ss: str, column: str = "success") -> npt.NDArray[np.float64]:
        """The ``id`` list at the standard setting."""
        tag = "baseline" if arm in (*BASELINES, "T_mix") else "core"
        if tag == "core" and self.select(tag=tag, arm=arm).num_rows == 0:
            tag = "ablation"
        return self.matrix(column, tag=tag, arm=arm, list="id", ss=ss)


def success_table(ep: Episodes) -> list[dict[str, Any]]:
    """Success of every setting: IQM over seeds, or the rate of a single-seed baseline."""
    settings = ep.table.select(list(SETTING)).group_by(list(SETTING), use_threads=False)
    out = []
    for setting in settings.aggregate([]).to_pylist():
        if setting["arm"] == "T_mix":
            continue
        success = ep.matrix(**setting)
        n_s, n_e = success.shape
        k = int(success.sum())
        est = stats.wilson(k, n_e) if setting["tag"] == "baseline" else stats.iqm(success)
        rows = ep.select(**setting)
        outcomes = Counter(rows["outcome"].to_pylist())
        tunnelled = pc.and_(rows["tunnelled"], pc.equal(rows["outcome"], "success"))
        out.append(
            {
                **setting,
                "n_seeds": n_s,
                "n_episodes": n_e,
                "success": est.estimate,
                "ci_lo": est.lo,
                "ci_hi": est.hi,
                "mean": k / success.size,
                "seed_min": success.mean(axis=1).min(),
                "seed_max": success.mean(axis=1).max(),
                **{f"n_{o}": outcomes[o] for o in OUTCOMES},
                "n_success_tunnelled": pc.sum(tunnelled).as_py(),
            }
        )
    return out


def contrast_table(ep: Episodes) -> list[dict[str, Any]]:
    """Paired differences on the ``id`` list (success rates; touchdown times for the last row)."""
    out: list[dict[str, Any]] = []

    def add(name: str, ss: str, est: stats.Interval, unit: str = "success rate") -> None:
        out.append({"contrast": name, "ss": ss, **vars(est), "unit": unit})

    for a, b in (("bc_dagger", "bc_matched"), ("bc_dart", "bc")):
        for ss in ("SS5", "SS6"):
            add(f"{a} - {b}", ss, stats.paired(ep.core(a, ss), ep.core(b, ss)))
    # Seed 0 of bc_dart is also the run that chose the noise level.
    for ss in ("SS5", "SS6"):
        rest = ep.core("bc_dart", ss)[1:]
        add("bc_dart without seed 0 - bc", ss, stats.paired(rest, ep.core("bc", ss)))
    p, i, d = stats.gaps(ep.core("bc_state", "SS6"), ep.core("bc", "SS6"), ep.core("ppo", "SS6"))
    add("perception gap: bc_state - bc", "SS6", p)
    add("imitation gap: teacher - bc_state", "SS6", i)
    add("perception gap - imitation gap", "SS6", d)
    for ss in ("SS5", "SS6"):
        add("modular - teacher", ss, stats.paired(ep.core("modular", ss), ep.core("ppo", ss)))
    one = ep.matrix(tag="dp_Ta", arm="dp", ss="SS6", Ta=1, ensemble=False)
    add("dp, Ta = 1 - Ta = 8", "SS6", stats.same_runs(one, ep.core("dp", "SS6")))
    for arm in ("bc_dagger", "dp"):
        for ss in ("SS4", "SS5", "SS6"):
            delayed = ep.matrix(tag="latency", arm=arm, ss=ss)
            steps = ep.select(tag="latency", arm=arm, ss=ss)["delay"][0].as_py()
            name = f"{arm}, delayed by {steps} step{'s' if steps > 1 else ''} - synchronous"
            add(name, ss, stats.same_runs(delayed, ep.core(arm, ss)))
    times = [ep.core(a, "SS4", "time_to_touchdown_s") for a in ("bc_mix", "dp_mix", "T_mix")]
    add(
        "bc_mix - dp_mix, W1 distance of touchdown times to the demonstrators'",
        "SS4",
        stats.wasserstein_contrast(*times),
        "s",
    )
    return out


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Write rows as CSV, floats with 6 significant digits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(rows[0])
        for row in rows:
            writer.writerow(
                [
                    "" if v is None else f"{v:.6g}" if isinstance(v, float) else v
                    for v in row.values()
                ]
            )


def id_table(success: Sequence[Mapping[str, Any]]) -> str:
    """The headline table in Markdown: success (%) on the ``id`` list by sea state."""
    cells = {
        (r["arm"], r["ss"]): r
        for r in success
        if r["list"] == "id" and r["tag"] in ("core", "baseline")
    }
    lines = ["| Policy | " + " | ".join(SEA_STATES) + " |", "| --- |" + " --- |" * 4]
    for arm, label in ARM_LABELS.items():
        rates = [cells[(arm, ss)] for ss in SEA_STATES]
        text = [
            f"{100 * r['success']:.1f} [{100 * r['ci_lo']:.1f}, {100 * r['ci_hi']:.1f}]"
            for r in rates
        ]
        lines.append(f"| {label} | " + " | ".join(text) + " |")
    return "\n".join(lines) + "\n"

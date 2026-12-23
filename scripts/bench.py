"""Export bc_dagger and dp to ONNX, check parity, time them, and derive the control delay.

Stages, in order: export, open-loop, closed-loop, latency. Each writes a CSV to results/latency/;
latency also writes delay.json, which the latency jobs of evaluate.py read.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ila import rld_adapter
from ila.deploy import latency, parity
from ila.deploy.backends import make_backend
from ila.deploy.export import export_all
from ila.deploy.settings import REFERENCE, BenchSettings, load_settings

STAGES = ("export", "open-loop", "closed-loop", "latency")


def write_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
            print("  ", dict(row), flush=True)


def passed(path: Path) -> dict[tuple[str, str], bool]:
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["arm"], r["provider"]): r["pass"] == "True" for r in csv.DictReader(f)}


def run_open_loop(s: BenchSettings, weights: Path, work: Path, out: Path) -> None:
    nets = parity.load_nets(weights, s)
    if not (work / "reference.npz").is_file():
        inputs = parity.record_inputs(s, workers=s.workers_cpu)
        parity.compute_reference(nets, *inputs, s).save(work / "reference.npz")
    ref = parity.Reference.load(work / "reference.npz")
    limits = {"bc_dagger": s.action_max_abs, "dp": s.eps_max_abs}
    rows = []
    for provider in (p for p in s.providers if p != REFERENCE):
        gaps = parity.open_loop(make_backend(provider, nets, work, threads=s.threads), ref)
        for arm, gap in gaps.items():
            rows.append(
                {
                    "arm": arm,
                    "provider": provider,
                    "n_inputs": len(ref.images),
                    "max_abs_difference": gap,
                    "bound": limits[arm],
                    "pass": gap <= limits[arm],
                }
            )
    write_table(out / "open_loop.csv", rows)


def run_closed_loop(s: BenchSettings, weights: Path, work: Path, out: Path) -> None:
    ok = passed(out / "open_loop.csv")
    rows = []
    for arm, seed in s.arm_seeds.items():
        path = weights / f"{arm}_s{seed}.pt"
        reference = parity.fly_select(path, REFERENCE, work, s)
        for provider in s.providers:
            if provider != REFERENCE and not ok[(arm, provider)]:
                continue
            flown = (
                reference if provider == REFERENCE else parity.fly_select(path, provider, work, s)
            )
            counts = parity.count_flips(flown, reference)
            rows.append(
                {
                    "arm": arm,
                    "provider": provider,
                    **counts,
                    "pass": counts["flips"] <= s.closed_loop_max_flips,
                }
            )
    write_table(out / "closed_loop.csv", rows)


def run_latency(s: BenchSettings, weights: Path, work: Path, out: Path) -> None:
    ok = passed(out / "open_loop.csv")
    rows = []
    for provider in s.providers:
        for row in latency.latency_rows(s):
            arm = latency.row_arm(row)
            if provider == REFERENCE or ok[(arm, provider)]:
                times = latency.measure_in_child(row, provider, weights, work)
                rows.append({"row": row, "arm": arm, "provider": provider, **times})
    write_table(out / "latency.csv", rows)
    write_delay(s, out)


def write_delay(s: BenchSettings, out: Path) -> None:
    with (out / "latency.csv").open(newline="", encoding="utf-8") as f:
        p99 = {
            (r["arm"], r["provider"]): float(r["p99_ms"])
            for r in csv.DictReader(f)
            if r["row"] in latency.E2E_ROWS.values()
        }
    arms = latency.choose_delays(s, p99, passed(out / "closed_loop.csv"))
    record = {"control_period_ms": s.control_period_ms, "arms": arms}
    (out / "delay.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "stages", nargs="*", default=STAGES, metavar="stage", help=f"default: {' '.join(STAGES)}"
    )
    parser.add_argument("--providers", nargs="+", default=None, help="default: all in bench.yaml")
    parser.add_argument("--weights", type=Path, default=None, help="default: configs/paths.yaml")
    parser.add_argument(
        "--work",
        type=Path,
        default=rld_adapter.REPO_ROOT / "artifacts" / "deploy",
        help="graphs and parity inputs",
    )
    parser.add_argument("--out", type=Path, default=rld_adapter.REPO_ROOT / "results" / "latency")
    args = parser.parse_args()
    if unknown := set(args.stages) - set(STAGES):
        parser.error(f"unknown stages {sorted(unknown)}")

    s = load_settings()
    if args.providers is not None:
        s = s.with_providers(args.providers)
    weights = args.weights or rld_adapter.load_paths()["weights"]
    if "export" in args.stages:
        for path in export_all(parity.load_nets(weights, s), s, args.work):
            print(path)
    if "open-loop" in args.stages:
        run_open_loop(s, weights, args.work, args.out)
    if "closed-loop" in args.stages:
        run_closed_loop(s, weights, args.work, args.out)
    if "latency" in args.stages:
        run_latency(s, weights, args.work, args.out)


if __name__ == "__main__":
    main()

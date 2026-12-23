"""Collect a demonstration set into <data_root>/demos/<name>.h5."""

from __future__ import annotations

import argparse
from pathlib import Path

from ila import rld_adapter
from ila.data import collect


def main() -> None:
    collections = collect.load_collections()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names",
        nargs="+",
        choices=sorted(collections),
        metavar="name",
        help=f"one or more of: {', '.join(sorted(collections))}",
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=None, help="first N episodes only")
    parser.add_argument("--data-root", type=Path, default=None, help="default: configs/paths.yaml")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing store")
    args = parser.parse_args()

    data_root = args.data_root or rld_adapter.load_paths()["data_root"]
    for name in args.names:
        collect.run_collection(
            collections[name],
            data_root / "demos" / f"{name}.h5",
            workers=args.workers,
            limit=args.limit,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

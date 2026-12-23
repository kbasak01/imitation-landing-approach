"""Draw the selection list and the demonstration lists into splits/."""

from __future__ import annotations

import argparse
from pathlib import Path

from ila.data import episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=episodes.SPLITS_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = episodes.load_splits_config()
    lists = {episodes.SELECT_NAME: episodes.select_rows(cfg, workers=args.workers)}
    sizes = sorted(set(cfg.collection_sizes.values()))
    rows = episodes.demo_rows(cfg, sizes[-1], workers=args.workers)
    for n in sizes:
        lists[episodes.demo_list_name(n, cfg.demo_stream)] = rows[:n]
    for name, listed in lists.items():
        path = episodes.write_split(name, listed, args.out)
        print(f"{path}: {len(listed)} episodes")


if __name__ == "__main__":
    main()

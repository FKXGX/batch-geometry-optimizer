"""Fresh, wider validation-only tuning on the modern suite. Preserve failed trials."""

import argparse
import json
import random
from pathlib import Path

import torch

from modern import EXTEND, PILOT, load, train
from protocol import GRID, selection


def run(dest, device, extend):
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng = random.Random(92113)
    prev = None
    with path.open("x") as out:
        for c in EXTEND if extend else PILOT:
            if c[1] != prev:
                dataset = load(c[1])
            prev = c[1]

            def jobs(items, split):
                rng.shuffle(items)
                rows = []
                for k, s, r in items:
                    row = train(c, dataset, device, k, s, r, split)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    rows.append(row)
                return rows

            tuning = jobs(
                [(k, s, r) for k in GRID for s in (1201, 1202) for r in GRID[k]], "tune"
            )
            best = {k: selection(tuning, k) for k in GRID}
            print(c, best, flush=True)
            jobs([(k, s, best[k]) for k in GRID for s in (1211, 1212, 1213)], "eval")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--extend", action="store_true")
    a = p.parse_args()
    run(a.dest, a.device, a.extend)

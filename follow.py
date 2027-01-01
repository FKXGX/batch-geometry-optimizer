"""Exploratory follow-up fixed after KMNIST short-run table. Independent seeds, same test cases."""

import json
import random
import sys
from pathlib import Path

import numpy as np

import core as C

old = C.direction


def extra(x, d, k, j):
    if k == "weak_hidden":
        k = "weak" if j != 2 else "input"
    return old(x, d, k, j)


def run(dest):
    C.direction = extra
    C.N = 384
    methods = [
        "input",
        "joint",
        "weak",
        "weak_hidden",
        "hidden",
        "adamw",
        "muon",
        "norm",
    ]
    rng = random.Random(384)
    with Path(dest).open("x") as out:

        def jobs(a):
            rng.shuffle(a)
            for s, k, r in a:
                row = C.trial(s, k, r, "steps", "long")
                row["split"] = "tune" if s < 910 else "eval"
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                yield row

        tune = list(
            jobs(
                [
                    (s, k, r)
                    for s in (892, 893)
                    for k in methods
                    for r in C.RATES.get(k, C.RATES["input"])
                ]
            )
        )

        def score(k, r):
            v = [a for a in tune if a["method"] == k and a["lr"] == r]
            return -np.mean([a["acc"] for a in v]), np.mean([a["loss"] for a in v]), r

        rates = {
            k: min(score(k, r) for r in C.RATES.get(k, C.RATES["input"]))[2]
            for k in methods
        }
        print(rates, flush=True)
        list(jobs([(s, k, rates[k]) for s in range(940, 960) for k in methods]))


if __name__ == "__main__":
    run(sys.argv[1])

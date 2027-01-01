"""Language duration follow-up. Freeze rates using only the 256-step validation rows."""

import json
import random
import sys
from pathlib import Path

from modern import load, torch, train


def run(src, dest, device="cpu", mode="current"):
    rows = [json.loads(line) for line in Path(src).read_text().splitlines()]
    grid = [a for a in rows if a["net"] == "lm" and a["split"] == "tune"]
    if len(grid) != 14:
        raise ValueError("incomplete search")
    best = {
        k: min((a["loss"], -a["acc"], a["lr"]) for a in grid if a["method"] == k)[2]
        for k in sorted({a["method"] for a in grid})
    }
    jobs = [(k, s, best[k]) for k in best for s in (1111, 1112, 1113)]
    random.Random(4809).shuffle(jobs)
    torch.set_num_threads(1)
    corpus = load(0)
    with Path(dest).open("x") as out:
        for k, s, r in jobs:
            record = train(
                ("lm", 0, 112, 16, 1024),
                corpus,
                device,
                k,
                s,
                r,
                "eval",
                historical=mode == "historical",
            )
            print(json.dumps(record, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

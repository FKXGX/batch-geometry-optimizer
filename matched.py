"""Fill the six missing cells. Run with the rc.1 implementation for exact replay."""

import json
import random
import sys
from pathlib import Path

import torch

from modern import EXTEND, load, train


def run(dest):
    torch.set_num_threads(1)
    jobs = [
        (k, s, lr)
        for k, lr in [("input", 0.016), ("joint", 0.004)]
        for s in range(1411, 1414)
    ]
    random.Random(3317).shuffle(jobs)
    data = load(0)
    with Path(dest).open("x") as out:
        for job in jobs:
            record = train(EXTEND[-1], data, "cpu", *job, "eval")
            print(json.dumps(record, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

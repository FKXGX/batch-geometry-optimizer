"""Standalone cost probes, never used to set training scores."""

import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

import core as C


def measure(out):
    for k in C.MAIN:
        w = C.L.init("proxy", 77)
        mem = C.L.state(w, k)
        x = np.random.default_rng(974).normal(size=(64, 196)).astype("f")
        y = np.arange(64) % 10

        def step(t):
            C.step(w, C.L.model(w, x, y)[1], mem, k, t, 0.001)

        step(1)
        tracemalloc.start()
        step(2)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            json.dumps(dict(method=k, traced_peak=peak, model_flops=C.work(k))),
            file=out,
        )
    import torch

    from geometry import filtered

    torch.set_num_threads(1)
    torch.manual_seed(540)
    for n, i, o in [(64, 196, 128), (257, 16, 16), (1024, 16, 16), (3136, 16, 16)]:
        x = torch.randn(n, i)
        d = torch.randn(n, o)
        row = dict(n=n, i=i, o=o)
        for route in ["feature", "sample"]:
            r = filtered(x, d, route=route)
            times = []
            for _ in range(3 if n > 1000 else 9):
                start = time.perf_counter()
                filtered(x, d, route=route)
                times.append(time.perf_counter() - start)
            row[route] = times
            if route == "feature":
                ref = r
        row["relative"] = float((ref - r).norm() / r.norm())
        print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        measure(out)

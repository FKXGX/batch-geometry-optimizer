"""Equal training-time rate search on both wider CPU architectures."""

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from geometry import UnsupportedGradientError
from modern import EXTEND, ResNet, Suite, Transformer, batch, evaluate, load, train
from protocol import GRID, selection


def tune(c, dataset, k, seed, lr, budget=1.0):
    net, n, w, b, h = c
    (data, val, _), classes = dataset
    torch.manual_seed(seed)
    lm = not n
    model = Transformer(classes, w, True) if lm else ResNet(classes, w)
    opt = Suite(model, k, lr)
    ix = torch.randint(
        len(data) - 32 if lm else len(data[0]),
        (10000, b),
        generator=torch.Generator().manual_seed(seed + 5000),
    )
    elapsed = 0.0
    row = dict(
        net=net,
        n=n,
        width=w,
        batch=b,
        horizon=h,
        device="cpu",
        method=k,
        seed=seed,
        lr=lr,
        split="tune",
        budget=budget,
    )
    completed = 0
    try:
        for t, idx in enumerate(ix, 1):
            start = time.perf_counter()
            try:
                x, y = batch(data, idx, lm, "cpu")
                opt.clear()
                loss = F.cross_entropy(model(x).reshape(-1, classes), y.reshape(-1))
                if not torch.isfinite(loss):
                    raise FloatingPointError("loss")
                loss.backward()
                opt.step(lr * (0.55 + 0.45 * math.cos(math.pi * elapsed / budget)))
            finally:
                elapsed += time.perf_counter() - start
            completed += 1
            if elapsed >= budget:
                break
        else:
            raise RuntimeError("index guard")
        acc, ce = evaluate(model, val, lm, "cpu", 64 if lm else 640)
        if not math.isfinite(ce):
            raise FloatingPointError("validation")
        row.update(acc=acc, loss=ce)
    except (
        FloatingPointError,
        torch.linalg.LinAlgError,
        UnsupportedGradientError,
        torch.cuda.OutOfMemoryError,
    ) as e:
        row.update(acc=0.0, loss=50.0, failure=str(e) or type(e).__name__)
    finally:
        opt.close()
    return dict(
        **row,
        steps=completed,
        attempted_steps=t,
        completed_steps=completed,
        seconds=elapsed,
    )


def main(path):
    torch.set_num_threads(1)
    rng = random.Random(510)
    with Path(path).open("x") as out:
        for c in EXTEND:
            ds = load(c[1])
            net, n, w, b, _ = c
            for k in GRID:
                torch.manual_seed(101)
                x = torch.randn(b, 3, 32, 32) if n else torch.randint(ds[1], (b, 32))
                m = ResNet(n, w) if n else Transformer(ds[1], w, True)
                opt = Suite(m, k, 0.001)
                opt.clear()
                m(x).square().mean().backward()
                opt.step(0.001)
                opt.close()
            jobs = [(k, s, r) for k in GRID for s in (1401, 1402) for r in GRID[k]]
            rng.shuffle(jobs)
            tuning = []
            for job in jobs:
                row = tune(c, ds, *job)
                tuning.append(row)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
            best = {k: selection(tuning, k, (1401, 1402)) for k in GRID}
            print(c, best, flush=True)
            jobs = [(k, s, best[k]) for k in GRID for s in (1411, 1412, 1413)]
            rng.shuffle(jobs)
            for job in jobs:
                r = train(c, ds, "cpu", *job, "eval")
                print(json.dumps(r, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

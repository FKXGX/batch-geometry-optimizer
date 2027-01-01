"""One-worker mechanism benchmark. Run from repository root in a fresh destination."""

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

from v1 import lab as L

B = 64
N = 96
MAIN = ["norm", "input", "joint", "adamw", "sgd", "muon", "sep"]
EXTRA = ["weak", "strong", "permute", "restore", "diagonal", "head", "hidden", "error"]
SEEDS = range(910, 930)
RATES = {m: [0.001, 0.0025, 0.005, 0.01] for m in MAIN}
RATES.update(sgd=[0.01, 0.03, 0.1, 0.3], muon=[0.01, 0.025, 0.05, 0.1])
DIMS = list(zip(L.dims["proxy"], L.dims["proxy"][1:]))


def work(k):
    # Leading dense arithmetic only. Product 2mkn. LU 2n³/3, solve 2n²r.
    cost = 0
    for j, (i, o) in enumerate(DIMS):
        cost += 2 * B * i * o * (2 + (j > 0))  # forward, raw or replaced gradient, dX
        if k in ["input", "joint", "sep"]:
            cost += 2 * B**2 * (i + o) + 2 * B**3 / 3
            if k == "joint":
                cost += 2 * B**2 * o
            if k == "sep":
                cost += 2 * B * o**2 + 2 * o**3 / 3 + 2 * o**2 * i
        if k == "muon" and j < len(DIMS) - 1:
            a = min(i, o)
            cost += 5 * (4 * a * i * o + 2 * a**3)
    return cost


def gram(x):
    a = x @ x.T
    return a * (len(x) / (np.trace(a) + 1e-20))


def direction(x, d, k, j):
    if k == "norm":
        return x.T @ d
    if k in ("head", "hidden"):
        k = "joint" if (j == 2) == (k == "head") else "input"
    eye = L.eye(len(x))
    if k == "error":
        return x.T @ np.linalg.solve(eye + gram(d), d)
    p = eye + gram(x)
    if k in ("input", "sep", "restore", "diagonal"):
        u = np.linalg.solve(p, d)
        r = x.T @ u
        if k == "input":
            return r
        q = d.T @ (d if k == "sep" else u) * (len(d) / (np.vdot(d, d) + 1e-20))
        if k == "diagonal":
            return r / (1 + q.diagonal())
        t = np.linalg.solve(L.eye(len(q)) + q.T, r.T).T
        if k == "sep":
            return t
        return t * (
            np.linalg.norm(r, axis=0) / np.maximum(np.linalg.norm(t, axis=0), 1e-15)
        )
    lam = {"weak": 0.1, "strong": 4.0, "joint": 1.0, "permute": 1.0}[k]
    h = gram(np.roll(d, 1, axis=0) if k == "permute" else d)
    return x.T @ np.linalg.solve(p + lam * h, d)


def step(w, f, mem, k, t, lr):
    if k in ("muon", "adamw"):
        L.update(w, f, mem, k, t, lr)
        return
    for j, ((x, d), p, m) in enumerate(zip(f, w, mem[0], strict=True)):
        if k == "sgd":
            m *= 0.9
            m += x.T @ d + 0.01 * p  # torch.optim.SGD with L2
            p -= lr * m
        else:
            r = direction(x, d, k, j)
            m *= 0.9
            m += 0.1 * r
            z = 0.7 * m + 0.3 * r
            p *= 1 - 0.01 * lr
            p -= lr * z / np.sqrt((z * z).mean(0) + 1e-16)


def trial(seed, k, lr, budget, mode):
    (x, y), val, test = L.load("kmnist", "proxy", seed >= 910)
    w = L.init("proxy", seed)
    mem = L.state(w, k)
    cost = work(k) if k in MAIN else None
    n = int(N * work("joint") / cost + 1e-7) if budget == "compute" else N
    wall = budget == "wall"
    ids = L.rng(7000 + seed).integers(len(x), size=(10000 if wall else n, B))
    if mode == "duplicate":
        ids[:, B // 2 :] = ids[:, : B // 2]
    sec = 0.0
    curve = []
    row = dict(
        seed=seed,
        method=k,
        lr=lr,
        budget=budget,
        mode=mode,
        split="eval" if test else "tune",
        state=sum(a.nbytes for a in [*mem[0], *mem[1].values()]),
    )
    t = 0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for t, ix in enumerate(ids, 1):
                start = time.perf_counter()
                frac = sec / 0.20 if wall else (t - 1) / (n - 1)
                rate = lr * (0.55 + 0.45 * math.cos(math.pi * frac))
                loss, f = L.model(w, x[ix], y[ix])
                if not math.isfinite(loss) or loss > 45:
                    raise FloatingPointError("train CE")
                step(w, f, mem, k, t, rate)
                sec += time.perf_counter() - start
                if wall:
                    if sec >= 0.20:
                        break
                elif t in {round(n * a / 4) for a in range(1, 5)}:
                    curve.append([t, *L.assess(w, val), sec])
            if wall:
                if sec < 0.2:
                    raise RuntimeError("insufficient index stream")
                curve.append([t, *L.assess(w, val), sec])
            acc, loss = L.assess(w, test) if test else curve[-1][1:3]
            if not np.isfinite(loss):
                raise FloatingPointError("evaluation")
            row.update(acc=acc, loss=loss)
    except (FloatingPointError, np.linalg.LinAlgError) as e:
        row.update(failure=str(e), acc=0.0, loss=50.0)
    return dict(
        **row, steps=t, seconds=sec, curve=curve, flops=t * cost if cost else None
    )


def run(dest):
    rng = random.Random(92173)
    with Path(dest).open("x") as out:

        def execute(jobs):
            rng.shuffle(jobs)
            rows = []
            for job in jobs:
                r = trial(*job)
                print(json.dumps(r, allow_nan=False), file=out, flush=True)
                rows.append(r)
            return rows

        for budget in ("steps", "compute", "wall"):
            tune = execute(
                [
                    (s, k, r, budget, "main")
                    for s in (890, 891)
                    for k in MAIN
                    for r in RATES[k]
                ]
            )

            def score(k, r):
                a = [z for z in tune if z["method"] == k and z["lr"] == r]
                return (
                    -np.mean([z["acc"] for z in a]),
                    np.mean([z["loss"] for z in a]),
                    r,
                )

            best = {k: min(score(k, r) for r in RATES[k])[2] for k in MAIN}
            print(budget, best, flush=True)
            execute([(s, k, best[k], budget, "main") for s in SEEDS for k in MAIN])
            if budget == "steps":
                lr = best["input"]
                for mode, methods in [
                    ("matched", ["input", "joint", "norm", *EXTRA]),
                    ("duplicate", ["input", "joint", "norm"]),
                ]:
                    execute([(s, k, lr, budget, mode) for s in SEEDS for k in methods])


if __name__ == "__main__":
    run(sys.argv[1])

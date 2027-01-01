"""One-layer counterfactuals from shared input-only states. No test labels used."""

import json
import math
import sys
from pathlib import Path

import numpy as np

from core import SEEDS, B, L, N, gram, step


def cosine(x, y):
    return float(np.vdot(x, y) / max(1e-30, np.linalg.norm(x) * np.linalg.norm(y)))


def probe(w, mem, j, x, d, val, rate):
    x, d = x.astype("d"), d.astype("d")
    a, h = gram(x), gram(d)
    p = np.eye(len(x)) + a
    u = np.linalg.solve(p, d)
    q = d.T @ u * len(d) / max(1e-30, np.vdot(d, d))
    r = x.T @ u
    t = r @ np.linalg.solve(np.eye(len(q)) + q, np.eye(len(q)))

    def sim(g):
        v = np.sqrt(g.diagonal().clip(1e-25))
        return (g / np.outer(v, v))[np.triu_indices(len(g), 1)]

    xx, dd = sim(a), sim(h)
    g = x.T @ d
    vg = L.model(w, *val)[1][j]
    target = vg[0].T @ vg[1]
    result = dict(
        conflict=np.mean(xx * dd < 0),
        input_sim=np.mean(abs(xx)),
        error_sim=np.mean(abs(dd)),
        grad_sim=np.mean(xx * dd),
        cond_input=np.linalg.cond(p),
        cond_joint=np.linalg.cond(p + h),
        effective_rank=np.trace(q) ** 2 / max(np.vdot(q, q), 1e-30),
        peak=np.linalg.eigvalsh(q)[-1],
        attenuation=1 - np.linalg.norm(t) / max(np.linalg.norm(r), 1e-30),
        rotation=1 - cosine(t, r),
        dot_gain=cosine(t, target) - cosine(r, target),
    )
    for label, z in [("norm", g), ("input", r), ("joint", t)]:
        v = 0.63 * mem[0][j] + 0.37 * z
        delta = v / np.sqrt((v * v).mean(0) + 1e-16)
        trial = w.copy()
        trial[j] = w[j] * (1 - 0.01 * rate) - rate * delta
        result[label] = L.assess(trial, val)[1]
        result["align_" + label] = cosine(delta, target)
    result["benefit"] = result["input"] - result["joint"]
    result["input_gain"] = result["norm"] - result["input"]
    return {k: float(v) for k, v in result.items()}


def main(src, dest):
    lr = next(
        r["lr"]
        for r in map(json.loads, Path(src).read_text().splitlines())
        if r["split"] == "eval" and r["method"] == "input" and r["budget"] == "steps"
    )
    (x, y), val, _ = L.load("kmnist", "proxy")
    with Path(dest).open("x") as out:
        for seed in SEEDS:
            w = L.init("proxy", seed)
            mem = L.state(w, "input")
            for t, ix in enumerate(L.rng(7000 + seed).integers(len(x), size=(N, B)), 1):
                rate = lr * (0.55 + 0.45 * math.cos(math.pi * (t - 1) / (N - 1)))
                loss, f = L.model(w, x[ix], y[ix])
                if t in (1, 24, 48, 96):
                    for j, (a, d) in enumerate(f):
                        stats = probe(
                            w, mem, j, a, d, tuple(z[:384] for z in val), rate
                        )
                        print(
                            json.dumps(
                                dict(seed=seed, step=t, layer=j, **stats),
                                allow_nan=False,
                            ),
                            file=out,
                        )
                step(w, f, mem, "input", t, rate)


if __name__ == "__main__":
    main(*sys.argv[1:])

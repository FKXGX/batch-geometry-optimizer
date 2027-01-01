"""Exploratory post-hoc calibration and time-varying error weight on the shared-rate paths."""

import json
import math
import sys
from pathlib import Path

import numpy as np

from core import SEEDS, B, L, N, step


def logprob(z, inv):
    z = z * inv
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return z - np.log(e.sum(1, keepdims=True))


def temperature(z, y):
    # Convex NLL in inverse temperature. Derivative = model expectation - true logit.
    lo, hi = 0.05, 5.0
    true = z[np.arange(len(y)), y].mean()
    for _ in range(32):
        inv = (lo + hi) / 2
        if (np.exp(logprob(z, inv)) * z).sum(1).mean() > true:
            hi = inv
        else:
            lo = inv
    return 2 / (lo + hi)


def score(z, y, inv):
    log = logprob(z, inv)
    correct = z.argmax(1) == y
    confidence = np.exp(log.max(1))
    idx = np.minimum((confidence * 15).astype(int), 14)
    ece = np.abs(np.bincount(idx, weights=confidence - correct)).sum() / len(z)
    return dict(
        loss=-log[np.arange(len(y)), y].mean(),
        ece=ece,
        confidence=confidence.mean(),
        acc=correct.mean(),
    )


def run(src, dest, *, capture=None):
    archive = {
        (a["seed"], a["method"]): a
        for a in map(json.loads, Path(src).read_text().splitlines())
        if a["mode"] == "matched"
    }
    (x, y), val, test = L.load("kmnist", "proxy", True)
    with Path(dest).open("x") as out:
        for seed in SEEDS:
            lr = archive[seed, "input"]["lr"]
            for k in (
                "input",
                "joint",
                "norm",
                "weak",
                "strong",
                "hidden",
                "restore",
                "fade",
                "rise",
            ):
                w = L.init("proxy", seed)
                mem = L.state(w, k)
                for t, ix in enumerate(
                    L.rng(7000 + seed).integers(len(x), size=(N, B)), 1
                ):
                    _, f = L.model(w, x[ix], y[ix])
                    u = (t - 1) / (N - 1)
                    method = (
                        ("input" if (u >= 0.5) == (k == "fade") else "joint")
                        if k in ("fade", "rise")
                        else k
                    )
                    step(
                        w, f, mem, method, t, lr * (0.55 + 0.45 * math.cos(math.pi * u))
                    )

                def logits(pair):
                    return np.vstack(
                        [
                            L.model(w, b)
                            for b in np.array_split(pair[0], len(pair[0]) // 500)
                        ]
                    ).astype("d")

                calibration_logits = logits(val)
                temp = temperature(calibration_logits, val[1])
                z = logits(test)
                if capture is not None:
                    capture(seed, k, w, calibration_logits, val[1], z, test[1])
                raw = score(z, test[1], 1.0)
                fitted = score(z, test[1], 1 / temp)
                if (seed, k) in archive:
                    for m in ["acc", "loss"]:
                        if abs(raw[m] - archive[seed, k][m]) > 1e-6:
                            raise ValueError((seed, k, m))
                print(
                    json.dumps(
                        dict(
                            method=k,
                            seed=seed,
                            lr=lr,
                            temperature=temp,
                            **raw,
                            **{"scaled_" + a: v for a, v in fitted.items()},
                        ),
                        allow_nan=False,
                    ),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    run(*sys.argv[1:])

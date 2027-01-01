"""Frozen-rate replication on MNIST and USPS. Reserve a fresh calibration subset."""

import json
import math
import sys
from pathlib import Path

import numpy as np

import calibration as T
from core import B, L, N, step


def run(src, dest, usps=False, *, capture=None):
    old = map(json.loads, Path(src).read_text().splitlines())
    rates = {
        z["method"]: z["lr"]
        for z in old
        if z["budget"] == "steps" and z["mode"] == "main" and z["split"] == "eval"
    }
    if usps:
        import bz2

        from datasets import verified

        def read(name, n):
            x = np.zeros((n, 256), dtype="f")
            y = np.empty(n, dtype=int)
            with bz2.open(verified(name)) as f:
                for j, line in enumerate(f):
                    label, *cols = line.split()
                    y[j] = int(label) - 1
                    for col in cols:
                        i, z = col.split(b":")
                        x[j, int(i) - 1] = float(z)
            if j + 1 != n or set(y) != set(range(10)):
                raise ValueError("bad USPS")
            return x, y

        raw, labels = read("usps.bz2", 7291)
        tx, ty = read("usps.t.bz2", 2007)
        perm = L.rng(1993).permutation(len(raw))
        train = raw[perm[:6000]]
        mu, sd = train.mean(), train.std()
        x, y = (train - mu) / sd, labels[perm[:6000]]
        val = ((raw[perm[6000:]] - mu) / sd, labels[perm[6000:]])
        test = ((tx - mu) / sd, ty)
        L.dims["usps"] = [256, 128, 64, 10]
    else:
        (x, y), _, test = L.load("mnist", "proxy", True)
        with np.load("data/mnist.npz") as data:
            raw = data["x_train"]
            ix = L.rng(1993).permutation(len(raw))
            train = raw[ix[:32000]]
            ic = ix[33500:35000]
            calib = (
                raw[ic]
                .reshape(-1, 14, 2, 14, 2)
                .mean((2, 4), dtype="f")
                .reshape(-1, 196)
            )
            val = (
                (calib - float(train.mean())) / float(train.std()),
                data["y_train"][ic],
            )
    with Path(dest).open("x") as out:
        for seed in range(990, 1010) if usps else range(970, 990):
            for k in (
                "input",
                "joint",
                "norm",
                "weak",
                "hidden",
                "adamw",
                "muon",
                "sgd",
                "sep",
            ):
                lr = rates.get(k, rates["input"])
                w = L.init("usps" if usps else "proxy", seed)
                mem = L.state(w, k)
                for t, ix in enumerate(
                    L.rng(7000 + seed).integers(len(x), size=(N, B)), 1
                ):
                    _, f = L.model(w, x[ix], y[ix])
                    step(
                        w,
                        f,
                        mem,
                        k,
                        t,
                        lr * (0.55 + 0.45 * math.cos(math.pi * (t - 1) / (N - 1))),
                    )

                def logits(pair):
                    return np.vstack(
                        [
                            L.model(w, b)
                            for b in np.array_split(pair[0], len(pair[0]) // 500)
                        ]
                    ).astype("d")

                calibration_logits = logits(val)
                temp = T.temperature(calibration_logits, val[1])
                z = logits(test)
                if capture is not None:
                    capture(seed, k, w, calibration_logits, val[1], z, test[1])
                raw = T.score(z, test[1], 1.0)
                fitted = T.score(z, test[1], 1 / temp)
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
    run(*sys.argv[1:3], usps="--usps" in sys.argv)

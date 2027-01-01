"""Frozen, independent CPU transfer. See release/PLAN.md."""

import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

from calibration import score, temperature
from core import MAIN, B, L, N, step
from datasets import verified


def split():
    with zipfile.ZipFile(verified("optdigits.zip")) as f:

        def read(suffix, size):
            a = np.loadtxt(f.open("optdigits." + suffix), delimiter=",", dtype="f")
            if a.shape != (size, 65):
                raise ValueError("unexpected digit file")
            return a[:, :64], a[:, 64].astype(int)

        x, y = read("tra", 3823)
        xt, yt = read("tes", 1797)
    perm = L.rng(1993).permutation(len(x))
    tr = perm[:3200]
    ca = perm[3200:]
    mean, sd = x[tr].mean(), x[tr].std()
    return (
        ((x[tr] - mean) / sd, y[tr]),
        ((x[ca] - mean) / sd, y[ca]),
        ((xt - mean) / sd, yt),
    )


def run(dest, *, capture=None):
    rows = map(json.loads, Path("records/core.jsonl").read_text().splitlines())
    rates = {
        z["method"]: z["lr"]
        for z in rows
        if z["budget"] == "steps" and z["mode"] == "main" and z["split"] == "eval"
    }
    (x, y), cal, test = split()
    L.dims["optical"] = [64, 128, 64, 10]
    with Path(dest).open("x") as out:
        for seed in range(1301, 1321):
            ids = L.rng(7000 + seed).integers(len(x), size=(N, B))
            for k in MAIN + ["weak", "hidden"]:
                lr = rates.get(k, rates["input"])
                w = L.init("optical", seed)
                mem = L.state(w, k)
                for t, ix in enumerate(ids, 1):
                    _, f = L.model(w, x[ix], y[ix])
                    step(
                        w,
                        f,
                        mem,
                        k,
                        t,
                        lr * (0.55 + 0.45 * math.cos(math.pi * (t - 1) / (N - 1))),
                    )
                zc = L.model(w, cal[0]).astype("d")
                temp = temperature(zc, cal[1])
                z = L.model(w, test[0]).astype("d")
                if capture:
                    capture(seed, k, w, zc, cal[1], z, test[1])
                raw = score(z, test[1], 1.0)
                fitted = score(z, test[1], 1 / temp)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            method=k,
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
    run(sys.argv[1])

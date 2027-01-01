"""Replay v2 primary endpoints, then one native CPU cell per baseline. No timing target."""

import argparse
import math

import core as C
from analysis import rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if not math.isfinite(a.tol) or a.tol < 0:
        raise ValueError("tolerance")
    errors = []

    def check(r, z):
        if r.get("failure") != z.get("failure") or r["steps"] != z["steps"]:
            raise ValueError("status")
        for u, v in [(r[k], z[k]) for k in ["loss", "acc"]] + [
            (b[j], c[j])
            for b, c in zip(r["curve"], z["curve"], strict=True)
            for j in (0, 1, 2)
        ]:
            if not math.isfinite(u - v) or abs(u - v) > a.tol:
                raise ValueError((r["method"], r["seed"], u, v))
            errors.append(abs(u - v))

    count = 0
    for r in rows("records", "core"):
        if (r["mode"], r["budget"], r["split"]) != ("main", "steps", "eval") or (
            a.quick and r["seed"] != 910
        ):
            continue
        check(r, C.trial(r["seed"], r["method"], r["lr"], "steps", "main"))
        count += 1
    print(count, "core trials, max abs", max(errors), flush=True)
    from modern import PILOT, load, train

    errors.clear()
    dataset = load(0)
    count = 0
    for r in rows("records", "pilot"):
        if r["net"] == "lm" and r["seed"] == 1101:
            check(
                r,
                train(
                    PILOT[-1],
                    dataset,
                    "cpu",
                    r["method"],
                    1101,
                    r["lr"],
                    "eval",
                    historical=True,
                ),
            )
            count += 1
    print(count, "language trials, max abs", max(errors))


if __name__ == "__main__":
    main()

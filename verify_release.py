"""Verify release sources and records, optionally replay fixed steps without timing."""

import argparse
import json
import math
from pathlib import Path

from analysis import rows
from audit import check, digest


def verify_sources(info, root=Path(".")):
    for key in ("current_sources", "evidence"):
        for name, expected in info[key].items():
            check(digest(root / name) == expected, f"provenance mismatch: {name}")


def compare(r, z, tol=1e-6):
    for k in ("method", "lr", "steps", "seed", "params", "device", "state"):
        check(r[k] == z[k], f"changed {k}")
    check("failure" not in r and "failure" not in z, "failed trial")
    errors = [abs(r[k] - z[k]) for k in ("loss", "acc")]
    for a, b in zip(r["curve"], z["curve"], strict=True):
        check(a[0] == b[0], "checkpoint step")
        errors.extend(abs(a[j] - b[j]) for j in (1, 2))
    check(
        all(math.isfinite(e) and e <= tol for e in errors),
        f"endpoint or checkpoint mismatch {errors}",
    )
    return max(errors)


def replay():
    from modern import load, torch, train
    from protocol import EXTEND, GRID, PILOT

    torch.set_num_threads(1)
    ds = load(0)
    for source, c, expected in [
        ("wide", PILOT[-1], {(k, s) for k in GRID for s in range(1211, 1214)}),
        ("timed_search", EXTEND[-1], {(k, 1411) for k in ("joint", "input")}),
        ("matched", EXTEND[-1], {(k, 1411) for k in ("joint", "input")}),
    ]:
        jobs = [
            r
            for r in rows("release", source)
            if r["net"] == "lm"
            and r["split"] == "eval"
            and (r["method"], r["seed"]) in expected
        ]
        check(
            len(jobs) == len(expected) == len({(r["method"], r["seed"]) for r in jobs}),
            "incomplete replay",
        )
        errors = []
        for r in jobs:
            z = train(c, ds, "cpu", r["method"], r["seed"], r["lr"], "eval")
            errors.append(compare(r, z))
        print(
            source,
            len(jobs),
            "CPU evaluations, maximum deviation",
            max(errors),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    verify_sources(json.loads(Path("release/provenance.json").read_text()))
    print("Release code and evidence digests verified.")
    if args.replay:
        replay()

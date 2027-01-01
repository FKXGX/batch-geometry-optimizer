"""Strict, non-mutating v1 replay from the repository root."""

import argparse
import json
import math
from pathlib import Path

from v1 import lab


def compare(a, b, tol):
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("invalid absolute tolerance")
    if bool(a.get("failed")) != bool(b.get("failed")):
        raise ValueError("failure status mismatch")
    values = ["acc", "loss"] + (["test", "test_loss"] if "test" in a else [])
    pairs = [(a[k], b[k]) for k in values]
    if a.get("steps") != b.get("steps"):
        raise ValueError("step mismatch")
    for p, q in zip(a.get("curve", []), b.get("curve", []), strict=True):
        if p[0] != q[0]:
            raise ValueError("checkpoint mismatch")
        pairs.extend(zip(p[1:3], q[1:3], strict=True))
    delta = max(
        abs(x - y) if math.isfinite(x) and math.isfinite(y) else math.inf
        for x, y in pairs
    )
    if delta > tol:
        raise ValueError(f"absolute error {delta} exceeds {tol}")
    return delta


def replay(all_runs=False, tol=1e-6):
    out = []
    for stage in (
        ["screen", "refine", "scale", "tune", "speechval"] if all_runs else []
    ) + ["test", "replicate", "long"]:
        for row in map(
            json.loads, Path("v1", stage + ".jsonl").read_text().splitlines()
        ):
            if not all_runs and row["seed"] not in [101, 201, 601]:
                continue
            job = {
                f: row[f]
                for f in ("stage", "name", "net", "k", "lr", "seed", "K", "limit")
            }
            try:
                out.append(compare(row, lab.execute(job), tol))
            except Exception as e:
                raise RuntimeError(job) from e
    print(len(out), "rows including checkpoints, maximum absolute deviation", max(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--tol", type=float, default=1e-6)
    args = p.parse_args()
    replay(args.all, args.tol)

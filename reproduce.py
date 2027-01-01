"""One destination per reproduction. No output file in the frozen archive is opened for writing."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    base = args.destination.resolve()
    if any(
        (Path(d).resolve() in [base, *base.parents])
        for d in ("records", "v1", "tables", "docs", "data", "release", "frozen_v2")
    ):
        raise ValueError("choose a new research directory")
    base.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def job(script, *args):
        print("Running", script, flush=True)
        subprocess.run(
            [sys.executable, "-u", script + ".py", *args], check=True, env=env
        )

    job("datasets")
    job("audit")
    job("test_geometry")
    job("test_archive")
    job("test_release")
    core = base / "core.jsonl"
    job("core", core)
    job("probes", core, base / "probes.jsonl")
    job("follow", base / "long.jsonl")
    job("calibration", core, base / "calibration.jsonl")
    job("transfer_check", core, base / "mnist.jsonl")
    job("transfer_check", core, base / "usps.jsonl", "--usps")
    job("costs", base / "costs.jsonl")
    job("modern", base / "pilot.jsonl", "--device", args.device, "--historical")
    job(
        "modern",
        base / "extend.jsonl",
        "--extend",
        "--device",
        args.device,
        "--historical",
    )
    job(
        "duration",
        base / "extend.jsonl",
        base / "duration.jsonl",
        args.device,
        "historical",
    )
    job("analysis", base, base / "tables")


if __name__ == "__main__":
    main()

"""Prospective SVHN experiment. No dataset access in the default CPU smoke test."""

import argparse
import hashlib
import json
import math
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from analysis import contrasts
from calibration import score, temperature
from geometry import UnsupportedGradientError
from modern import Suite
from protocol import GRID

METHODS = ("adamw", "muon", "norm", "input", "weak", "joint")
STUDY = dict(
    epochs=100,
    batch=64,
    tune_seconds=300.0,
    split_seed=27409,
    target=0.5,
    rates={k: GRID[k] for k in METHODS},
    tuning=[2001, 2002],
    evaluation=list(range(2101, 2121)),
)


class Unit(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        stride = 1 if a == b else 2
        self.f = nn.Sequential(
            nn.Conv2d(a, b, 3, stride, 1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(),
            nn.Conv2d(b, b, 3, 1, 1, bias=False),
            nn.BatchNorm2d(b),
        )
        self.skip = (
            nn.Identity()
            if a == b
            else nn.Sequential(
                nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b)
            )
        )

    def forward(self, x):
        return F.relu(self.skip(x) + self.f(x))


class ResNet20(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = [nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]
        a = 16
        for b in (16, 32, 64):
            for _ in range(3):
                blocks.append(Unit(a, b))
                a = b
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))


def check_files(download):
    """Check both official splits before starting. Never decode test labels here."""
    from scipy.io import loadmat

    if not callable(loadmat):
        raise ImportError("SciPy MAT loader unavailable")
    from torchvision.datasets import SVHN
    from torchvision.datasets.utils import check_integrity, download_url

    root = Path("data/SVHN")
    hashes = {}
    for split in ("train", "test"):
        url, name, md5 = SVHN.split_list[split]
        file = root / name
        if download:
            download_url(url, str(root), name, md5)
        if not check_integrity(str(file), md5):
            raise FileNotFoundError(
                f"Missing or invalid {name}. Check local data or use --download."
            )
        with file.open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes


def select_rates(fitting, cfg):
    choices = {}
    for k in METHODS:
        scores = []
        for rate in cfg["rates"][k]:
            group = [r for r in fitting if r["lr"] == rate and r["method"] == k]
            if sorted(r["seed"] for r in group) != sorted(cfg["tuning"]):
                raise ValueError("incomplete tuning block")
            if any("failure" in r for r in group):
                continue
            scores.append(
                (
                    sum(r["val_loss"] for r in group),
                    -sum(r["val_acc"] for r in group),
                    rate,
                )
            )
        if not scores:
            raise RuntimeError("No valid tuning result for " + k)
        choices[k] = min(scores)[2]
    return choices


def report(tests, seeds):
    if any("failure" in r for r in tests):
        raise RuntimeError("Incomplete study. Inspect failures before inference.")
    by = {(r["seed"], r["method"]): r for r in tests}
    if set(by) != {(s, k) for s in seeds for k in METHODS} or len(by) != len(tests):
        raise ValueError("missing or duplicate evaluations")
    summary = {}
    for k in METHODS:
        runs = [by[s, k] for s in seeds]
        hits = [
            r["seconds_to_target"] for r in runs if r["seconds_to_target"] is not None
        ]
        summary[k] = dict(
            successes=len(hits),
            censored=len(runs) - len(hits),
            hit_seconds=hits,
            censor_seconds=[
                r["seconds"] for r in runs if r["seconds_to_target"] is None
            ],
            mean_train_seconds=float(np.mean([r["seconds"] for r in runs])),
            peak_bytes=max((r.get("peak_train_and_validation_bytes", 0) for r in runs))
            or None,
            means={
                m: float(np.mean([r[m] for r in runs]))
                for m in (
                    "loss",
                    "scaled_loss",
                    "acc",
                    "confidence",
                    "scaled_confidence",
                    "ece",
                    "scaled_ece",
                )
            },
        )
    effects = {}
    if len(seeds) == 20:
        for metric in ("loss", "scaled_loss", "acc"):
            diff = [by[s, "joint"][metric] - by[s, "input"][metric] for s in seeds]
            effects[metric] = {
                key: float(v) if v is not None else None
                for key, v in contrasts(diff).items()
            }
    return summary, effects


def corpus(smoke, download=False, synthetic_size=8):
    if smoke:
        g = torch.Generator().manual_seed(87)

        def synthetic(n):
            return torch.randint(
                0, 256, (n, 3, 32, 32), generator=g, dtype=torch.uint8
            ), torch.randint(10, (n,), generator=g)

        n = 128 if synthetic_size >= 64 else 6
        return (
            synthetic(synthetic_size),
            synthetic(n),
            synthetic(n),
            lambda: synthetic(n),
        )
    from torchvision.datasets import SVHN

    def load(split):
        a = SVHN("data/SVHN", split=split, download=download)
        return torch.from_numpy(a.data), torch.as_tensor(a.labels, dtype=torch.long)

    x, y = load("train")
    if len(x) != 73257:
        raise ValueError("SVHN train size")
    ids = torch.randperm(
        len(x), generator=torch.Generator().manual_seed(STUDY["split_seed"])
    )

    def take(ix):
        return x[ix], y[ix]

    def test():
        tx, ty = load("test")
        if len(tx) != 26032:
            raise ValueError("SVHN test size")
        return tx, ty

    return take(ids[:-10000]), take(ids[-10000:-5000]), take(ids[-5000:]), test


def inputs(x, device):
    return x.to(device, dtype=torch.float32).div_(127.5).sub_(1.0)


@torch.no_grad()
def logits(model, pair, device):
    model.eval()
    z = torch.cat([model(inputs(x, device)).cpu() for x in pair[0].split(128)])
    model.train()
    if not torch.isfinite(z).all():
        raise FloatingPointError("invalid logits")
    return z.double().numpy(), pair[1].numpy()


def trial(config, device, parts, k, seed, lr, tune, folder):
    opt = None
    phase = "initialization"
    attempted = 0
    (x, y), val, cal, test = parts
    clock = 0.0
    hits = None
    steps = 0
    epoch = 0
    b = config["batch"]
    epochs = config["epochs"]
    gpu = device == "cuda"

    def sync():
        if gpu:
            torch.cuda.synchronize()

    row = dict(method=k, seed=seed, lr=lr, split="tune" if tune else "eval", curve=[])
    try:
        g = torch.Generator().manual_seed(seed + 4343)
        torch.manual_seed(seed)
        model = ResNet20().to(device)
        opt = Suite(model, k, lr)
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        # Only update-loop time is charged. Validation is outside the clock.
        while True:
            epoch += 1
            for ix in torch.randperm(len(x), generator=g).split(b):
                phase = "training"
                sync()
                attempted += 1
                begin = time.perf_counter()
                try:
                    fraction = (
                        clock / config["tune_seconds"]
                        if tune
                        else steps / max(1, epochs * math.ceil(len(x) / b) - 1)
                    )
                    opt.clear()
                    loss = F.cross_entropy(
                        model(inputs(x[ix], device)), y[ix].to(device)
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite loss")
                    loss.backward()
                    opt.step(lr * (0.55 + 0.45 * math.cos(math.pi * fraction)))
                    sync()
                finally:
                    clock += time.perf_counter() - begin
                steps += 1
                if tune and clock >= config["tune_seconds"]:
                    break
            if tune and clock < config["tune_seconds"]:
                continue
            phase = "validation"
            zv, yv = logits(model, val, device)
            m = score(zv, yv, 1.0)
            row["curve"].append([epoch, steps, clock, m["acc"], m["loss"]])
            if not tune and m["loss"] <= config["target"] and hits is None:
                hits = clock
            if tune or epoch >= epochs:
                break
        row.update(val_loss=m["loss"], val_acc=m["acc"])
        if gpu:
            row["peak_train_and_validation_bytes"] = torch.cuda.max_memory_allocated()
        if not tune:
            phase = "calibration"
            zc, yc = logits(model, cal, device)
            temp = temperature(zc, yc)
            phase = "test"
            z, yt = logits(model, test, device)
            row.update(temperature=temp, **score(z, yt, 1.0))
            row.update(
                {"scaled_" + key: v for key, v in score(z, yt, 1 / temp).items()}
            )
            phase = "save"
            np.savez(
                folder / f"{seed}-{k}.npz",
                calibration_logits=zc,
                calibration_labels=yc,
                test_logits=z,
                test_labels=yt,
            )
    except (
        UnsupportedGradientError,
        FloatingPointError,
        torch.linalg.LinAlgError,
        torch.cuda.OutOfMemoryError,
    ) as err:
        row.update(failure=type(err).__name__, failure_phase=phase)
    except Exception as err:
        row.update(failure=type(err).__name__, failure_phase=phase, fatal=True)
    finally:
        if opt is not None:
            opt.close()
    return dict(
        **row,
        seconds=clock,
        attempted_steps=attempted,
        completed_steps=steps,
        steps=steps,
        seconds_to_target=hits,
    )


def main(path, full=False, download=False, preflight=False):
    if (full or preflight) and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the planned study. No data loaded.")
    device = "cuda" if full or preflight else "cpu"
    torch.set_num_threads(1)
    if full or preflight:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    cfg = (
        STUDY
        if full
        else dict(
            STUDY,
            batch=4,
            epochs=1,
            tune_seconds=0.001,
            rates={k: [GRID[k][1]] for k in METHODS},
            tuning=[1],
            evaluation=[2],
        )
    )
    warmup = dict(
        STUDY,
        tune_seconds=0.000001,
        epochs=1,
        tuning=[8801],
        evaluation=[],
        rates={k: [GRID[k][1]] for k in METHODS},
    )
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    files = check_files(download) if full else {}
    path.mkdir(parents=True, exist_ok=False)
    meta = dict(
        protocol=warmup if preflight else cfg,
        warmup=warmup if full or preflight else None,
        preflight=preflight,
        data_sha256=files,
        python=platform.python_version(),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        dependencies={k: version(k) for k in ("torchvision", "scipy")} if full else {},
        device=device,
        smoke=not full,
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(0)
        if full or preflight
        else "synthetic CPU smoke",
        source={
            n: hashlib.sha256(Path(n).read_bytes()).hexdigest()
            for n in (
                "svhn.py",
                "geometry.py",
                "modern.py",
                "protocol.py",
                "analysis.py",
                "core.py",
                "audit.py",
                "v1/lab.py",
                "calibration.py",
                "docs/SVHN-plan.md",
            )
        },
    )

    def save(name, obj):
        with (path / name).open("x") as out:
            json.dump(obj, out, indent=2, allow_nan=False)

    save("protocol.json", meta)
    if full or preflight:
        # A separate full-sized training step and validation for every method.
        mock = corpus(True, synthetic_size=STUDY["batch"])
        with (path / "preflight.jsonl").open("x") as f:
            for k in METHODS:
                r = trial(
                    warmup,
                    device,
                    mock,
                    k,
                    8801,
                    GRID[k][1],
                    True,
                    path,
                )
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
                if "failure" in r:
                    raise RuntimeError("CUDA preflight failed for " + k)
        if preflight:
            print("Synthetic CUDA preflight only. No SVHN data loaded.")
            return
    train, val, cal, test = corpus(not full)
    rng = random.Random(27409)

    def execute(jobs, tune, parts):
        rng.shuffle(jobs)
        result = []
        with (path / ("tune.jsonl" if tune else "eval.jsonl")).open("x") as out:
            for job in jobs:
                r = trial(cfg, device, parts, *job, tune, path)
                print(json.dumps(r, allow_nan=False), file=out, flush=True)
                if r.get("fatal"):
                    raise RuntimeError(
                        f"Fatal trial error {r['failure']} in {r['failure_phase']}"
                    )
                result.append(r)
        return result

    fitting = execute(
        [(k, s, r) for k in METHODS for s in cfg["tuning"] for r in cfg["rates"][k]],
        True,
        (train, val, None, None),
    )
    choices = select_rates(fitting, cfg)
    save("rates.json", choices)
    tests = execute(
        [(k, s, choices[k]) for k in METHODS for s in cfg["evaluation"]],
        False,
        (train, val, cal, test()),
    )
    summary, effects = report(tests, cfg["evaluation"])
    save("summary.json", summary)
    if full:
        save("joint-vs-input.json", effects)
    print(
        "Finished",
        len(fitting),
        "tuning and",
        len(tests),
        "evaluation trials.",
        "SVHN" if full else "Synthetic smoke only.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true")
    group.add_argument(
        "--preflight", action="store_true", help="Synthetic batch-64 CUDA check only"
    )
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    main(a.destination, a.full, a.download, a.preflight)

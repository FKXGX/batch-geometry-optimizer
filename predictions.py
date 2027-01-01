"""Recreate per-example calibration evidence locally and check every aggregate."""

import argparse
import json
from pathlib import Path

import numpy as np

import calibration
import optical
import transfer_check
from audit import check
from core import L
from datasets import verified


def metrics(z, y, temperature):
    centered = (z - z.max(axis=1, keepdims=True)) / temperature
    logp = centered - np.logaddexp.reduce(centered, axis=1)[:, None]
    p = np.exp(logp)
    correct = p.argmax(1) == y
    confidence = p.max(1)
    groups = np.searchsorted(np.arange(1, 15) / 15, confidence, side="right")
    ece = sum(
        abs((correct[groups == j].astype(float) - confidence[groups == j]).sum())
        for j in range(15)
    ) / len(y)
    return dict(
        loss=-logp[np.arange(len(y)), y].mean(),
        acc=correct.mean(),
        confidence=confidence.mean(),
        ece=ece,
    )


def fresh_calibration():
    images = np.load(verified("kmnist-train-imgs.npz"))["arr_0"]
    y = np.load(verified("kmnist-train-labels.npz"))["arr_0"]
    ix = L.rng(1993).permutation(len(y))
    fit = images[ix[:32000]]
    other = ix[33500:35000]
    x = images[other].reshape(-1, 14, 2, 14, 2).mean((2, 4), dtype="f").reshape(-1, 196)
    return (x - float(fit.mean())) / float(fit.std()), y[other]


def evaluate_file(file):
    with np.load(file, allow_pickle=False) as data:
        zc, yc, z, y = (
            data[k]
            for k in (
                "calibration_logits",
                "calibration_labels",
                "test_logits",
                "test_labels",
            )
        )
        temp = calibration.temperature(zc, yc)
        raw = metrics(z, y, 1.0)
        fitted = metrics(z, y, temp)
        return dict(
            temperature=temp, **raw, **{"scaled_" + k: v for k, v in fitted.items()}
        )


def references(path):
    refs = {}
    for r in map(json.loads, path.read_text().splitlines()):
        key = (r["seed"], r["method"])
        check(key not in refs, f"duplicate row {key} in {path}")
        refs[key] = r
    check(len(refs) == 180, f"incomplete {path}")
    return refs


def compare(scores, ref, label):
    check(
        all(np.isfinite(v) and np.isfinite(ref[key]) for key, v in scores.items()),
        "invalid metric",
    )
    err = max(abs(v - ref[key]) for key, v in scores.items())
    check(err <= 1e-6, f"{label} mismatch {err}")
    return err


def run(dest, selected):
    root = Path(dest)
    root.mkdir(exist_ok=False, parents=True)
    src = Path("records/core.jsonl")
    for name in selected:
        out = root / name
        out.mkdir()
        original = Path(
            {
                "kmnist": "records/calibration.jsonl",
                "optical": "release/optical.jsonl",
            }.get(name, f"records/{name}.jsonl")
        )
        refs = references(original)
        if name == "kmnist":
            reserved = references(Path("release/reserved.jsonl"))
            check(reserved.keys() == refs.keys(), "reserved calibration pairs")
            for key in ("train-imgs", "train-labels", "test-imgs", "test-labels"):
                verified(f"kmnist-{key}.npz")
            cx, cy = fresh_calibration()
        if name == "mnist":
            verified("mnist.npz")

        def save(seed, k, w, zc, yc, z, y):
            f = out / f"{seed}-{k}.npz"
            np.savez(
                f,
                calibration_logits=zc,
                calibration_labels=yc,
                test_logits=z,
                test_labels=y,
            )
            scores = evaluate_file(f)
            ref = refs.pop((seed, k))
            err = compare(scores, ref, f.name)
            entry = dict(seed=seed, method=k, max_error=err, **scores)
            if name == "kmnist":
                cf = L.model(w, cx).astype("d")
                fresh = calibration.temperature(cf, cy)
                extra = dict(
                    reserved_temperature=fresh,
                    reserved_loss=metrics(z, y, fresh)["loss"],
                )
                entry.update(extra)
                entry["max_error"] = max(
                    err, compare(extra, reserved.pop((seed, k)), f"reserved {f.name}")
                )
            with (out / "checks.jsonl").open("a") as h:
                print(json.dumps(entry, allow_nan=False), file=h)

        raw = out / "rerun.jsonl"
        if name == "optical":
            optical.run(raw, capture=save)
        elif name == "kmnist":
            calibration.run(src, raw, capture=save)
        else:
            transfer_check.run(src, raw, usps=name == "usps", capture=save)
        check(not refs, "missing reconstructions")
        checked = [
            json.loads(line) for line in (out / "checks.jsonl").read_text().splitlines()
        ]
        if name == "kmnist":
            check(not reserved, "missing reserved reconstructions")
            keys = ("seed", "method", "reserved_temperature", "reserved_loss")
            with (root / "reserved.jsonl").open("x") as out:
                for r in checked:
                    print(
                        json.dumps({k: r[k] for k in keys}, allow_nan=False), file=out
                    )
        print(
            name,
            len(checked),
            "max abs",
            max(r["max_error"] for r in checked),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination")
    p.add_argument("--dataset", choices=["kmnist", "mnist", "usps", "optical"])
    a = p.parse_args()
    run(
        a.destination,
        [a.dataset] if a.dataset else ["kmnist", "mnist", "usps", "optical"],
    )

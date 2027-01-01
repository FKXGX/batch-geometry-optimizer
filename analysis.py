"""Generate tables only after verifying completeness and rate selection. No writes in records/."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit import check
from core import EXTRA, MAIN, SEEDS, N, work


def rows(src, name):
    return [
        json.loads(line)
        for line in (Path(src) / (name + ".jsonl")).read_text().splitlines()
    ]


def groups(data, *keys):
    result = defaultdict(list)
    for r in data:
        result[tuple(r[k] for k in keys)].append(r)
    return dict(result)


def avg(a, k):
    return float(np.mean([r[k] for r in a]))


def contrasts(x):
    x = np.array(x)
    n = len(x)
    crit = {20: 2.093024054, 3: 4.30265273}[n]
    sd = x.std(ddof=1)
    h = crit * sd / math.sqrt(n)
    w, negative = sum(x > 1e-10), sum(x < -1e-10)
    p = min(
        1.0,
        2
        * sum(math.comb(int(w + negative), j) for j in range(int(min(w, negative)) + 1))
        / 2 ** int(w + negative),
    )
    return dict(
        n=n,
        mean=x.mean(),
        lo=x.mean() - h,
        hi=x.mean() + h,
        dz=x.mean() / sd if sd else None,
        wins=w,
        losses=negative,
        sign_p=p,
    )


def write(dst, name, data):
    with (dst / (name + ".csv")).open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def probe_summary(a):
    result = []
    for (layer, t), v in sorted(groups(a, "layer", "step").items()):
        check(sorted(z["seed"] for z in v) == list(SEEDS), "probe seeds")

        def corr(x, y):
            return np.corrcoef([[z[k] for z in v] for k in (x, y)])[0, 1]

        q = {k: avg(v, k) for k in v[0] if k not in ["layer", "step", "seed"]}
        result.append(
            dict(
                layer=layer,
                step=t,
                **q,
                conflict_benefit=corr("conflict", "benefit"),
                sim_input_gain=corr("input_sim", "input_gain"),
                sim_benefit=corr("error_sim", "benefit"),
                rank_attenuation=corr("effective_rank", "attenuation"),
                cond_benefit=corr("cond_joint", "benefit"),
            )
        )
    return result


def analyze(src, dest):
    a = rows(src, "core")
    b = rows(src, "long")
    pilot = rows(src, "pilot")
    extend = rows(src, "extend")
    duration = rows(src, "duration")
    check(len(duration) == 21, "missing duration")
    for r in duration:
        rates = [
            (z["loss"], -z["acc"], z["lr"])
            for z in extend
            if z["net"] == "lm" and z["method"] == r["method"] and z["split"] == "tune"
        ]
        check(r["lr"] == min(rates)[2], "duration rate")
    cal = rows(src, "calibration")
    mnist = rows(src, "mnist")
    usps = rows(src, "usps")
    check(len(usps) == 180, "missing USPS")
    check(len(mnist) == 180, "missing transfer")
    probe = rows(src, "probes")
    costs = rows(src, "costs")
    check(
        [len(v) for v in [a, b, pilot, extend, cal, probe, costs]]
        == [868, 224, 175, 70, 180, 240, 11],
        "incomplete records",
    )
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=False)
    cells = {
        **{m + "-" + u: v for (m, u), v in groups(a + b, "mode", "budget").items()},
        **{
            f"{net}{n}-{h}": v
            for (net, n, h), v in groups(
                pilot + extend + duration, "net", "n", "horizon"
            ).items()
        },
        "calibration": cal,
        "mnist": mnist,
        "usps": usps,
    }
    expected = {
        "usps": MAIN + ["weak", "hidden"],
        "mnist": MAIN + ["weak", "hidden"],
        "matched-steps": ["input", "norm", "joint", *EXTRA],
        "duplicate-steps": ["input", "norm", "joint"],
        "long-steps": [
            "input",
            "joint",
            "weak",
            "weak_hidden",
            "hidden",
            "adamw",
            "muon",
            "norm",
        ],
        "calibration": [
            "input",
            "joint",
            "norm",
            "weak",
            "strong",
            "hidden",
            "restore",
            "fade",
            "rise",
        ],
    }
    check(
        set(cells)
        == set(expected)
        | {
            "main-steps",
            "main-compute",
            "main-wall",
            "res10-48",
            "res100-48",
            "vit10-48",
            "vit100-48",
            "lm0-48",
            "res10-256",
            "lm0-256",
            "lm0-1024",
        },
        "unexpected cells",
    )
    fixed = {z["method"]: z["lr"] for z in cells["main-steps"] if z["split"] == "eval"}
    for label in ["mnist", "usps", "matched-steps", "duplicate-steps", "calibration"]:
        for z in cells[label]:
            expected_rate = (
                fixed.get(z["method"], fixed["input"])
                if label in ("mnist", "usps")
                else fixed["input"]
            )
            check(z["lr"] == expected_rate, label + " rate differs from plan")
    summary = []
    pairs = []
    tuning = []
    for name, v in sorted(cells.items()):
        modern = "net" in v[0]
        tune = [r for r in v if r.get("split") == "tune"]
        tests = [r for r in v if r.get("split", "eval") == "eval"]
        methods = groups(tests, "method")
        exp = expected.get(
            name,
            ["norm", "input", "joint", "weak", "adamw", "sgd", "muon"]
            if modern
            else MAIN,
        )
        check(set(methods) == {(k,) for k in exp}, name)
        seeds = (
            range(990, 1010)
            if name == "usps"
            else range(970, 990)
            if name == "mnist"
            else range(1111, 1114)
            if name == "lm0-1024"
            else range(1101, 1104)
            if modern
            else range(940, 960)
            if name == "long-steps"
            else SEEDS
        )
        for (k,), g in sorted(methods.items()):
            g.sort(key=lambda r: r["seed"])
            check([z["seed"] for z in g] == list(seeds), name + " missing pairs")
            for z in g:
                check(0 <= z["acc"] <= 1 and math.isfinite(z["loss"]), name)
                if z.get("failure"):
                    continue
                if modern:
                    check(z["steps"] == z["horizon"], name)
                if name == "main-compute":
                    cap = N * work("joint")
                    check(z["flops"] <= cap + 1 and z["flops"] + work(k) > cap, name)
                if name == "main-wall":
                    check(z["seconds"] >= 0.2, name)
                if name.endswith("-steps"):
                    check(z["steps"] == (384 if name == "long-steps" else 96), name)
                if name in ("calibration", "mnist", "usps"):
                    check(abs(z["acc"] - z["scaled_acc"]) < 1e-10, name)
            rates = {z["lr"] for z in g}
            check(len(rates) == 1, name)
            if tune:
                grid = groups([r for r in tune if r["method"] == k], "lr")
                check(len(grid) == (2 if modern else 4), name + " rates")
                scores = []
                for (rate,), tr in sorted(grid.items()):
                    check(
                        sorted(z["seed"] for z in tr)
                        == (
                            [1100]
                            if modern
                            else [892, 893]
                            if name == "long-steps"
                            else [890, 891]
                        ),
                        name + " tuning seeds",
                    )
                    ac, ce = avg(tr, "acc"), avg(tr, "loss")
                    scores.append((ce, -ac, rate) if modern else (-ac, ce, rate))
                    tuning.append(
                        dict(
                            cell=name,
                            method=k,
                            rate=rate,
                            chosen=int(rate in rates),
                            acc=ac,
                            loss=ce,
                            failures=sum("failure" in r for r in tr),
                        )
                    )
                check(min(scores)[2] in rates, name + " incorrect rate")
            sec = avg(g, "seconds") if "seconds" in g[0] else None
            steps = avg(g, "steps") if sec else None
            summary.append(
                dict(
                    cell=name,
                    method=k,
                    n=len(g),
                    rate=g[0]["lr"],
                    accuracy_pct=100 * avg(g, "acc"),
                    ce=avg(g, "loss"),
                    sd_pp=100 * np.std([r["acc"] for r in g], ddof=1),
                    steps=steps,
                    train_s=sec,
                    ms_step=1000 * sec / steps if sec else None,
                    params=g[0].get("params", 41600 if name == "usps" else 33920),
                    state_bytes=g[0].get("state"),
                    failures=sum("failure" in r for r in g),
                )
            )
        for (k,), g in sorted(methods.items()):
            for (ref,), u in sorted(methods.items()):
                if k == ref:
                    continue
                for m in ["acc", "loss"] + (
                    ["scaled_loss", "ece", "scaled_ece"]
                    if name in ("calibration", "mnist", "usps")
                    else []
                ):
                    delta = [
                        (r[m] - s[m]) * (100 if m == "acc" else 1)
                        for r, s in zip(g, u, strict=True)
                    ]
                    pairs.append(
                        dict(
                            cell=name,
                            method=k,
                            ref=ref,
                            metric="pp" if m == "acc" else m,
                            **contrasts(delta),
                        )
                    )
    write(out, "summary", summary)
    write(out, "tuning", tuning)
    write(out, "paired", pairs)
    write(out, "mechanism", probe_summary(probe))
    write(
        out,
        "calibration",
        [
            dict(
                dataset=d,
                method=k,
                **{f: avg(g, f) for f in g[0] if f not in ("method", "seed", "lr")},
            )
            for d, data in [("kmnist", cal), ("mnist", mnist), ("usps", usps)]
            for (k,), g in sorted(groups(data, "method").items())
        ],
    )
    write(
        out,
        "costs",
        [
            dict(
                rows=r["n"],
                inputs=r["i"],
                outputs=r["o"],
                sample_ms=1000 * np.median(r["sample"]),
                feature_ms=1000 * np.median(r["feature"]),
                relative=r["relative"],
            )
            for r in costs
            if "n" in r
        ],
    )
    print(
        len(a + b + pilot + extend + duration),
        "training records;",
        len(cal + mnist + usps),
        "calibration, transfer or schedule rows;",
        len(probe),
        "probe rows",
    )


if __name__ == "__main__":
    analyze(sys.argv[1], sys.argv[2])

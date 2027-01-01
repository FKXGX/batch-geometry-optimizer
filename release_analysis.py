"""Recompute the release tables from complete paired records. Never impute evaluations."""

import math
import sys
from pathlib import Path

from analysis import avg, contrasts, groups, rows, write
from audit import check
from core import MAIN, SEEDS
from protocol import EXTEND, GRID, PARAMS, PILOT, selection


def finite(row, *fields):
    check(all(math.isfinite(row[k]) for k in fields), "invalid metric")


def pair(data, cell, k, ref, key):
    a, b = data[k], data[ref]
    x = {r["seed"]: r[key] for r in a}
    y = {r["seed"]: r[key] for r in b}
    check(x.keys() == y.keys() and len(x) == len(a) == len(b), "invalid pairs")

    def rate(group):
        rates = {r["lr"] for r in group}
        check(len(rates) == 1, "one rate per method required")
        return rates.pop()

    lr, ref_lr = rate(a), rate(b)
    scale = 100 if key == "acc" else 1
    return dict(
        cell=cell,
        method=k,
        ref=ref,
        lr=lr,
        ref_lr=ref_lr,
        unequal_lr=lr != ref_lr,
        metric="pp" if key == "acc" else key,
        **contrasts([scale * (x[i] - y[i]) for i in sorted(x)]),
    )


def digits(src, pairs):
    rates = {
        z["method"]: z["lr"]
        for z in rows("records", "core")
        if z["budget"] == "steps" and z["mode"] == "main" and z["split"] == "eval"
    }
    opt = rows(src, "optical")
    reserved = rows(src, "reserved")
    raw = {(r["seed"], r["method"]): r for r in rows("records", "calibration")}
    for r in reserved:
        original = raw[r["seed"], r["method"]]
        r.update(
            lr=original["lr"],
            loss=original["loss"],
            acc=original["acc"],
            temperature=r["reserved_temperature"],
            scaled_loss=r["reserved_loss"],
        )
    summary = []
    for name, data, seeds in [
        ("optical", opt, range(1301, 1321)),
        ("reserved", reserved, SEEDS),
    ]:
        by = {k: v for (k,), v in groups(data, "method").items()}
        check(
            set(by)
            == set(
                MAIN + ["weak", "hidden"] if name == "optical" else [k for s, k in raw]
            ),
            "method set",
        )
        for k, runs in sorted(by.items()):
            check(sorted(r["seed"] for r in runs) == list(seeds), "digit seeds")
            for r in runs:
                finite(r, "temperature", "loss", "scaled_loss", "acc")
                check(
                    0.2 <= r["temperature"] <= 20
                    and 0 <= r["acc"] <= 1
                    and min(r["loss"], r["scaled_loss"]) >= 0
                    and "failure" not in r,
                    "invalid score",
                )
                if name == "optical":
                    check(r["lr"] == rates.get(k, rates["input"]), "optical rate")
                    check(r["acc"] == r["scaled_acc"], "changed predictions")
                    check(
                        all(
                            0 <= r[k] <= 1
                            for k in (
                                "ece",
                                "scaled_ece",
                                "confidence",
                                "scaled_confidence",
                            )
                        ),
                        "invalid calibration metric",
                    )
            summary.append(
                dict(
                    dataset=name,
                    method=k,
                    accuracy_pct=100 * avg(runs, "acc"),
                    ce=avg(runs, "loss"),
                    scaled_ce=avg(runs, "scaled_loss"),
                    temperature=avg(runs, "temperature"),
                )
            )
        for ref in (
            ("input", "muon", "adamw", "norm")
            if name == "optical"
            else ("input", "norm")
        ):
            for metric in ("acc", "loss", "scaled_loss"):
                pairs.append(pair(by, name, "joint", ref, metric))
    return summary


def validate_trial(r, timed, params):
    finite(r, "loss", "acc", "seconds", "lr")
    failed = "failure" in r
    check(r["device"] == "cpu" and r.get("gpu_peak") is None, "expected CPU evidence")
    check(
        0 <= r["acc"] <= 1
        and r["loss"] >= 0
        and r["seconds"] >= 0
        and (failed or r["seconds"] > 0)
        and type(r["steps"]) is int
        and (r["steps"] > 0 or (failed and r["steps"] == 0 and "attempted_steps" in r)),
        "metric range",
    )
    if "completed_steps" in r or "attempted_steps" in r:
        check(
            r.get("completed_steps") == r["steps"]
            and r.get("attempted_steps")
            in ([r["steps"], r["steps"] + 1] if failed else [r["steps"]]),
            "update accounting",
        )
    if failed:
        check(
            r["split"] == "tune"
            and bool(r["failure"])
            and r["loss"] == 50
            and r["acc"] == 0,
            "failed evaluation or bad sentinel",
        )
    if timed and r["split"] == "tune":
        check(r["budget"] == 1 and (failed or r["seconds"] >= 1), "short tuning")
        return
    h = r["horizon"]
    check(
        r["params"] == params
        and type(r["state"]) is int
        and r["state"] >= (0 if failed else 4 * params),
        "model or state size",
    )
    check(r["steps"] <= h and (failed or r["steps"] == h), "incomplete trial")
    curve = r["curve"]
    times = [x[0] for x in curve]
    expected = [h // 2, h]
    check(times == (expected[: len(times)] if failed else expected), "checkpoint steps")
    previous = 0
    for step, acc, loss, elapsed in curve:
        check(
            step <= r["steps"]
            and 0 <= acc <= 1
            and math.isfinite(loss)
            and loss >= 0
            and previous < elapsed <= r["seconds"],
            "invalid checkpoint",
        )
        previous = elapsed
    if not failed:
        check(previous == r["seconds"], "training clock")
        # Evaluation endpoints use test data, while curves always use validation.
        if r["split"] == "tune":
            check(
                curve[-1][1:3] == [r["acc"], r["loss"]], "validation endpoint mismatch"
            )


def search(src, name, cells, base, pairs):
    results = []
    blocks = groups(rows(src, name), "net", "n", "width", "batch", "horizon")
    check(set(blocks) == set(cells), "architecture set")
    seeds = (base + 1, base + 2)
    for c in cells:
        cell = f"{c[0]}{c[1]}-{c[-1]}"
        data = blocks[c]
        tune = [r for r in data if r["split"] == "tune"]
        tests = [r for r in data if r["split"] == "eval"]
        check(len(data) == 91 and len(tune) == 70 and len(tests) == 21, "trial count")
        params = PARAMS[c]
        for r in data:
            validate_trial(r, name == "timed_search", params)
        by = {k: v for (k,), v in groups(tests, "method").items()}
        check(set(by) == set(GRID), "method set")
        for group in by.values():
            check(len({r["state"] for r in group}) == 1, "inconsistent state")
        for k, grid in GRID.items():
            lr = selection(tune, k, seeds)
            a = sorted(by[k], key=lambda r: r["seed"])
            check(
                [r["seed"] for r in a] == [base + 11, base + 12, base + 13],
                "test stream",
            )
            check(all(r["lr"] == lr for r in a), "unselected learning rate")
            t = [r for r in tune if r["method"] == k]
            results.append(
                dict(
                    cell=cell,
                    method=k,
                    rate=lr,
                    edge="high"
                    if lr == max(grid)
                    else "low"
                    if lr == min(grid)
                    else "interior",
                    tune_failures=sum("failure" in r for r in t),
                    tune_steps=avg(t, "steps"),
                    tune_seconds=avg(t, "seconds"),
                    accuracy_pct=100 * avg(a, "acc"),
                    ce=avg(a, "loss"),
                    train_s=avg(a, "seconds"),
                    state_bytes=avg(a, "state"),
                    params=a[0]["params"],
                )
            )
        for k in ("input", "weak", "joint"):
            for ref in ("adamw", "muon", "input", "norm"):
                if k != ref:
                    for m in ("acc", "loss"):
                        pairs.append(pair(by, cell, k, ref, m))
    return results


def matched(src):
    """Fixed rc.1 selections plus six post-hoc runs. Never pool retuned jobs."""
    extra = rows(src, "matched")
    data = [
        r
        for r in rows("release", "timed_search")
        if r["net"] == "lm"
        and r["method"] in ("joint", "input")
        and r["split"] == "eval"
    ]
    check(len(extra) == len(data) == 6, "shared-rate trial count")
    for r in data + extra:
        check(
            tuple(r[k] for k in ("net", "n", "width", "batch", "horizon")) == EXTEND[-1]
            and r["split"] == "eval",
            "matched protocol",
        )
        validate_trial(r, False, PARAMS[EXTEND[-1]])
    results = []
    for lr in (0.004, 0.016):
        d = {
            k: sorted(
                [r for r in data + extra if r["method"] == k and r["lr"] == lr],
                key=lambda r: r["seed"],
            )
            for k in ("joint", "input")
        }
        for block in d.values():
            check([r["seed"] for r in block] == [1411, 1412, 1413], "matched seeds")
        result = pair(d, "lm0-256-shared", "joint", "input", "loss")
        for a, b in zip(d["joint"], d["input"], strict=True):
            result["delta_" + str(a["seed"])] = a["loss"] - b["loss"]
        result.update(
            joint_ce=avg(d["joint"], "loss"), input_ce=avg(d["input"], "loss")
        )
        results.append(result)
    return results


def analyze(src, dest):
    pairs = []
    d = digits(src, pairs)
    modern = search(src, "wide", PILOT, 1200, pairs) + search(
        src, "timed_search", EXTEND, 1400, pairs
    )
    common = matched(src)
    dest = Path(dest)
    dest.mkdir(exist_ok=False, parents=True)
    for name, data in [
        ("digits", d),
        ("modern", modern),
        ("paired", pairs),
        ("matched", common),
    ]:
        write(dest, name, data)
    print(
        "Verified 180 new digit runs, 180 recalibrations and 637 search and evaluation records plus six matched-rate runs."
    )


if __name__ == "__main__":
    analyze(*sys.argv[1:])

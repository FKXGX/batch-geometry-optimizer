"""Shared CPU search design. Reading archived evidence needs no PyTorch installation."""

PILOT = [
    ("res", 10, 16, 16, 48),
    ("vit", 10, 64, 16, 48),
    ("res", 100, 16, 16, 48),
    ("vit", 100, 64, 16, 48),
    ("lm", 0, 64, 8, 48),
]
EXTEND = [("res", 10, 24, 32, 256), ("lm", 0, 112, 16, 256)]


# Parameter counts for the frozen network definitions, checked against PyTorch in tests.
PARAMS = dict(
    zip(PILOT + EXTEND, (10314, 81098, 11844, 86948, 77505, 22378, 221601), strict=True)
)

RATES = (0.00025, 0.001, 0.004, 0.016, 0.064)
GRID = {k: RATES for k in ("adamw", "norm", "input", "joint", "weak")}
GRID.update(sgd=(0.01, 0.03, 0.1, 0.3, 1.0), muon=(0.0025, 0.01, 0.04, 0.16, 0.64))


def selection(tuning, k, seeds=(1201, 1202)):
    def score(lr):
        a = [r for r in tuning if r["lr"] == lr and r["method"] == k]
        if sorted(r["seed"] for r in a) != list(seeds):
            raise ValueError("incomplete tuning block")
        return (
            sum("failure" in r for r in a),
            sum(r["loss"] for r in a),
            -sum(r["acc"] for r in a),
            lr,
        )

    best = min(GRID[k], key=score)
    if score(best)[0]:
        raise ValueError(f"No complete candidate for {k}")
    return best

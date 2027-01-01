"""Small independent spectral references for every v1 direction in trials.csv."""

import csv
import unittest

import numpy as np

from v1 import lab


def reference(x, d, k):
    n = len(x)
    e = np.eye(n)
    g = x.T @ d
    if k in ("adamw", "prior", "muon", "mu95"):
        return g
    if k == "common":
        z = x.mean(0)[:, None]
        return (
            np.eye(x.shape[1]) - 0.95 * z @ z.T / (np.linalg.norm(z) ** 2 + 1e-12)
        ) @ g
    if n > 256:
        return g

    def norm(z):
        return z @ z.T / (np.linalg.norm(z) ** 2 / n)

    a, b = norm(x), norm(d)
    m = np.ones_like(a) / n
    v = e - a / (np.linalg.norm(a) + 1e-6)
    q = np.diag(1 / np.sqrt(np.diag(a + b) + 1e-4))
    z = np.diag(1 / np.sqrt(1 + np.diag(a @ a)))
    rho = max(0, np.trace(a @ b) / n - 1)
    rules = dict(
        input=a,
        error=b,
        joint=a + b,
        product=a * b,
        kernel=a + b + a * b,
        jointmu=a + b,
        balanced=q @ (a + b) @ q,
        residual=a + b,
        blend=a + b,
        adaptive_1=a + b * min(1, n / np.trace(b @ b)),
        split_1=a + v @ b @ v.T,
        contrast_1=(e - m) @ a @ (e - m) + m @ a @ m,
        novelty_2=a + 2 * z @ b @ z,
        overlap_1=a + rho / (1 + rho) * b,
    )
    if k.startswith(("damped_", "mix_", "gain_")):
        kind, t = k.split("_")
        t = float(t)
        h = {"damped": t * a, "mix": a + t * b, "gain": t * (a + b)}[kind]
    else:
        h = rules[k]
    eig, vec = np.linalg.eigh(h)
    u = vec @ ((vec.T @ d) / (1 + eig[:, None]))
    if k == "blend":
        u = 0.8 * u + 0.2 * d
    if k == "residual":
        for j in range(n):
            u[j] *= 1 + min(
                1, np.linalg.norm(u[j]) ** 2 / (np.linalg.norm(d[j]) ** 2 + 1e-15)
            )
    return x.T @ u


class Archive(unittest.TestCase):
    def test_all_directions(self):
        with open("v1/trials.csv") as f:
            kinds = sorted({r["k"] for r in csv.DictReader(f)})
        self.assertEqual(len(kinds), 25)
        rng = np.random.default_rng(2027)
        for n in (1, 9, 37, 300):
            x = rng.normal(size=(n, 12))
            d = rng.normal(size=(n, 7))
            for k in kinds:
                with self.subTest(rows=n, kind=k):
                    np.testing.assert_allclose(
                        lab.direction(x, d, k),
                        reference(x, d, k),
                        atol=2e-10,
                        rtol=2e-10,
                    )


if __name__ == "__main__":
    unittest.main()

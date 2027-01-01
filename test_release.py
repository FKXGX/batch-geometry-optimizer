"""Regression cases for the external review. No network or data required."""

import unittest

import torch
from torch import nn

from geometry import Geometry, UnsupportedGradientError, filtered


class Release(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1276)
        torch.set_num_threads(1)

    def test_direct_penalty_is_atomic(self):
        for dtype in (torch.float32, torch.float64):
            model = nn.Sequential(
                nn.Linear(6, 5, bias=False), nn.Linear(5, 2, bias=False)
            ).to(dtype)
            opt = Geometry(model)
            for once in [True, False]:
                opt.zero_grad()
                x = torch.randn(8, 6, dtype=dtype)
                if once:
                    model(x).sum().backward()
                    opt.step()
                    continue
                params = [p.clone() for p in model.parameters()]
                history = [opt.state[p]["velocity"].clone() for p in model.parameters()]
                (model(x).sum() + 0.01 * model[1].weight.square().sum()).backward()
                with self.assertRaises(UnsupportedGradientError):
                    opt.step()
                for p, q, v in zip(model.parameters(), params, history):
                    self.assertTrue(torch.equal(p, q))
                    self.assertTrue(torch.equal(opt.state[p]["velocity"], v))
            opt.close()

    def test_zero_input_regularization(self):
        m = nn.Linear(8, 3, bias=False)
        opt = Geometry([m], weight_decay=0)
        x = torch.zeros(4, 8)
        (m(x).sum() + 1e-10 * m.weight.square().sum()).backward()
        self.assertGreater(float(m.weight.grad.norm()), 0.0)
        with self.assertRaises(UnsupportedGradientError):
            opt.step()
        self.assertEqual(len(opt.state), 0)
        opt.close()

    def test_control_honors_external_gradient(self):
        m = nn.Linear(6, 3, bias=False)
        opt = Geometry([m], weight=None, weight_decay=0)
        before = m.weight.clone()
        m.weight.square().sum().backward()
        opt.step()
        self.assertFalse(torch.equal(before, m.weight))

    def test_edited_or_missing_gradient(self):
        for mode in ("edited", "removed"):
            m = nn.Linear(6, 4)
            opt = Geometry([m], weight=0.0)
            m(torch.randn(32, 6)).sum().backward()
            if mode == "edited":
                m.weight.grad.mul_(0.5)
            else:
                m.weight.grad = None
            with self.assertRaises(UnsupportedGradientError):
                opt.step()
            opt.close()

    def test_huge_correlated_rows(self):
        for n in (3136, 32768, 131072):
            for case, x, d in hard_cases(n):
                with self.subTest(rows=n, case=case):
                    actual = filtered(x, d)
                    ref = reference(x, d)
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertLess(float((actual - ref).norm() / ref.norm()), 2e-6)

    def test_noncontiguous_convolution(self):
        m = nn.Conv2d(3, 8, 3, padding=1)
        opt = Geometry([m])
        x = torch.randn(8, 3, 32, 32).transpose(2, 3)
        m(x).square().mean().backward()
        opt.step()
        opt.close()

    def test_block_gram_reference(self):
        # Push the joint sample inverse through a concatenation of the factors.
        for n, i, o in [(7, 12, 4), (43, 7, 5)]:
            x = torch.randn(n, i, dtype=torch.double)
            d = torch.randn(n, o, dtype=torch.double)
            for lam in (0.0, 0.1, 1.0, 3.0):
                z = torch.cat(
                    (
                        x / (x.square().sum() / n).sqrt(),
                        d * (lam * n / d.square().sum()).sqrt(),
                    ),
                    dim=1,
                )
                u = d - z @ torch.linalg.solve(
                    torch.eye(i + o, dtype=x.dtype) + z.T @ z, z.T @ d
                )
                for route in ("feature", "sample"):
                    torch.testing.assert_close(
                        filtered(x, d, lam, route=route),
                        x.T @ u,
                        rtol=1e-10,
                        atol=1e-11,
                    )

    def test_selection_rejects_bad_seeds_and_failures(self):
        from wide import GRID, selection

        rates = GRID["joint"]
        data = [
            dict(method="joint", seed=s, lr=r, loss=float(j + 1), acc=0.0)
            for j, r in enumerate(rates)
            for s in (1201, 1202)
        ]
        data[0]["failure"] = "loss"
        self.assertEqual(selection(data, "joint"), rates[1])
        for bad in [data[:-1], data + [data[0]]]:
            with self.assertRaises(ValueError):
                selection(bad, "joint")

    def test_release_analysis_rejects_wrong_rates(self):
        from unittest.mock import patch

        from analysis import rows
        from release_analysis import PILOT, search

        data = rows("release", "wide")
        item = next(r for r in data if r["split"] == "eval")
        item["lr"] = 99.0
        with patch("release_analysis.rows", return_value=data):
            with self.assertRaisesRegex(ValueError, "unselected"):
                search("release", "wide", PILOT, 1200, [])

    def test_overflow_after_normalization_is_atomic(self):
        for weight in (None, 1.0):
            layers = [nn.Linear(1, 1, bias=False) for _ in range(2)]
            opt = Geometry(layers, weight=weight, weight_decay=0)
            sum(layer(torch.ones(1, 1)).sum() for layer in layers).backward()
            opt.step()
            opt.zero_grad()
            with torch.no_grad():
                layers[0].weight.fill_(0)
                layers[1].weight.fill_(-3e38)
            opt.param_groups[0]["lr"] = 1e38
            old = [
                (layer.weight.clone(), opt.state[layer.weight]["velocity"].clone())
                for layer in layers
            ]
            sum(layer(torch.ones(1, 1)).sum() for layer in layers).backward()
            with self.assertRaises(FloatingPointError):
                opt.step()
            for layer, (w, v) in zip(layers, old):
                self.assertTrue(torch.equal(w, layer.weight))
                self.assertTrue(torch.equal(v, opt.state[layer.weight]["velocity"]))
            opt.close()

    def test_invalid_group_after_construction(self):
        for field, value in [
            ("lr", float("nan")),
            ("weight_decay", -1),
            ("weight", None),
        ]:
            m = nn.Linear(4, 3)
            opt = Geometry([m])
            m(torch.ones(3, 4)).sum().backward()
            opt.param_groups[0][field] = value
            with self.assertRaises(ValueError):
                opt.step()
            self.assertFalse(opt.state)
            opt.close()

    def test_parameters_match_protocol(self):
        from modern import ResNet, Transformer
        from protocol import PARAMS

        for (net, n, w, _, _), count in PARAMS.items():
            model = ResNet(n, w) if net == "res" else Transformer(n or 65, w, not n)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    def test_inconsistent_release_records(self):
        from copy import deepcopy

        from analysis import rows
        from release_analysis import validate_trial

        tune = next(r for r in rows("release", "wide") if r["split"] == "tune")
        for change in (
            dict(loss=-1),
            dict(loss=tune["loss"] + 1),
            dict(curve=[]),
            dict(params=7),
            dict(state=-1),
            dict(device="cuda"),
            dict(seconds=0),
            dict(steps=1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_trial(dict(tune, **change), False, tune["params"])
        bad = deepcopy(tune)
        bad["curve"][0][2] = float("nan")
        with self.assertRaises(ValueError):
            validate_trial(bad, False, tune["params"])

    def test_second_backward_rejected(self):
        m = nn.Linear(2, 2)
        opt = Geometry([m])
        x = torch.ones(3, 2)
        m(x).sum().backward()
        with self.assertRaises(UnsupportedGradientError):
            m(x).sum().backward()
        opt.zero_grad()
        (m(x) + m(x)).sum().backward()
        opt.step()
        opt.close()

    def test_rescale_cancellation(self):
        x = torch.full((2, 1), 1e30)
        d = torch.tensor([[1e30], [-1e30]])
        for w in (1, 2, 4):
            for route in ("auto", "feature", "sample"):
                self.assertTrue(
                    torch.equal(
                        filtered(x.expand(2, w), d, route=route), torch.zeros(w, 1)
                    )
                )

    def test_manifest_coverage(self):
        from audit import coverage

        with self.assertRaises(ValueError):
            coverage(["a"], ["a", "SHA256SUMS", "unlisted.txt"])

    def test_changed_source(self):
        import tempfile
        from pathlib import Path

        from audit import digest
        from verify_release import verify_sources

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "geometry.py"
            p.write_text("original")
            info = dict(current_sources={p.name: digest(p)}, evidence={})
            verify_sources(info, p.parent)
            p.write_text("changed")
            with self.assertRaises(ValueError):
                verify_sources(info, p.parent)

    def test_reserved_mismatch(self):
        from predictions import compare

        with self.assertRaisesRegex(ValueError, "mismatch"):
            compare(dict(reserved_loss=0.4), dict(reserved_loss=0.401), "test")

    def test_digit_domains(self):
        from unittest.mock import patch

        from analysis import rows
        from release_analysis import digits

        for key, value in [("temperature", 1000), ("ece", -1), ("loss", -1)]:

            def tamper(src, name):
                block = rows(src, name)
                if name == "optical":
                    block[0][key] = value
                return block

            with (
                patch("release_analysis.rows", side_effect=tamper),
                self.assertRaises(ValueError),
            ):
                digits("release", [])

    def test_failure_charge(self):
        from unittest.mock import patch

        import modern
        import timed_search

        data = (
            (
                (torch.randn(16, 3, 32, 32), torch.zeros(16, dtype=torch.long)),
                None,
                None,
            ),
            10,
        )
        jobs = [
            (modern.train, ("cpu", "norm", 12, 0.001, "tune")),
            (timed_search.tune, ("norm", 12, 0.001, 50)),
        ]
        for fn, args in jobs:
            with patch.object(
                modern.Suite,
                "step",
                side_effect=[None] * 3 + [FloatingPointError("injected")],
            ):
                r = fn(modern.PILOT[0], data, *args)
            self.assertEqual((r["attempted_steps"], r["completed_steps"]), (4, 3))
            self.assertGreater(r["seconds"], 0)
            self.assertIn("failure", r)

    def test_failed_validation_serializes(self):
        import json
        from unittest.mock import patch

        import modern

        ds = (
            (
                (torch.randn(16, 3, 32, 32), torch.zeros(16, dtype=torch.long)),
                None,
                None,
            ),
            10,
        )
        with patch("modern.evaluate", return_value=(0.0, float("nan"))):
            r = modern.train(modern.PILOT[0], ds, "cpu", "norm", 10, 0.001, "tune")
        self.assertIn("failure", r)
        self.assertEqual(r["curve"], [])
        json.dumps(r, allow_nan=False)

    def test_svhn_failures(self):
        from unittest.mock import patch

        import svhn

        parts = svhn.corpus(True)
        for target, phase, err in [
            ("ResNet20", "initialization", torch.cuda.OutOfMemoryError),
            ("Suite.step", "training", UnsupportedGradientError),
            ("logits", "validation", torch.cuda.OutOfMemoryError),
        ]:
            with patch("svhn." + target, side_effect=err("injected")):
                r = svhn.trial(
                    dict(svhn.STUDY, batch=4, epochs=1),
                    "cpu",
                    parts,
                    "joint",
                    1,
                    0.001,
                    False,
                    None,
                )
            self.assertEqual((r["failure"], r["failure_phase"]), (err.__name__, phase))
            with self.assertRaises(RuntimeError):
                svhn.report([r], [1])

    def test_svhn_selection_and_report(self):
        import svhn

        cfg = dict(tuning=[1], rates={k: [0.1, 0.2] for k in svhn.METHODS})
        runs = [
            dict(method=k, seed=1, lr=lr, val_loss=0.5, val_acc=0.6)
            for k in svhn.METHODS
            for lr in cfg["rates"][k]
        ]
        self.assertEqual(svhn.select_rates(runs, cfg)["adamw"], 0.1)
        runs[0]["failure"] = "loss"
        self.assertEqual(svhn.select_rates(runs, cfg)["adamw"], 0.2)
        runs[1]["failure"] = "loss"
        with self.assertRaises(RuntimeError):
            svhn.select_rates(runs, cfg)
        seeds = range(20)
        tests = [
            dict(
                seed=s,
                method=k,
                loss=1.0 + (s / 100 if k == "joint" else 0),
                scaled_loss=1.0,
                acc=0.6,
                confidence=0.6,
                scaled_confidence=0.6,
                ece=0.1,
                scaled_ece=0.1,
                seconds_to_target=2.0 if s < 12 else None,
                seconds=4.0,
            )
            for s in seeds
            for k in svhn.METHODS
        ]
        summary, pairs = svhn.report(tests, seeds)
        self.assertEqual(summary["joint"]["censored"], 8)
        self.assertEqual(summary["joint"]["successes"], 12)
        self.assertAlmostEqual(pairs["loss"]["mean"], 0.095)
        with self.assertRaises(ValueError):
            svhn.report(tests[:-1], seeds)

    def test_svhn_missing_test_prevents_study(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import svhn

        with (
            tempfile.TemporaryDirectory() as td,
            patch("svhn.torch.cuda.is_available", return_value=True),
            patch("svhn.check_files", side_effect=FileNotFoundError("missing test")),
            patch("svhn.trial") as trial,
        ):
            target = Path(td) / "test"
            with self.assertRaises(FileNotFoundError):
                svhn.main(target, full=True)
            self.assertFalse(target.exists())
            trial.assert_not_called()

    def test_nonfinite_gradients(self):
        m = nn.Linear(4, 3)
        opt = Geometry([m])
        m(torch.ones(8, 4)).sum().backward()
        m.weight.grad[0, 0] = float("inf")
        with self.assertRaises(FloatingPointError):
            opt.step()
        self.assertFalse(opt.state)
        opt.close()


def hard_cases(n):
    g = torch.Generator().manual_seed(n)
    x = torch.randn(n, 8, generator=g)
    d = x @ torch.randn(8, 4, generator=g)
    yield "collinear", x, d
    x = x[:, :1].expand(n, 8) + torch.randn(n, 8, generator=g) * 0.0001
    d = x[:, :4] + torch.randn(n, 4, generator=g) * 0.0001
    yield "near_rank_one", x, d


def reference(x, d):
    # Independent LU solution of the original unsymmetrized formula in binary64.
    x, d = x.double(), d.double()
    a = x.square().sum() / len(x)
    c = d.square().sum() / len(d)
    r = torch.linalg.solve(torch.eye(x.shape[1], dtype=x.dtype) + x.T @ x / a, x.T @ d)
    q = d.T @ (d - x @ r / a) / c
    return torch.linalg.solve(torch.eye(d.shape[1], dtype=d.dtype) + q.T, r.T).T


if __name__ == "__main__":
    unittest.main()

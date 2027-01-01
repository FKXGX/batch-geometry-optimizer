"""Regression and independent reference checks. CPU except for the gated CUDA test."""

import math
import unittest as ut

import numpy as np
import torch
from torch import nn

import core as C
from geometry import Geometry, factors, filtered
from modern import ResNet, Suite, Transformer
from replay import compare

torch.set_num_threads(1)


class Tests(ut.TestCase):
    def setUp(self):
        torch.manual_seed(55)
        self.rng = np.random.default_rng(42)

    def test_reference(self):
        for n, i, o in [
            (1, 4, 1),
            (4, 90, 3),
            (30, 12, 30),
            (256, 3, 7),
            (257, 7, 3),
            (513, 20, 6),
        ]:
            x = torch.randn(n, i, dtype=torch.double)
            d = torch.randn(n, o, dtype=torch.double)
            for lam in (0.0, 0.1, 1.0, 4.0):
                base = x.T @ torch.linalg.solve(
                    torch.eye(n)
                    + x @ x.T * n / x.square().sum()
                    + lam * d @ d.T * n / d.square().sum(),
                    d,
                )
                for route in ["feature", "sample", "auto"]:
                    torch.testing.assert_close(
                        filtered(x, d, lam, route=route), base, rtol=1e-8, atol=1e-10
                    )

    def test_legacy_threshold(self):
        x = torch.randn(3136, 16)
        d = torch.randn_like(x)
        actual = filtered(x, d)
        self.assertFalse(torch.allclose(actual, x.T @ d))
        torch.testing.assert_close(
            actual.double(), filtered(x.double(), d.double()), atol=1e-5, rtol=1e-3
        )

    def test_scale_and_permutation(self):
        x = torch.randn(60, 12)
        d = torch.randn(60, 4)
        ix = torch.randperm(60)
        r = filtered(x, d)
        torch.testing.assert_close(
            filtered(x[ix] * 1e20, d[ix] * 1e-20), r, atol=1e-5, rtol=1e-4
        )
        torch.testing.assert_close(
            filtered(x.half(), d.half()), filtered(x.half().float(), d.half().float())
        )

    def test_degenerate(self):
        x = torch.ones(300, 10)
        d = torch.ones(300, 3)
        for t, z in ((x * 0, d), (x, d * 0), (x * 0, d * 0)):
            torch.testing.assert_close(filtered(t, z), torch.zeros(10, 3))
        torch.testing.assert_close(
            filtered(x, d), x.T @ d / 601, rtol=0.001, atol=0.0002
        )

    def test_reject(self):
        x = torch.rand(3, 5)
        for a, b, w in [
            (x, x, -1),
            (x, x, math.nan),
            (x, x[:2], 1),
            (x[:0], x[:0], 1),
            (x.int(), x, 1),
        ]:
            with self.assertRaises(ValueError):
                filtered(a, b, w)
        with self.assertRaises((torch.linalg.LinAlgError, FloatingPointError)):
            filtered(x * math.nan, x)
        with self.assertRaises(TypeError):
            Geometry([nn.BatchNorm1d(5)])
        with self.assertRaises(ValueError):
            factors(nn.Conv2d(2, 2, 1, groups=2), x, x)

    def test_gradcheck(self):
        for route in ["sample", "feature"]:
            args = tuple(
                torch.randn(5, i, dtype=torch.double, requires_grad=True)
                for i in [3, 2]
            )
            self.assertTrue(
                torch.autograd.gradcheck(lambda x, d: filtered(x, d, route=route), args)
            )

    def test_factor_gradients(self):
        for m, x in [
            (nn.Linear(8, 3), torch.randn(7, 4, 8)),
            (nn.Conv2d(3, 7, 3, 2, 2, dilation=2), torch.randn(5, 3, 17, 17)),
        ]:
            m = m.double()
            opt = Geometry([m])
            z = m(x.double())
            z.square().mean().backward()
            a, d = opt.cache[m.weight][0]
            torch.testing.assert_close((d.T @ a).reshape_as(m.weight), m.weight.grad)
            opt.step()
            self.assertFalse(opt.cache)
            opt.close()

    def test_reused(self):
        m = nn.Linear(7, 4, bias=False)
        opt = Geometry([m])
        x = torch.randn(10, 7)
        (m(x[:5]).sum() + m(x[5:]).sum()).backward()
        opt.step()
        torch.testing.assert_close(
            opt.state[m.weight]["velocity"], 0.1 * filtered(x, torch.ones(10, 4)).T
        )
        with self.assertRaises(RuntimeError):
            opt.step()
        opt.close()

    def test_multistep(self):
        for k, w in [("joint", 1.0), ("input", 0.0), ("norm", None)]:
            m = nn.Linear(8, 3, bias=False).double()
            opt = Geometry([m], 0.002, w)
            a = m.weight.detach().numpy().T.copy()
            mem = C.L.state([a], k)
            for t in range(1, 8):
                x = torch.randn(12, 8, dtype=torch.double)
                d = torch.randn(12, 3, dtype=torch.double)
                opt.zero_grad()
                m(x).backward(d)
                opt.step()
                C.step([a], [(x.numpy(), d.numpy())], mem, k, t, 0.002)
                np.testing.assert_allclose(m.weight.detach().numpy(), a.T, atol=1e-10)
            opt.close()

    def test_overflow_is_atomic(self):
        m = nn.Linear(3, 4, bias=False)
        opt = Geometry([m], weight=None)
        before = m.weight.detach().clone()
        m.weight.grad = torch.full_like(m.weight, 1e30)
        with self.assertRaises(FloatingPointError):
            opt.step()
        torch.testing.assert_close(m.weight, before)

    def test_repeated_rows_scale_both_grams(self):
        x = torch.randn(11, 7, dtype=torch.double)
        d = torch.randn(11, 5, dtype=torch.double)
        a = x @ x.T * 11 / x.square().sum()
        b = d @ d.T * 11 / d.square().sum()
        expected = x.T @ torch.linalg.solve(torch.eye(11) + 2 * a + 2 * b, d)
        torch.testing.assert_close(
            filtered(x.repeat(2, 1), d.repeat(2, 1) / 2), expected
        )

    def test_sgd_adamw(self):
        for k in ["sgd", "adamw"]:
            p = nn.Parameter(torch.randn(8, 3, dtype=torch.double))
            o = (
                torch.optim.AdamW([p], lr=0.003)
                if k == "adamw"
                else torch.optim.SGD([p], lr=0.003, momentum=0.9, weight_decay=0.01)
            )
            a = p.detach().numpy().copy()
            mem = C.L.state([a], k)
            for t in range(1, 7):
                x = self.rng.normal(size=(11, 8))
                d = self.rng.normal(size=(11, 3))
                p.grad = torch.from_numpy(x.T @ d)
                o.step()
                C.step([a], [(x, d)], mem, k, t, 0.003)
                np.testing.assert_allclose(p.detach().numpy(), a, atol=1e-10)

    def test_muon(self):
        # Independent SVD evaluation of the five-step scalar polynomial, before the AdamW head.
        for shape in [(12, 5), (5, 12)]:
            p = self.rng.normal(size=shape)
            h = np.zeros((shape[1], 3))
            mem = C.L.state([p, h], "muon")
            v = 0
            for t in range(1, 5):
                x = self.rng.normal(size=(23, shape[0]))
                d = self.rng.normal(size=(23, shape[1]))
                g = x.T @ d
                v = 0.9 * v + g
                m = g + 0.9 * v
                u, s, z = np.linalg.svd(m, full_matrices=False)
                s /= np.linalg.norm(m) + 1e-7
                for _ in range(5):
                    s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
                q = p * 0.9997 - 0.03 * ((u * s) @ z) * math.sqrt(
                    max(1, shape[1] / shape[0])
                )
                C.step([p, h], [(x, d), (d, np.ones((23, 3)))], mem, "muon", t, 0.03)
                np.testing.assert_allclose(p, q, atol=1e-10)

    def test_native_muon_storage(self):
        m = ResNet(10, 4)
        o = Suite(m, "muon", 0.01)
        p, v = o.alias[0]
        self.assertEqual(p.data_ptr(), v.data_ptr())
        q = p.detach().clone()
        m(torch.randn(3, 3, 32, 32)).sum().backward()
        o.step(0.01)
        self.assertFalse(torch.equal(p, q))

    def test_causality(self):
        m = Transformer(20, 16, True)
        x = torch.randint(20, (4, 32))
        y = x.clone()
        y[:, 11:] = 1
        torch.testing.assert_close(m(x)[:, :11], m(y)[:, :11])

    def test_replay_guards(self):
        r = dict(acc=0.5, loss=1.0, curve=[[1, 0.5, 1.0, 3.0]])
        for z in [
            dict(loss=1.1),
            dict(acc=math.nan),
            dict(curve=[]),
            dict(failed=True),
            dict(curve=[[1, 0.4, 1.0, 3.0]]),
        ]:
            with self.assertRaises(ValueError):
                compare(r, r | z, 1e-6)
        self.assertEqual(compare(r, r | dict(curve=[[1, 0.5, 1.0, 90.0]]), 0), 0)

    @ut.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_cuda(self):
        x, d = torch.randn(500, 32), torch.randn(500, 8)
        torch.testing.assert_close(
            filtered(x, d), filtered(x.cuda(), d.cuda()).cpu(), atol=1e-4, rtol=1e-3
        )
        m = ResNet(10, 4).cuda()
        o = Suite(m, "joint", 0.01)
        m(torch.randn(3, 3, 32, 32, device="cuda")).sum().backward()
        o.step(0.01)
        o.close()


if __name__ == "__main__":
    ut.main()

"""Matrix filters for eager PyTorch. Rows are observations, tokens or unfolded patches."""

import math

import torch
from torch import nn
from torch.nn.functional import unfold


def rms_factor(x):
    # Avoid overflow when only one factor has large units.
    peak = x.abs().amax().clamp_min(torch.finfo(x.dtype).tiny)
    y = x / peak
    scale = (y.square().sum() / len(x)).sqrt().clamp_min(torch.finfo(x.dtype).tiny)
    return y / scale, peak * scale


def solve(a, b):
    # a is a positive semidefinite Gram. Symmetrize Schur products for roundoff.
    k = (a + a.T) * 0.5
    k.diagonal().add_(1)
    return torch.cholesky_solve(b, torch.linalg.cholesky(k))


def filtered(x, d, weight=1.0, *, route="auto"):
    """Exact X.T @ inv(I + A + weight*B) @ D. Returns FP32 for low precision."""
    if x.ndim != 2 or d.ndim != 2 or not x.numel() or not d.numel() or len(x) != len(d):
        raise ValueError("incompatible or empty factors")
    if x.device != d.device or not all(a.is_floating_point() for a in (x, d)):
        raise ValueError("use floating factors on the same device")
    if (
        not math.isfinite(weight)
        or weight < 0
        or route not in ("auto", "sample", "feature")
    ):
        raise ValueError("invalid filter")
    dtype = torch.float64 if torch.float64 in (x.dtype, d.dtype) else torch.float32
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, sx = rms_factor(x.to(dtype))
        d, sd = rms_factor(d.to(dtype))
        if route == "sample" or (
            route == "auto" and len(x) <= max(x.size(1), d.size(1) if weight else 0)
        ):
            a = x @ x.T
            if weight:
                a.addmm_(d, d.T, alpha=weight)
            r = x.T @ solve(a, d)
        else:
            r = solve(x.T @ x, x.T @ d)
            if weight:
                # U0 = D - X R0 in normalized units. Avoid an n by n array.
                q = d.T @ (d - x @ r)
                r = solve(q * weight, r.T).T
        r = r * (sx * sd)
        if not torch.isfinite(r).all():
            raise FloatingPointError("invalid filtered gradient")
        return r


def factors(layer, x, d):
    if isinstance(layer, nn.Conv2d):
        if (
            layer.groups != 1
            or layer.padding_mode != "zeros"
            or isinstance(layer.padding, str)
            or x.ndim != 4
        ):
            raise ValueError(
                "requires ungrouped batched Conv2d with numeric zero padding"
            )
        x = unfold(
            x, layer.kernel_size, layer.dilation, layer.padding, layer.stride
        ).transpose(1, 2)
        d = d.permute(0, 2, 3, 1)
    return x.reshape(-1, x.shape[-1]), d.reshape(-1, d.shape[-1])


class Geometry(torch.optim.Optimizer):
    """Optimize Linear and Conv2d weights only. Apply another optimizer to remaining parameters.
    Call zero_grad before forward, one unscaled backward, step, and close when done.
    weight=None is the gradient-only normalized momentum control.
    """

    def __init__(self, layers, lr=0.003, weight=1.0, weight_decay=0.01):
        layers = list(layers)
        if not all(isinstance(m, (nn.Linear, nn.Conv2d)) for m in layers):
            raise TypeError("expected Linear or Conv2d")
        if len(set(m.weight for m in layers)) != len(layers):
            raise ValueError("pass each weight once")
        if any(
            not math.isfinite(z) or z < 0
            for z in [lr, weight_decay, 0 if weight is None else weight]
        ):
            raise ValueError("invalid multiplier")
        super().__init__(
            [m.weight for m in layers],
            dict(lr=lr, weight_decay=weight_decay, weight=weight),
        )
        self.cache = {}
        self.handles = (
            []
            if weight is None
            else [m.register_forward_hook(self._hook) for m in layers]
        )

    def _hook(self, m, args, out):
        if not out.requires_grad:
            return
        x = args[0].detach()

        def save(d):
            self.cache.setdefault(m.weight, []).append(factors(m, x, d.detach()))

        out.register_hook(save)

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.cache.clear()

    def zero_grad(self, set_to_none=True):
        self.cache.clear()
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        updates = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
                if group["weight"] is None:
                    r = p.grad.flatten(1).to(dtype)
                else:
                    if not self.cache.get(p):
                        raise RuntimeError(
                            "missing factors, call zero_grad before forward"
                        )
                    xs, ds = zip(*self.cache[p])

                    def join(a):
                        return a[0] if len(a) == 1 else torch.cat(a)

                    r = filtered(join(xs), join(ds), group["weight"]).T.to(dtype)
                m = self.state[p].get("velocity")
                v = 0.1 * r if m is None else 0.9 * m + 0.1 * r
                z = 0.7 * v + 0.3 * r
                den = (z.square().mean(1, keepdim=True) + 1e-16).sqrt()
                if not torch.isfinite(den).all():
                    raise FloatingPointError("RMS overflow; use FP64 master parameters")
                u = z / den
                if not torch.isfinite(u).all():
                    raise FloatingPointError("invalid update")
                updates.append((p, v, u, group))
        for p, v, u, g in updates:
            self.state[p]["velocity"] = v
            p.mul_(1 - g["lr"] * g["weight_decay"]).add_(
                u.reshape_as(p), alpha=-g["lr"]
            )
        self.cache.clear()
        return loss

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
    sample = route == "sample" or (
        route == "auto" and len(x) <= max(x.size(1), d.size(1) if weight else 0)
    )
    # Large skinny Grams can have condition numbers of order n.
    work_dtype = torch.float64 if not sample and len(x) >= 2048 else dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        raw_x, raw_d = x, d
        x, sx = rms_factor(x.to(work_dtype))
        d, sd = rms_factor(d.to(work_dtype))
        if work_dtype == torch.float32 and not torch.isfinite(sx * sd):
            # For extreme inputs avoid both rounded normalization and spurious
            # sample-solve residuals when the raw double-precision cross Gram is zero.
            x, sx = rms_factor(raw_x.double())
            d, sd = rms_factor(raw_d.double())
            cross = raw_x.double().T @ raw_d.double()
            if not torch.count_nonzero(cross) and not (
                raw_x.requires_grad or raw_d.requires_grad
            ):
                return cross.to(dtype)
        if sample:
            a = x @ x.T
            if weight:
                a.addmm_(d, d.T, alpha=weight)
            r = x.T @ solve(a, d)
        else:
            r = solve(x.T @ x, x.T @ d)
            if weight:
                # U = D - X R and X.T U = R in normalized units.
                # D.T U = U.T U + R.T R avoids subtracting large nearly equal Grams.
                u = d - x @ r
                q = u.T @ u + r.T @ r
                r = solve(q * weight, r.T).T
        scale = sx * sd
        if not torch.isfinite(scale) or scale == 0:
            # Preserve exact cancellation even if the two scales overflow in FP32.
            r = (r.double() * sx.double() * sd.double()).to(dtype)
        else:
            r = (r * scale).to(dtype)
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


class UnsupportedGradientError(RuntimeError):
    """The measured gradient is inconsistent with captured layer factors."""


def check_gradient(x, d, grad):
    """Reject unmodeled gradients before touching any optimizer state or weight."""
    if (
        grad.dtype not in (torch.float32, torch.float64)
        or x.dtype != grad.dtype
        or d.dtype != grad.dtype
    ):
        raise UnsupportedGradientError(
            "use matching FP32 or FP64 factors and master weights without AMP"
        )
    if grad.is_sparse:
        raise UnsupportedGradientError("sparse gradients are unsupported")
    with torch.autocast(device_type=x.device.type, enabled=False):
        actual = grad.flatten(1)
        reconstructed = d.T @ x
        if not torch.isfinite(actual).all() or not torch.isfinite(reconstructed).all():
            raise FloatingPointError("nonfinite weight gradient")
        # A scale-relative Frobenius test allows for kernel reduction order.
        # No absolute floor: zero factors must never mask even a small extra term.
        scale = torch.maximum(
            actual.abs().amax(), reconstructed.abs().amax()
        ).clamp_min(torch.finfo(actual.dtype).tiny)
        left = actual / scale
        right = reconstructed / scale
        tol = 1e-10 if grad.dtype == torch.float64 else 2e-4
        if torch.linalg.vector_norm(left - right) > tol * torch.maximum(
            torch.linalg.vector_norm(left), torch.linalg.vector_norm(right)
        ):
            raise UnsupportedGradientError(
                "weight gradient differs from captured factors. Remove direct weight penalties, "
                "gradient edits or sharing outside the registered module. For L2 shrinkage "
                "use decoupled weight_decay, or use weight=None for the raw-gradient control."
            )


class Geometry(torch.optim.Optimizer):
    """Optimize Linear and Conv2d weights only. Apply another optimizer to remaining parameters.
    Call zero_grad before forward, one unscaled backward, step, and close when done.
    Filtered modes require FP32/64 and reject gradients outside the captured
    factors up to a relative numerical tolerance. No gradient clipping or AMP.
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
        self._filtered = weight is not None
        self.cache = {}
        self.handles = (
            []
            if weight is None
            else [m.register_forward_hook(self._hook) for m in layers]
        )

        self._backward_seen = False
        if self._filtered:
            weights = [m.weight for m in layers if m.weight.requires_grad]
            if weights:
                self.handles.append(
                    torch.autograd.graph.register_multi_grad_hook(
                        weights, self._check_backward, mode="all"
                    )
                )

    def _check_backward(self, gradients):
        if self._backward_seen:
            raise UnsupportedGradientError(
                "multiple backward passes require zero_grad between steps"
            )
        self._backward_seen = True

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
        self._backward_seen = False
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        updates = []
        for group in self.param_groups:
            lr, decay, weight = group["lr"], group["weight_decay"], group["weight"]
            if self._filtered != (weight is not None):
                raise ValueError("cannot change filter mode after hook registration")
            if any(
                not math.isfinite(z) or z < 0
                for z in (lr, decay, weight if weight is not None else 0)
            ):
                raise ValueError("invalid step multiplier")
            scale = 1 - lr * decay
            for p in group["params"]:
                if p.grad is None:
                    if self.cache.get(p):
                        raise UnsupportedGradientError(
                            "captured factors but missing parameter gradient"
                        )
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

                    x, d = join(xs), join(ds)
                    check_gradient(x, d, p.grad)
                    r = filtered(x, d, group["weight"]).T.to(dtype)
                m = self.state.get(p, {}).get("velocity")
                v = 0.1 * r if m is None else 0.9 * m + 0.1 * r
                z = 0.7 * v + 0.3 * r
                den = (z.square().mean(1, keepdim=True) + 1e-16).sqrt()
                if not torch.isfinite(den).all():
                    raise FloatingPointError("RMS overflow; use FP64 master parameters")
                u = z / den
                if not torch.isfinite(u).all():
                    raise FloatingPointError("invalid update")
                # Stage in parameter precision, including the final cast and decay.
                # A finite normalized direction alone does not ensure a finite weight.
                limit = torch.finfo(p.dtype).max
                if max(lr, abs(scale)) > limit:
                    raise FloatingPointError("step multiplier outside parameter range")
                candidate = p.mul(scale).add_(u.reshape_as(p), alpha=-lr)
                if not torch.isfinite(candidate).all() or not torch.isfinite(v).all():
                    raise FloatingPointError("nonfinite proposed optimizer state")
                updates.append((p, v, candidate))
        for p, v, candidate in updates:
            self.state[p]["velocity"] = v
            p.copy_(candidate)
        self.cache.clear()
        return loss

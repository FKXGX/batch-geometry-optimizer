"""Small-scale PyTorch tests. One worker, native baseline optimizers, held-out evaluation."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from datasets import cifar, verified
from geometry import Geometry, UnsupportedGradientError
from protocol import EXTEND, PILOT


class Residual(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(w, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(),
            nn.Conv2d(w, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
        )

    def forward(self, x):
        return F.relu(x + self.branch(x))


class ResNet(nn.Module):
    def __init__(self, n, w):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, w, 4, 4, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(),
            Residual(w),
            nn.AvgPool2d(2),
            Residual(w),
        )
        self.head = nn.Linear(w, n)

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))


class Block(nn.Module):
    def __init__(self, w, causal):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.qkv = nn.Linear(w, w * 3)
        self.proj = nn.Linear(w, w)
        self.ff = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, w * 2), nn.GELU(), nn.Linear(w * 2, w)
        )
        self.causal = causal

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, t, 3, 4, w // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, w))
        return x + self.ff(x)


class Transformer(nn.Module):
    def __init__(self, n, w, lm):
        super().__init__()
        self.lm = lm
        self.embed = nn.Embedding(n, w) if lm else nn.Conv2d(3, w, 8, 8)
        self.pos = nn.Parameter(torch.randn(1, 32 if lm else 16, w) * 0.02)
        self.body = nn.Sequential(Block(w, lm), Block(w, lm), nn.LayerNorm(w))
        self.head = nn.Linear(w, n)

    def forward(self, x):
        t = self.embed(x)
        if not self.lm:
            t = t.flatten(2).transpose(1, 2)
        h = self.body(t + self.pos)
        return self.head(h if self.lm else h.mean(1))


class Suite:
    def __init__(self, model, k, lr, *, historical=False):
        self.model = model
        self.alias = []
        self.geom = None
        if k == "adamw":
            self.opts = [
                (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01), 1)
            ]
        elif k == "sgd":
            self.opts = [
                (
                    torch.optim.SGD(
                        model.parameters(), lr=lr, momentum=0.9, weight_decay=0.01
                    ),
                    1,
                )
            ]
        else:
            layers = [
                m
                for m in model.modules()
                if isinstance(m, (nn.Conv2d, nn.Linear)) and m != model.head
            ]
            other = [
                p for p in model.parameters() if p not in {m.weight for m in layers}
            ]
            if k == "muon":
                # Flat views share storage. PyTorch Muon accepts 2D matrices only.
                self.alias = [
                    (
                        m.weight,
                        nn.Parameter(m.weight.detach().view(m.weight.shape[0], -1)),
                    )
                    for m in layers
                ]
                opt = torch.optim.Muon(
                    [v for p, v in self.alias], lr=lr, momentum=0.95, weight_decay=0.01
                )
            else:
                if historical:
                    from frozen_v2.geometry import Geometry as optimizer_class
                else:
                    optimizer_class = Geometry
                opt = self.geom = optimizer_class(
                    layers,
                    lr,
                    {"norm": None, "input": 0.0, "joint": 1.0, "weak": 0.1}[k],
                )
            factor = 0.1 if k == "muon" else 1.0
            self.opts = [
                (opt, 1.0),
                (torch.optim.AdamW(other, lr=lr * factor, weight_decay=0.01), factor),
            ]

    def clear(self):
        self.model.zero_grad(set_to_none=True)
        for o, _ in self.opts:
            o.zero_grad(set_to_none=True)

    def step(self, lr):
        for p, v in self.alias:
            v.grad = p.grad.flatten(1)
        for o, s in self.opts:
            for g in o.param_groups:
                g["lr"] = lr * s
            o.step()

    def memory(self):
        return sum(
            t.numel() * t.element_size()
            for o, _ in self.opts
            for s in o.state.values()
            for t in s.values()
            if torch.is_tensor(t)
        )

    def close(self):
        if self.geom:
            self.geom.close()


def load(n):
    if n:
        return [(torch.from_numpy(x), torch.from_numpy(y)) for x, y in cifar(n)], n
    s = verified("novel.txt").read_text()
    vocab = {c: i for i, c in enumerate(sorted(set(s)))}
    ids = torch.tensor([vocab[c] for c in s])
    a, b = int(0.8 * len(s)), int(0.9 * len(s))
    return [ids[:a], ids[a:b], ids[b:]], len(vocab)


def batch(pair, ix, lm, device):
    if lm:
        z = pair[ix[:, None] + torch.arange(33)].to(device)
        return z[:, :-1], z[:, 1:]
    return pair[0][ix].to(device).float().div_(63.75).sub_(2), pair[1][ix].to(device)


@torch.no_grad()
def evaluate(model, data, lm, device, num):
    model.eval()
    acc = loss = count = 0
    for ix in torch.arange(num).split(64):
        x, y = batch(data, ix * 32 if lm else ix, lm, device)
        z = model(x).flatten(0, 1) if lm else model(x)
        y = y.flatten()
        acc += int((z.argmax(1) == y).sum())
        loss += float(F.cross_entropy(z, y, reduction="sum"))
        count += y.numel()
    model.train()
    return acc / count, loss / count


def train(config, dataset, device, method, seed, lr, split, *, historical=False):
    net, n, w, b, h = config
    (data, val, test), classes = dataset
    lm = not n
    torch.manual_seed(seed)
    model = (ResNet(classes, w) if net == "res" else Transformer(classes, w, lm)).to(
        device
    )
    opt = Suite(model, method, lr, historical=historical)
    ix = torch.randint(
        len(data) - 32 if lm else len(data[0]),
        (h, b),
        generator=torch.Generator().manual_seed(seed + 5000),
    )
    gpu = device.startswith("cuda")

    def sync():
        if gpu:
            torch.cuda.synchronize()

    if gpu:
        torch.cuda.reset_peak_memory_stats()
    row = dict(
        net=net,
        n=n,
        width=w,
        batch=b,
        horizon=h,
        params=sum(p.numel() for p in model.parameters()),
        method=method,
        seed=seed,
        lr=lr,
        split=split,
        device=device,
        curve=[],
    )
    seconds = 0.0
    completed = 0
    try:
        for t, idx in enumerate(ix, 1):
            sync()
            start = time.perf_counter()
            try:
                x, y = batch(data, idx, lm, device)
                opt.clear()
                z = model(x)
                loss = F.cross_entropy(z.reshape(-1, classes), y.reshape(-1))
                if not torch.isfinite(loss):
                    raise FloatingPointError("loss")
                loss.backward()
                opt.step(lr * (0.55 + 0.45 * math.cos(math.pi * (t - 1) / (h - 1))))
                sync()
            finally:
                seconds += time.perf_counter() - start
            completed += 1
            if t == h // 2 or t == h:
                acc, loss_val = evaluate(model, val, lm, device, 64 if lm else 640)
                if not (math.isfinite(acc) and math.isfinite(loss_val)):
                    raise FloatingPointError("invalid validation checkpoint")
                row["curve"].append([t, acc, loss_val, seconds])
        a, ce = (
            evaluate(model, test, lm, device, 256 if lm else 2000)
            if split == "eval"
            else row["curve"][-1][1:3]
        )
        if not math.isfinite(ce) or not math.isfinite(a):
            raise FloatingPointError("score")
        row.update(acc=a, loss=ce)
    except (
        FloatingPointError,
        torch.linalg.LinAlgError,
        UnsupportedGradientError,
        torch.cuda.OutOfMemoryError,
    ) as e:
        row.update(acc=0.0, loss=50.0, failure=str(e) or type(e).__name__)
    finally:
        opt.close()
    return dict(
        **row,
        steps=completed,
        attempted_steps=t,
        completed_steps=completed,
        seconds=seconds,
        state=opt.memory(),
        gpu_peak=torch.cuda.max_memory_allocated() if gpu else None,
    )


def run(path, device, extended, historical=False):
    torch.set_num_threads(1)
    rng = random.Random(778)
    grid = {k: [0.001, 0.004] for k in ("adamw", "norm", "input", "joint", "weak")}
    grid.update(sgd=[0.03, 0.1], muon=[0.01, 0.04])
    prev = None
    with Path(path).open("x") as out:
        for c in EXTEND if extended else PILOT:
            if c[1] != prev:
                dataset = load(c[1])
            prev = c[1]

            def jobs(j):
                rng.shuffle(j)
                rows = []
                for job in j:
                    row = train(c, dataset, device, *job, historical=historical)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    rows.append(row)
                return rows

            tune = jobs([(k, 1100, r, "tune") for k in grid for r in grid[k]])
            best = {
                k: min(
                    (a["loss"], -a["acc"], a["lr"]) for a in tune if a["method"] == k
                )[2]
                for k in grid
            }
            print(c, best, flush=True)
            jobs([(k, s, best[k], "eval") for k in grid for s in (1101, 1102, 1103)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--extend", action="store_true")
    p.add_argument(
        "--historical", action="store_true", help="Reproduce archived v2 only"
    )
    a = p.parse_args()
    run(a.out, a.device, a.extend, a.historical)

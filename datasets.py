"""Verify sources before decoding. No archive member gets extracted to disk."""

import hashlib
import io
import json
import pickle
import sys
import tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

root = Path("data")
files = json.loads(Path("v1/datasets.json").read_text())
for n, h in [
    (10, "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"),
    (100, "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"),
]:
    files[f"c{n}.tar.gz"] = dict(
        url=f"https://www.cs.toronto.edu/~kriz/cifar-{n}-python.tar.gz", sha256=h
    )
files["novel.txt"] = dict(
    url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    sha256="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
)
for name, h in [
    ("usps.bz2", "3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f"),
    ("usps.t.bz2", "a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e"),
]:
    files[name] = dict(
        url="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/"
        + name,
        sha256=h,
    )


files["optdigits.zip"] = dict(
    url="https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
    sha256="0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
)


def verified(name, fetch=False):
    f = root / name

    def check(stream):
        if hashlib.file_digest(stream, "sha256").hexdigest() != files[name]["sha256"]:
            raise ValueError(f"wrong digest {name}")

    if fetch and not f.exists():
        root.mkdir(exist_ok=True)
        with urlopen(files[name]["url"], timeout=300) as r:
            raw = r.read()
        check(io.BytesIO(raw))
        with f.open("xb") as h:
            h.write(raw)
    with f.open("rb") as h:
        check(h)
    return f


class Arrays(pickle.Unpickler):
    def find_class(self, module, name):
        return {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        }[module, name]


def cifar(n):
    train = []
    with tarfile.open(verified(f"c{n}.tar.gz"), "r|gz") as f:
        for m in f:
            key = m.name.split("/")[-1]
            if key not in ("train", "test", "test_batch") and not key.startswith(
                "data_batch_"
            ):
                continue
            if not m.isfile() or m.size > 180_000_000:
                raise ValueError(key)
            obj = Arrays(io.BytesIO(f.extractfile(m).read()), encoding="bytes").load()
            pair = (
                obj[b"data"].reshape(-1, 3, 32, 32),
                np.asarray(obj[b"labels" if n == 10 else b"fine_labels"]),
            )
            if key.startswith("test"):
                test = pair
            else:
                train.append(pair)
    x, y = map(np.concatenate, zip(*train))
    ix = np.random.default_rng(535).permutation(len(x))
    return [(x[ix[:45000]], y[ix[:45000]]), (x[ix[45000:]], y[ix[45000:]]), test]


if __name__ == "__main__":
    for name in files:
        print(verified(name, "--fetch" in sys.argv))

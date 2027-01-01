"""Read-only verification, including regeneration of the original database in a scratch directory."""

import hashlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def coverage(names, tracked):
    check(len(names) == len(set(names)), "duplicate manifest entry")
    diff = (set(names) | {"SHA256SUMS"}) ^ set(tracked)
    check(not diff, f"manifest inventory mismatch: {sorted(diff)}")


def manifest(root):
    names = []
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, f = line.split(maxsplit=1)
        names.append(f)
        check(digest(root / f) == h, f)
    if (root / ".git").exists():
        data = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        coverage(names, data.decode().rstrip("\0").split("\0"))


def main():
    if not __debug__:
        raise SystemExit("archive checks require normal Python mode")
    src = Path("v1")
    manifest(src)
    manifest(Path("."))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "copy"
        shutil.copytree(src, tmp)
        for f in ("verify.py", "integrity.py", "check_results.py"):
            subprocess.run([sys.executable, "-B", f], cwd=tmp, check=True)
        for name in ["trials.csv", "summary.csv", "contrasts.csv"]:
            check((tmp / name).read_bytes() == (src / name).read_bytes(), name)

        def rows(path):
            con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            check(
                con.execute("pragma integrity_check").fetchone() == ("ok",), str(path)
            )
            data = con.execute(
                "select * from trials order by stage,name,net,k,lr,seed"
            ).fetchall()
            con.close()
            return data

        check(rows(tmp / "runs.sqlite") == rows(src / "runs.sqlite"), "SQLite content")
    manifest(src)
    print(
        "Archived CSVs byte-identical. SQLite rows identical. Source manifest passed."
    )


if __name__ == "__main__":
    main()

"""Run adversarial numerical checks against the frozen and release implementations."""

import torch

from frozen_v2.geometry import filtered as old
from geometry import filtered
from test_release import hard_cases, reference


def main():
    torch.set_num_threads(1)
    print("rows,case,v2_relative_error,release_relative_error")
    for n in [3136, 32768, 131072]:
        for case, x, d in hard_cases(n):
            ref = reference(x, d)

            def relative(fn):
                try:
                    return float((fn(x, d) - ref).norm() / ref.norm())
                except torch.linalg.LinAlgError:
                    return "solve failed"

            print(n, case, relative(old), relative(filtered), sep=",")


if __name__ == "__main__":
    main()

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import josephus as J  # noqa: E402


def test_cpp_exam(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    cases = [(1, 1), (1, 7), (2, 1), (1000, 1), (1000, 10), (7, 0)] + [(int(rng.integers(1, 3000)), int(rng.integers(0, 40))) for _ in range(100)]
    big = [(10**18, 1), (10**18, 3), (123456789012345, 25)]
    inp = "\n".join(f"{n} {k}" for n, k in cases + big)
    out = [[None if v == "-" else int(v) for v in ln.split()] for ln in subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.splitlines()]
    for (n, k), (rec, k1, fast) in zip(cases, out):
        want = J.f_rec(n, k)
        assert rec == want and fast == want and (k1 == want if k == 1 else k1 is None)
    for (n, k), (_, k1, fast) in zip(big, out[len(cases):]):
        assert fast == J.f_dseq(n, k) and (k != 1 or k1 == J.f_k1(n))

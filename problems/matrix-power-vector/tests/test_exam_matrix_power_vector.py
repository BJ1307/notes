import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))


def test_exam_cpp(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    for n, k in ((1, 0), (2, 1), (3, 5), (4, 37), (5, 1000), (6, 3)):
        A = rng.standard_normal((n, n)) / np.sqrt(n) * 0.9
        x = rng.standard_normal(n)
        inp = f"{n} {k}\n" + " ".join(f"{v:.17g}" for v in A.ravel()) + "\n" + " ".join(f"{v:.17g}" for v in x)
        got = np.array(subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split(), float)
        want = np.linalg.matrix_power(A, k) @ x
        assert np.allclose(got, want, rtol=1e-9, atol=1e-12)

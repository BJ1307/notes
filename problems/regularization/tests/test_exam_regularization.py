import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import reg as R  # noqa: E402


def test_exam_cpp(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 6)); X[:, 1] += 0.8 * X[:, 0]
    y = X @ np.array([1.5, -1, 0, 0, 0.5, 0]) + rng.standard_normal(80)
    Z = (X - X.mean(0)) / X.std(0); yc = y - y.mean()
    for lam in (0.0, 0.05, 0.3, 2.0):
        inp = f"80 6 {lam}\n" + "\n".join(" ".join(f"{v:.17g}" for v in np.r_[Z[i], yc[i]]) for i in range(80))
        got = np.array(subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split(), float)
        assert np.allclose(got, R.lasso_cd(Z, yc, lam), atol=1e-8)

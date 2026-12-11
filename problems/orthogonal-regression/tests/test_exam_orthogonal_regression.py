import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import tls as T  # noqa: E402


def test_exam_cpp(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    for slope in (2.0, -0.5):
        x = rng.standard_normal(3000); y = slope * x + 0.5 * rng.standard_normal(3000)
        for delta in (1.0, 4.0):
            inp = f"3000 {delta}\n" + "\n".join(f"{a:.17g} {b:.17g}" for a, b in zip(x, y))
            a, b = map(float, subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split())
            assert abs(b - T.deming(x, y, delta)) < 1e-9 and abs(a - T.intercept(x, y, b)) < 1e-9
        assert abs(T.deming(x, y, 1.0) - T.tls(x, y)) < 1e-9

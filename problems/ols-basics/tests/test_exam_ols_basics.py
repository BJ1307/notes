import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run(exe, x, y):
    inp = f"{len(x)}\n" + "\n".join(f"{a:.17g} {b:.17g}" for a, b in zip(x, y))
    return subprocess.run([str(exe)], input=inp, capture_output=True, text=True)


def test_exam_cpp(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    for n in (2, 5, 1000):
        x = 1e6 + rng.standard_normal(n); y = 3 - 2 * x + rng.standard_normal(n)   # x 的均值很大：两遍算法仍然准
        a, b = map(float, run(exe, x, y).stdout.split())
        bb, aa = np.polyfit(x - 1e6, y, 1)
        assert abs(b - bb) < 1e-6 and abs(a - (aa - bb * 1e6)) < 2e-2   # 截距 = ȳ − b·x̄，x̄ = 1e6 会把斜率的微小误差放大
    assert run(exe, np.ones(5), np.arange(5.0)).returncode != 0                     # x 是常数：报错

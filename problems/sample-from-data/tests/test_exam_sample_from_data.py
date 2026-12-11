import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def test_exam_cpp(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    data = rng.exponential(2.0, 500)
    out = np.array(subprocess.run([str(exe)], input=f"500 200000 7\n" + " ".join(map(str, data)), capture_output=True, text=True, check=True).stdout.split(), float)
    assert out.min() >= data.min() and out.max() <= data.max()                       # 插值不会超出数据范围
    qs = np.linspace(0.05, 0.95, 19)
    assert np.allclose(np.quantile(out, qs), np.quantile(data, qs), rtol=0.03, atol=0.02)   # 分位数和数据一致
    single = subprocess.run([str(exe)], input="1 3 1\n4.5", capture_output=True, text=True, check=True).stdout.split()
    assert single == ["4.5", "4.5", "4.5"]
    assert subprocess.run([str(exe)], input="0 3 1\n", capture_output=True, text=True).returncode != 0

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import sample_exam as E  # noqa: E402


def _check(out, data):
    assert out.min() >= data.min() and out.max() <= data.max()                          # 插值不会超出数据范围
    qs = np.linspace(0.05, 0.95, 19)
    assert np.allclose(np.quantile(out, qs), np.quantile(data, qs), rtol=0.03, atol=0.02)   # 分位数和数据一致


def test_exam_cpp_and_python():
    exe = cpprun.compile_cpp(str(CODE / "sample_exam.cpp"))
    data = np.random.default_rng(0).exponential(2.0, 500)
    txt = "500 200000 7\n" + " ".join(map(str, data))
    _check(np.array(cpprun.run(exe, txt).split(), float), data)
    _check(E.sample_like(data, 200000, 7), data)
    out = subprocess.run([sys.executable, str(CODE / "sample_exam.py")], input="1 3 1\n4.5", capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["4.5", "4.5", "4.5"]
    assert cpprun.run(exe, "1 3 1\n4.5").split() == ["4.5", "4.5", "4.5"]

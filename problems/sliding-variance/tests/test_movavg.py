import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_sliding_variance", str(Path(__file__).resolve().parent.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 各题都有 exam.py，按路径加载，避免同名模块互相覆盖
import movavg as M  # noqa: E402


def brute(a, k):
    return [np.mean(a[max(0, i - k + 1):i + 1]) for i in range(len(a))]


def test_moving_average_and_variance():
    rng = np.random.default_rng(0)
    a = 100 + rng.standard_normal(500)
    for k in (1, 3, 50):
        m1, m2 = M.MovingAverage(k), exam.MovingAverage(k)
        r1, r2 = [m1.next(x) for x in a], [m2.next(x) for x in a]
        assert np.allclose(r1, brute(a, k)) and np.allclose(r2, brute(a, k))
    sv = exam.SlidingVariance(20)
    v = [sv.push(x) for x in a]
    ref = [np.var(a[max(0, i - 19):i + 1], ddof=1) if i else np.nan for i in range(len(a))]
    assert np.allclose(v[1:], ref[1:])
    assert M.window_means([1, 2, 3, 4, 5], 3) == [2.0, 3.0, 4.0]


def test_time_window_ema_and_pitfalls():
    w = M.TimeWindowMean(2.0)
    assert [w.add(t, x) for t, x in ((0, 1), (0.5, 2), (1.9, 3), (2.0, 4), (4.1, 5))] == [1.0, 1.5, 2.0, 3.0, 5.0]
    e = M.EMA(1.0)
    e.add(0, 0.0)
    assert abs(e.add(1.0, 1.0) - (1 - np.exp(-1))) < 1e-12
    x, ea, eb = M.drift_demo(n_big=20000, n_small=5000, k=1000)
    assert ea[-1] > 1e-4 and eb[-1] < 1e-12
    bad, good, lim = M.overflow_demo()
    assert good > lim and bad != good


def test_cpp(tmp_path):
    for src in ("movavg.cpp", "exam.cpp"):
        exe = tmp_path / src.replace(".cpp", "")
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / src), "-o", str(exe)], check=True)
    rng = np.random.default_rng(1)
    a = rng.standard_normal(200)
    out = subprocess.run([str(tmp_path / "movavg")], input="count 7\n" + "\n".join(f"0 {v:.17g}" for v in a),
                         capture_output=True, text=True, check=True).stdout.split()
    assert np.allclose(np.array(out, float), brute(a, 7))
    ts = np.cumsum(rng.exponential(1.0, 200))
    out = subprocess.run([str(tmp_path / "movavg")], input="time 5\n" + "\n".join(f"{t:.17g} {v:.17g}" for t, v in zip(ts, a)),
                         capture_output=True, text=True, check=True).stdout.split()
    w = M.TimeWindowMean(5.0)
    assert np.allclose(np.array(out, float), [w.add(t, v) for t, v in zip(ts, a)])
    out = subprocess.run([str(tmp_path / "exam")], input="7\n" + " ".join(f"{v:.17g}" for v in a), capture_output=True, text=True, check=True).stdout.split()
    vals = np.array([float(s) if s != "nan" and s != "-nan" else np.nan for s in out]).reshape(-1, 2)
    assert np.allclose(vals[:, 0], brute(a, 7))
    sv = exam.SlidingVariance(7)
    assert np.allclose(vals[1:, 1], [sv.push(v) for v in a][1:])

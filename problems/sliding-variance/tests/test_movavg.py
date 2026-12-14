import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import extensions as X  # noqa: E402
import moving_average_exam as MA  # noqa: E402
import movavg as M  # noqa: E402
import sliding_variance_exam as SV  # noqa: E402


def brute(a, k):
    return [np.mean(a[max(0, i - k + 1):i + 1]) for i in range(len(a))]


def test_moving_average_and_variance():
    rng = np.random.default_rng(0)
    a = 100 + rng.standard_normal(500)
    for k in (1, 3, 50):
        m1, m2 = M.MovingAverage(k), MA.MovingAverage(k)
        r1, r2 = [m1.next(x) for x in a], [m2.next(x) for x in a]
        assert np.allclose(r1, brute(a, k)) and np.allclose(r2, brute(a, k))
    sv = SV.SlidingVariance(20)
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


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "movavg.cpp")
    rng = np.random.default_rng(1)
    a = rng.standard_normal(200)
    out = cpprun.run(exe, "count 7\n" + "\n".join(f"0 {v:.17g}" for v in a)).split()
    assert np.allclose(np.array(out, float), brute(a, 7))
    ts = np.cumsum(rng.exponential(1.0, 200))
    out = cpprun.run(exe, "time 5\n" + "\n".join(f"{t:.17g} {v:.17g}" for t, v in zip(ts, a))).split()
    w = M.TimeWindowMean(5.0)
    assert np.allclose(np.array(out, float), [w.add(t, v) for t, v in zip(ts, a)])


def test_exam_python_and_cpp():
    rng = np.random.default_rng(2)
    a = 50 + rng.standard_normal(300)
    inp = "7\n" + " ".join(f"{v:.17g}" for v in a) + "\n"
    ma = np.array(cpprun.run(cpprun.compile_cpp(HERE.parent / "code" / "moving_average_exam.cpp"), inp).split(), float)
    assert np.allclose(ma, brute(a, 7), atol=1e-4)
    out = cpprun.run(cpprun.compile_cpp(HERE.parent / "code" / "sliding_variance_exam.cpp"), inp).split()
    assert out[0] in ("nan", "-nan")
    ref = [np.var(a[max(0, i - 6):i + 1], ddof=1) for i in range(1, len(a))]
    assert np.allclose(np.array(out[1:], float), ref, atol=1e-4)
    sv = SV.SlidingVariance(7)
    assert np.allclose([sv.push(v) for v in a][1:], ref)
    with __import__("pytest").raises(ValueError):
        SV.SlidingVariance(1)


def test_remove_one_and_parallel_merge():
    import sliding_var as S
    rng = np.random.default_rng(3)
    xs = list(rng.normal(10, 3, 40))
    st = X.summary(xs)
    for _ in range(30):                     # 随机删、随机加，和直接重算比较
        if rng.random() < 0.5 and st[0] > 2:
            v = xs.pop(int(rng.integers(len(xs))))
            st = X.remove_one(*st, v)
        else:
            v = float(rng.normal(10, 3)); xs.append(v)
            st = X.add_one(*st, v)
        ref = X.summary(xs)
        assert st[0] == ref[0] and abs(st[1] - ref[1]) < 1e-9 and abs(st[2] - ref[2]) < 1e-7
    assert X.remove_one(3, 4.0, 8.0, 2.0) == (2, 5.0, 2.0)
    chunks = np.array_split(rng.normal(1e6, 1, 1000), 4)
    tot = (0, 0.0, 0.0)
    for c in chunks:
        tot = S.merge(tot, X.summary(list(c)))
    allx = np.concatenate(chunks)
    assert abs(tot[2] / (tot[0] - 1) - np.var(allx, ddof=1)) < 1e-9

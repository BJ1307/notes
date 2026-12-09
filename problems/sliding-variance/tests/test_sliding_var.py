"""第 19 题：精确算法和 numpy 一致（包括大偏移量）；朴素公式在大偏移量下失败；三种近似各自的精确性质；C++ 与 Python 一致。"""
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import sliding_var as sv  # noqa: E402


def window_var(xs, t, L):
    w = np.asarray(xs[max(0, t - L + 1):t + 1], dtype=float)
    return float(np.var(w, ddof=1)) if len(w) >= 2 else math.nan


def close(a, b, rel=1e-9, abs_=1e-12):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= abs_ + rel * abs(b)


def test_merge_formula():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = rng.normal(3, 2, rng.integers(1, 20)), rng.normal(-1, 5, rng.integers(1, 20))
        s = sv.merge((len(a), a.mean(), ((a - a.mean()) ** 2).sum()), (len(b), b.mean(), ((b - b.mean()) ** 2).sum()))
        c = np.concatenate([a, b])
        assert s[0] == len(c) and close(s[1], c.mean()) and close(s[2], ((c - c.mean()) ** 2).sum(), 1e-9, 1e-9)


def test_exact_matches_numpy():
    rng = random.Random(0)
    for k in [1, 2, 3, 7, 50]:
        for offset in [0.0, 1e6]:
            xs = [offset + rng.gauss(0, 1) * rng.choice([0.1, 1, 10]) for _ in range(600)]
            s = sv.SlidingVariance(k)
            for t, x in enumerate(xs):
                assert close(s.push(x), window_var(xs, t, k), 1e-6, 1e-9), (k, offset, t)


def test_naive_fails_with_large_offset_but_welford_does_not():
    rng = random.Random(1)
    xs = [1e9 + rng.gauss(0, 1) for _ in range(3000)]
    a, b = sv.SlidingVariance(100), sv.NaiveSlidingVariance(100)
    for x in xs:
        va, vb = a.push(x), b.push(x)
    truth = window_var(xs, len(xs) - 1, 100)
    assert abs(va / truth - 1) < 1e-6
    assert abs(vb / truth - 1) > 0.5


def test_ew_matches_weighted_formula():
    rng = random.Random(2)
    xs = [rng.gauss(0, 1) for _ in range(200)]
    for alpha in [0.05, 0.3]:
        e = sv.EWVariance(alpha=alpha)
        for t, x in enumerate(xs):
            v = e.push(x)
            if t == 0:
                continue
            w = np.array([(1 - alpha) ** t] + [alpha * (1 - alpha) ** (t - i) for i in range(1, t + 1)])
            arr = np.array(xs[:t + 1]); m = (w * arr).sum()
            assert close(e.mean, m) and close(v, (w * (arr - m) ** 2).sum())


def test_block_is_exact_over_the_points_it_covers():
    rng = random.Random(3)
    xs = [rng.gauss(0, 1) for _ in range(500)]
    k, b = 40, 8
    blk = sv.BlockVariance(k, b)
    for t, x in enumerate(xs):
        v = blk.push(x)
        full = len(blk.blocks) - (1 if blk.cur[0] > 0 and len(blk.blocks) == blk.m else 0)
        L = blk.cur[0] + b * full
        assert k - b + 1 <= L <= k or t + 1 < k
        assert close(v, window_var(xs, t, L))
        if (t + 1) % b == 0 and t + 1 >= k:
            assert L == k


def test_exphist_structure_and_accuracy():
    rng = random.Random(4)
    for k, c in [(50, 2), (1000, 4), (1000, 16)]:
        eh = sv.ExpHistVariance(k, c)
        for t in range(4000):
            x = rng.gauss(0, 1)
            v = eh.push(x)
            sizes = [bk[0] for bk in eh.buckets]
            assert all(s & (s - 1) == 0 for s in sizes)                     # 都是 2 的幂
            assert sizes == sorted(sizes, reverse=True)                      # 从老到新不增
            assert all(sizes.count(s) <= c for s in set(sizes))              # 每种大小最多 c 个
            first, n = eh.buckets[0][3], eh.buckets[0][0]
            covered = sum(sizes) - max(0, (t - k + 1) - first)
            assert covered == min(t + 1, k)                                  # 覆盖的个数正好是窗口大小
            assert len(eh.buckets) <= c * (math.log2(k / c) + 2) + 1
        assert len(eh.buckets) < k


def test_exphist_error_shrinks_with_c():
    rng = np.random.default_rng(5)
    xs = list(rng.normal(0, 1, 6000) * np.repeat([1, 3, 0.5, 2], 1500))     # 方差有跳变
    k = 1000; res = {}
    for c in [2, 8, 32]:
        eh = sv.ExpHistVariance(k, c); ex = sv.SlidingVariance(k); e = []
        for t, x in enumerate(xs):
            a, b = eh.push(x), ex.push(x)
            if t >= k: e.append(abs(a / b - 1))
        res[c] = np.mean(e)
    assert res[32] < res[8] < res[2] < 0.2


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE / "harness.cpp")
    rng = random.Random(6)
    configs = [(10, 2, 2, 300, 0.0), (64, 8, 4, 1500, 1e6), (1, 1, 1, 20, 0.0), (300, 30, 8, 2000, -5.0)]
    inp = []
    streams = []
    for k, b, c, n, off in configs:
        xs = [off + rng.gauss(0, 1) * (1 + 3 * (i // 500 % 2)) for i in range(n)]
        streams.append(xs)
        inp.append(f"{k} {b} {c} {n}\n" + " ".join(repr(x) for x in xs))
    out = cpprun.run(exe, "\n".join(inp) + "\n").splitlines()
    row = 0
    for (k, b, c, n, _), xs in zip(configs, streams):
        objs = [sv.SlidingVariance(k), sv.EWVariance(k), sv.BlockVariance(k, b), sv.ExpHistVariance(k, c)]
        for x in xs:
            got = [float(v) for v in out[row].split()]; row += 1
            want = [o.push(x) for o in objs]
            assert all(close(g, w, 1e-9, 1e-9) for g, w in zip(got, want)), (k, row, got, want)


def test_cpp_demo_main():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "sliding_var.cpp")
    assert cpprun.run(exe).startswith("exact ")


def test_ew_matches_pandas_adjust_false_bias_true():
    import pandas as pd
    rng = np.random.default_rng(8)
    xs = rng.normal(5, 2, 400)
    e = sv.EWVariance(alpha=0.1)
    mine = np.array([e.push(x) for x in xs])[1:]
    theirs = pd.Series(xs).ewm(alpha=0.1, adjust=False).var(bias=True).to_numpy()[1:]
    assert np.allclose(mine, theirs, rtol=1e-10, atol=1e-12)

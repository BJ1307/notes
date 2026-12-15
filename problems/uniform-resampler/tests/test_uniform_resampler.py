"""讲义里每个关键结论对应一个测试。运行：pytest problems/uniform-resampler/tests"""
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from uniform_resampler import UniformResampler, BalancedResampler, AdaptiveResampler, sample_skewed  # noqa: E402
from exam_versions import ExamResampler, CompactResampler  # noqa: E402
from analysis import pure_bias, bin_probs, BIAS_CONST  # noqa: E402


def _stream(n, seed=0):
    src = random.Random(seed)
    return [sample_skewed(src) for _ in range(n)]


def test_bin_edges():
    r = UniformResampler(0.0, 1.0, 4)
    assert r._bin(0.0) == 0          # 左端点
    assert r._bin(0.2499) == 0
    assert r._bin(0.25) == 1         # 格子边界归右边那格
    assert r._bin(1.0) == 3          # 右端点 hi 归最后一格，而不是越界的第 4 格
    assert r._bin(-5.0) == 0         # 区间外的样本夹回两端
    assert r._bin(7.0) == 3


def test_min_tracking_matches_bruteforce():
    r = UniformResampler(0.0, 1.0, 13, seed=1)
    for x in _stream(50_000, seed=2):
        r.offer(x)
        assert r.min_count == min(r.counts)
        assert r.n_at_min == r.counts.count(r.min_count)


def test_amortized_rescans_bounded_by_n():
    k, N = 50, 200_000
    r = UniformResampler(0.0, 1.0, k, seed=1)
    for x in _stream(N):
        r.offer(x)
    assert r.rescans == r.min_count          # 每涨一级重扫一次
    assert k * r.rescans <= N                 # 总重扫工作量不超过样本数


def test_three_versions_make_identical_decisions():
    xs = _stream(30_000, seed=3)
    # 三个版本用同一串随机数，逐个比较留丢决定
    a =ExamResampler(0.0, 1.0, 20, rng=random.Random(9))
    b = CompactResampler(0.0, 1.0, 20, rng=random.Random(9))
    c = UniformResampler(0.0, 1.0, 20, seed=9)
    da = [a.offer(x) for x in xs]
    db = [b.offer(x) for x in xs]
    dc = [c.offer(x) for x in xs]
    assert da == db == dc


def test_nothing_kept_until_every_bin_seen():
    r = UniformResampler(0.0, 1.0, 5, seed=0)
    assert not any(r.offer(0.05) for _ in range(1000))   # 只有第 0 格有样本，n_min 仍是 0


def test_acceptance_and_uniform_shares():
    N, k = 300_000, 20
    r = UniformResampler(0.0, 1.0, k, seed=1)
    kept = [x for x in _stream(N) if r.offer(x)]
    acc = len(kept) / N
    assert abs(acc - k * bin_probs(k).min()) < 0.01          # 约 20 * 0.0215 = 0.43
    shares = np.histogram(kept, bins=10, range=(0, 1))[0] / len(kept)
    assert np.abs(shares - 0.1).max() < 0.005


def test_bias_formula():
    for k in (10, 20, 100):
        tv, ks, acc = pure_bias(k)
        assert abs(tv - BIAS_CONST / k) / (BIAS_CONST / k) < 0.05   # TV ≈ ln(4)/(8k)


def test_balanced_gap_at_most_slack():
    for slack in (1, 10):
        r = BalancedResampler(0.0, 1.0, 10, slack)
        for x in _stream(50_000):
            r.offer(x)
        assert max(r.kept) - min(r.kept) <= slack


def test_adaptive_level_grows_with_n():
    r = AdaptiveResampler(0.0, 1.0, 256, seed=0)
    ks = []
    for i, x in enumerate(_stream(100_000), 1):
        r.offer(x)
        if i in (1_000, 100_000):
            ks.append(r.active_level().k)
    assert ks[0] < ks[1] <= 256


def test_bad_arguments():
    with pytest.raises(ValueError):
        UniformResampler(1.0, 1.0, 4)
    with pytest.raises(ValueError):
        UniformResampler(0.0, 1.0, 0)


def test_exam_code_python_and_cpp():
    import subprocess
    import sys as _sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parents[1] / "shared"))
    import cpprun
    out_py = subprocess.run([_sys.executable, str(root / "code" / "uniform_resampler_exam.py")],
                            capture_output=True, text=True, check=True).stdout.split("\n")
    exe = cpprun.compile_cpp(root / "code" / "uniform_resampler_exam.cpp")
    out_cpp = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    for out in (out_py, out_cpp):
        acc = float(out[0].split()[1])
        shares = [float(v) for v in out[1].split()]
        assert 0.40 < acc < 0.45 and len(shares) == 10 and all(abs(v - 0.1) < 0.006 for v in shares)


def _cpp(name):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parents[1] / "shared"))
    import cpprun
    exe = cpprun.compile_cpp(root / "code" / name)
    return subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")


def test_hpp_acceptance_shares_and_edges():
    out = _cpp("hpp_check.cpp")
    assert 0.40 < float(out[0]) < 0.45
    assert all(abs(float(v) - 0.1) < 0.004 for v in out[1].split())
    assert [int(v) for v in out[2].split()] == [3, 0, 0, 2]


def test_maxmin_trackers():
    from maxmin_exam import MinTracker, MaxTracker, LevelTracker, window_max
    rng = random.Random(1)
    L, mn, mx = LevelTracker([5] * 20), MinTracker([0] * 20), MaxTracker([500] * 20)
    for _ in range(20000):
        L.move(rng.randrange(20), rng.choice((1, -1)))
        assert (L.mx, L.mn) == (max(L.counts), min(L.counts))
        mn.inc(rng.randrange(20))
        assert mn.mn == min(mn.counts)
        j = rng.randrange(20)
        if mx.counts[j] > 0:
            mx.dec(j)
            assert mx.mx == max(mx.counts)
    for _ in range(300):
        xs = [rng.randrange(10) for _ in range(rng.randint(1, 30))]
        W = rng.randint(1, len(xs))
        assert window_max(xs, W) == [max(xs[i:i + W]) for i in range(len(xs) - W + 1)]
    out = _cpp("maxmin.cpp")
    assert out[0].endswith("mismatches 0") and out[2].endswith("mismatches 0")
    assert out[1].split() == ["4", "4", "5", "9", "9", "9"]


def test_unequal_start_rescan_bound():
    """重扫总步数不超过 更新次数 + 格子数 * 起点高度差。"""
    from maxmin_exam import MinTracker
    rng = random.Random(5)
    for _ in range(30):
        k, D = rng.randint(2, 60), rng.randint(0, 40)
        start = [rng.randint(0, D) for _ in range(k)]
        t, N = MinTracker(start), rng.randint(0, 3000)
        for _ in range(N):
            t.inc(t.counts.index(t.mn) if rng.random() < 0.5 else rng.randrange(k))
        assert t.work <= N + k * (max(start) - min(start))


def test_followup_variants():
    from followup_variants import GrowingResampler, TargetResampler, ProductResampler
    g = GrowingResampler(0, 1, 4)
    g.counts = [5, 8, 12, 15]
    g.offer(1.7)
    assert g.counts == [13, 27, 0, 1] and g.hi == 2
    for ign, lo_acc in ((False, -1), (True, 0.4)):
        r, src = GrowingResampler(0, 0.3, 8, ignore_empty=ign, seed=1), random.Random(0)
        kept = sum(r.offer(sample_skewed(src)) for _ in range(50_000))
        assert r.hi == pytest.approx(1.2) and r.counts[-1] == 0
        assert (kept == 0) if not ign else kept / 50_000 > lo_acc
    gw = [2 - (j + .5) / 10 for j in range(10)]
    r, src = TargetResampler(0, 1, gw, seed=1), random.Random(0)
    kept = [v for v in (sample_skewed(src) for _ in range(100_000)) if r.offer(v)]
    sh = np.histogram(kept, bins=10, range=(0, 1))[0] / len(kept)
    assert np.abs(sh - np.array(gw) / sum(gw)).max() < 0.01
    r, src = ProductResampler(10, seed=1), random.Random(0)
    K = np.array([(a, b) for a, b in ((sample_skewed(src), sample_skewed(src)) for _ in range(100_000)) if r.offer(a, b)])
    H = np.histogram2d(K[:, 0], K[:, 1], bins=4, range=[[0, 1], [0, 1]])[0] / len(K)
    assert np.abs(H - 1 / 16).max() < 0.006


def test_truncation_acceptance_formula():
    """截断水平 c 时 Beta(2, 2) 的接受率 c (x2 - x1) + 2 F(x1)，和数值积分一致。"""
    grid = (np.arange(100_000) + .5) / 100_000
    fb = 6 * grid * (1 - grid)
    for c in (0.25, 0.5, 1.0, 1.5):
        x1 = (1 - math.sqrt(1 - 2 * c / 3)) / 2
        assert c * (1 - 2 * x1) + 2 * (3 * x1**2 - 2 * x1**3) == pytest.approx(np.minimum(fb, c).mean(), abs=1e-6)

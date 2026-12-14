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

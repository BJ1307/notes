"""第 44 题：单笔账、成本敏感性、容量、组合、自相关修正、尾部；C++ 与 Python 一致。"""
import sys
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import hft as H  # noqa: E402

R, D = 1.0, sqrt(252) / 2


def test_per_trade_and_costs():
    mh, sh, ih = H.per_trade(R, D, 2000)
    mm, sm, im = H.per_trade(R, D, 200)
    assert abs(mm / mh - 10) < 1e-12 and abs(sm / sh - sqrt(10)) < 1e-12 and abs(im / ih - sqrt(10)) < 1e-12
    assert abs(sqrt(2000) * ih * sqrt(252) - 2) < 1e-12               # 单笔夏普 × √N × √252 = 年化夏普
    assert H.sharpe_after_extra_cost(2, 2000, mh, R) == 0              # 多付一个 HFT 单笔边际，HFT 归零
    assert abs(H.sharpe_after_extra_cost(2, 200, mh, R) - 1.8) < 1e-12
    assert H.t_stat(2, 1) == 2


def test_capacity():
    kh, bh, zh = H.capacity_peak(2000, R, 1e-4)
    km, bm, zm = H.capacity_peak(200, R, 1e-4)
    assert abs(kh - 16) < 1e-9 and abs(zh - 36) < 1e-9 and abs(kh / zh - 4 / 9) < 1e-12
    assert bm / bh > 50
    curve = dict(H.capacity_curve(2000, R, 1e-4, [1, 16, 36]))
    assert abs(curve[1] - 1) < 1e-12 and abs(curve[36]) < 1e-9


def test_combine_and_lo():
    assert abs(H.combined_sharpe(2, 2, 0) - 2 * sqrt(2)) < 1e-12
    assert abs(H.combined_sharpe(2, 2, 0.5) - 2 * sqrt(2 / 1.5)) < 1e-12
    assert abs(H.lo_factor(0) - 1) < 1e-12 and 0.8 < H.lo_factor(0.2) < 0.83
    naive, annual, lo = H.autocorr_sim(0.2, trials=40)
    assert abs(naive - 2) < 0.05 and abs(annual - lo) < 0.1


def test_tail():
    t = H.tail_sim(trials=60)
    assert t["B"][0] < -1.5 < t["A"][0] and t["B"][1] < t["A"][1] - 2 and t["B"][3] > t["A"][3]


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "hft.cpp")
    lines = cpprun.run(exe, "capacity\n").splitlines()
    assert lines[0].split()[3] == "16.00" and lines[0].split()[5] == "6.4000"
    ac = [ln.split() for ln in cpprun.run(exe, "autocorr\n").splitlines()]
    py = H.autocorr_sim(0.2)
    row = [r for r in ac if r[1] == "0.2"][0]
    assert abs(float(row[3]) - py[0]) < 1e-3 and abs(float(row[5]) - py[1]) < 1e-3
    tl = {ln.split()[0]: [float(v) for v in ln.split()[2::2]] for ln in cpprun.run(exe, "tail\n").splitlines()}
    pt = H.tail_sim()
    for k in "AB":
        assert all(abs(a - b) < 1e-3 for a, b in zip(tl[k], pt[k]))

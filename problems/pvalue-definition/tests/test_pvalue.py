"""第 57 题：精确 p 值、p 值在原假设下均匀、检验力、多次尝试、假发现率；C++ 和 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import pvalue as P  # noqa: E402


def test_coin_and_z():
    from scipy.stats import binomtest
    assert abs(P.binom_pvalue(9, 10) - 22 / 1024) < 1e-15
    assert abs(P.binom_pvalue(9, 10) - binomtest(9, 10).pvalue) < 1e-12
    assert abs(P.binom_pvalue(9, 10, side="greater") - binomtest(9, 10, alternative="greater").pvalue) < 1e-12
    assert abs(P.z_pvalue(1.959963984540054) - 0.05) < 1e-12


def test_distribution_and_power():
    p0 = P.simulate(0.0, 25, 20000, 1)
    h = np.array(P.histogram(p0))
    assert np.all(np.abs(h - 2000) < 150)                       # 原假设下大致均匀
    p1 = P.simulate(0.5, 25, 20000, 2)
    assert abs(np.mean(p1 < 0.05) - P.power(0.5, 25)) < 0.015
    assert abs(P.hacking(20, 25, 3000, 3) - (1 - 0.95 ** 20)) < 0.03
    assert abs(P.false_discovery(0.1, 0.8) - 0.36) < 1e-12


def test_cpp_matches():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "pvalue.cpp")
    v = cpprun.run(exe, "coin 10 9\n").split()
    assert abs(float(v[1]) - 22 / 1024) < 1e-9
    for eff, seed in [(0.0, 1), (0.5, 2)]:
        out = cpprun.run(exe, f"sim {eff} 25 4000 {seed}\n").split()
        hc = [int(c) for c in out[1:11]]
        hp = P.histogram(P.simulate(eff, 25, 4000, seed))
        assert sum(abs(a - b) for a, b in zip(hc, hp)) <= 2
    out = cpprun.run(exe, "hack 20 25 1000 3\n").split()
    assert abs(float(out[1]) - P.hacking(20, 25, 1000, 3)) <= 0.002

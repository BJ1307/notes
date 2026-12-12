import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import wallet as W  # noqa: E402
import cpprun  # noqa: E402


def test_symmetric_equilibrium():
    assert W.payoffs(W.symmetric, W.symmetric) == (F(35, 36), F(35, 36))
    assert W.is_equilibrium(W.symmetric, W.symmetric)
    assert not W.is_equilibrium(W.naive, W.naive)               # 天真出价不是均衡
    for d in W.DICE:                                            # 最优退出价是 (2d − 2, 2d + 2) 一整段，2d 在正中
        _, ts = W.best_interval(d, W.symmetric)
        assert min(ts) == (0 if d == 1 else 2 * d - F(7, 4)) and (max(ts) == 2 * d + F(7, 4) or d == 6)


def test_asymmetric_family():
    for lam in (F(3, 2), F(3), F(6)):
        s1, s2 = W.asymmetric(lam)
        assert W.is_equilibrium(s1, s2)
    a, b = W.payoffs(*W.asymmetric(3))
    c, d = W.payoffs(*W.asymmetric(F(3, 2)))
    assert a == d and b == c                                    # λ 和 λ/(λ−1) 互为镜像


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "wallet.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    r = {l.split()[0] + (l.split()[1] if l.startswith("br") else ""): l.split() for l in out if l}
    assert abs(float(r["sym"][1]) - 35 / 36) < 1e-9
    assert abs(float(r["naive"][1]) - float(W.payoffs(W.naive, W.naive)[0])) < 1e-9
    assert abs(float(r["lam3"][1]) - float(W.payoffs(*W.asymmetric(3))[0])) < 1e-9
    for d in W.DICE:
        m, ts = W.best_interval(d, W.symmetric)
        assert abs(float(r[f"br{d}"][2]) - float(min(ts))) < 1e-9 and abs(float(r[f"br{d}"][4]) - float(m)) < 1e-9

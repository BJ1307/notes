import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import auction as A  # noqa: E402
import cpprun  # noqa: E402


def test_main_and_fu1():
    assert A.pure_ne() == [(99, 99), (99, 100), (100, 100)]
    d = {c: F(1, 51) for c in range(50, 101)}
    pay = A.against(d)
    best = max(pay.values())
    assert best == F(650, 51) and [b for b in pay if pay[b] == best] == [74, 75]
    assert A.opp_payoff(74, d) == F(325, 51) and A.opp_payoff(75, d) == F(100, 17)


def test_commitment():
    _, brs, hi, lo = A.respond({0: F(1, 2), 50: F(1, 2)})
    assert brs == [1] and hi == lo == 25                          # 两点：对手唯一最优是报 1
    _, brs, hi, lo = A.respond(A.uniform(0, 86))
    assert brs == [50] and abs(float(lo) - 13.6092) < 1e-4
    v, cs, _ = A.stackelberg_lp()                                  # 线性规划 = 公式上界
    assert cs == 1 and abs(v - float(A.commit_bound(36))) < 1e-6
    _, brs, hi, lo = A.respond(A.indifference(36))
    assert len(brs) == 64 and lo == 0                              # 一样好的报价太多，对手挑坏的你得 0
    _, brs, hi, lo = A.respond(A.indifference(36, F(1, 1000)))
    assert brs == [1] and float(lo) > 36.7                         # 稍微改一点就能唯一，几乎达到上界


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "auction.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0] == "ne 99,99 99,100 100,100"
    r = {l.split()[0] + (l.split()[1] if l.startswith("fu1") else ""): l.split() for l in out[1:] if l}
    assert abs(float(r["fu174"][2]) - 650 / 51) < 1e-7
    assert r["uniform_rob"][2:] == ["0", "86"] and r["uniform_opt"][2:] == ["1", "86"]
    assert r["two"][2:] == ["0", "50"] and abs(float(r["two"][1]) - 25) < 1e-9
    assert r["bound"][1] == "36" and abs(float(r["bound"][2]) - float(A.commit_bound(36))) < 1e-7

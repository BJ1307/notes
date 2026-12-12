import sys
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import portfolio as P  # noqa: E402


def test_median_distribution():
    d = dict(P.dist_median3_d4())
    assert d == P.median3_brute() == {1: Fr(10, 64), 2: Fr(22, 64), 3: Fr(22, 64), 4: Fr(10, 64)}
    assert sum(m * p for m, p in d.items()) == Fr(5, 2)
    assert Fr(64, 10) * d[1] == 1                               # 保险平均正好赔 1，等于价格


def test_q1_integer_optimum_uses_all_cash():
    for borrow in (False, True):
        r = P.solve(1, 100, borrow)
        assert r["n"].tolist() == [0, 12, -16, 7] and abs(r["cash"]) < 1e-9 and abs(r["wmin"] - 56) < 1e-9


def test_q2_insurance_adds_value():
    r = P.solve(2, 113, False)
    assert r["n"].tolist() == [46, 11, 0] and abs(r["ce"] - 123.09) < 0.01
    x, _ = P.continuous(["M", "rf"], 113, False)
    n, v = P.best_integer(["M", "rf"], 113, x, [4, 4], False)
    assert n.tolist() == [25, 3] and r["ce"] - 2.71828 ** v > 1.8


def test_q3_hedge_ratio_and_sizes():
    import numpy as np
    X = np.arange(1, 7)
    assert abs(np.cov(X, X ** 2, bias=True)[0, 1] / X.var() - 7) < 1e-12
    assert P.solve(3, 100, False, radius=[8, 2, 2])["n"].tolist() == [118, -18, 0]


def test_cpp_matches_python(tmp_path):
    import shutil
    import subprocess
    if shutil.which("g++") is None:
        return
    exe = tmp_path / "pf"
    src = Path(__file__).resolve().parent.parent / "cpp" / "portfolio.cpp"
    subprocess.run(["g++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True).stdout.splitlines()
    assert out[0].split(":")[1].split()[:4] == ["0", "12", "-16", "7"] and "109.66" in out[0]
    assert out[1].split(":")[1].split()[:3] == ["118", "-18", "0"] and "131.71" in out[1]


def test_english_excel_variant():
    import portfolio as P2
    r1 = P2.solve(1, 100, False, radius=[4, 4, 4], names=P2.VARIANT[1])
    assert list(r1["n"]) == [4, 13, 2] and abs(r1["ce"] - 108.37) < 0.01
    r3 = P2.solve(3, 100, False, radius=[4, 4, 4], names=P2.VARIANT[3])
    assert r3["n"][0] < -700 and r3["n"][1] > 80 and 7.5 < -r3["n"][0] / r3["n"][1] < 8.5   # 卖 X、买 X²，约 8:1
    net = [(3.75 * 8 - 15.6) * 20 / 19 + x * x - 8 * x for x in range(1, 7)]
    assert min(net) < 0 and sum(v < 0 for v in net) == 1                               # 只有掷出 4 会亏

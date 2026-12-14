import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import bold as B  # noqa: E402


def test_edges():
    e = B.edges()
    assert abs(e["庄"] - 0.01058) < 1e-4 and abs(e["闲"] - 0.01235) < 1e-4
    assert abs(e["和（8 赔 1）"] - 0.1436) < 1e-4 and abs(e["轮盘（任何注）"] - 1 / 37) < 1e-12


def test_strategies():
    pP = B.resolved(B.PLAYER, B.BANKER)
    assert abs(B.bold_even(0.5, pP) - pP) < 1e-12
    assert abs(B.bold_even(1 / 3, pP) - pP ** 2 / (1 - pP * (1 - pP))) < 1e-9
    assert B.one_shot(3) == F(12, 37) and B.one_shot(5) is None
    assert abs(B.bold_banker(750) - 0.49329) < 1e-4
    for n in range(4, 9):
        assert abs(B.longshot(1500 / n) - B.DP[n]) < 1e-3
        assert B.longshot(1500 / n) < float(B.roulette_bound(n))


def test_identity_and_variants():
    for n in (2, 4, 8):
        x = 1500 / n
        p, st = B.longshot_full(x)
        assert abs(1500 * p - (x - st / 37)) < 1e-6          # 恒等式 T·P = x − 优势 × 期望总押注
        assert abs(p - B.longshot(x)) < 1e-9
    assert abs(B.longshot_exponent(1) - 0.97259) < 1e-5 and B.longshot_exponent(2) < B.longshot_exponent(1)
    assert 2e-18 < B.timid_red() < 3e-18
    pa, _ = B.longshot_full(375, 1, 38)
    assert pa < B.bold_banker(375)


def test_c_dp_small_grid():
    import subprocess, tempfile, os
    exe = os.path.join(tempfile.mkdtemp(), "bold")
    subprocess.run(["gcc", "-O2", "-o", exe, str(ROOT / "code" / "bold.c"), "-lm"], check=True)
    out = subprocess.run([exe, "840", "400"], capture_output=True, text=True, check=True).stdout.split("\n")
    vals = {int(l.split()[0]): float(l.split()[1]) for l in out if l.strip()}
    assert all(abs(vals[n] - B.DP[n]) < 3e-4 for n in range(1, 9))


def test_american_bound_below_banker():
    for n in range(2, 9):
        assert 36 / (38 * n - 2) < B.bold_banker(1500 / n)

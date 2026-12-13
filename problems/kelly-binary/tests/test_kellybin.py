import sys
from fractions import Fraction as F
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import kellybin as KB  # noqa: E402


def test_kelly_and_growth():
    assert KB.kelly() == F(1, 10)
    fs = [i / 1000 for i in range(1, 400)]
    assert max(fs, key=KB.growth) == 0.1
    assert abs(KB.growth(0.05) / KB.growth(0.1) - 0.749) < 0.002
    assert KB.growth(0.2) < 0 < KB.growth(0.19)


def test_fixed_fraction_mean():
    d = KB.fixed_fraction_final(0.1)
    assert abs(sum(p for _, p in d) - 1) < 1e-12
    assert abs(sum(v * p for v, p in d) - 1.01 ** 10) < 1e-12


def test_fixed_dollar():
    d = KB.fixed_dollar_final()
    assert set(d) == {0, 2, 4, 6, 8, 10, 12}
    p, q = F(55, 100), F(45, 100)
    first = {n: F(2, n) * comb(n, n // 2 - 1) * p ** (n // 2 - 1) * q ** (n // 2 + 1) for n in (2, 4, 6, 8, 10)}
    assert d[0] == sum(first.values())
    played = 10 - sum((10 - n) * v for n, v in first.items())
    assert sum(50 * k * v for k, v in d.items()) == 100 + 5 * played
    mean, sd, ruin = KB.summary_fixed_dollar()
    assert abs(mean - 137.2226) < 1e-3 and abs(ruin - 0.43965) < 1e-4

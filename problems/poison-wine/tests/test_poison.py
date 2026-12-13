import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import poison as P  # noqa: E402


def test_binary():
    assert P.check_all(1000, 10) and P.check_all(1024, 10)
    assert P.plan(1000)[600] == [3, 4, 6, 9]
    assert P.max_bottles(10, 1) == 1024 and P.max_bottles(10, 2) == 59049

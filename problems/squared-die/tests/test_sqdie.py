import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import sqdie as SQ  # noqa: E402


def test_threshold():
    v0, first = SQ.optimal()
    assert first == 55 and abs(v0 - 23.2745005) < 1e-6
    assert SQ.value_with_threshold(55)[0] == SQ.value_with_threshold(56)[0]
    assert SQ.value_with_threshold(55)[0] > SQ.value_with_threshold(50)[0]

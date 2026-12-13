import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import labelboxes as LB  # noqa: E402


def test_two_wrong_arrangements():
    arrs = LB.wrong_arrangements()
    assert len(arrs) == 2
    assert all(a[l] != l for a in arrs for l in LB.LABELS)


def test_only_mixed_label_works():
    assert LB.works("RY") and not LB.works("RR") and not LB.works("YY")


def test_success_probability():
    assert LB.success_probability("RY") == 1
    assert LB.success_probability("RR") == LB.success_probability("YY") == 0.25

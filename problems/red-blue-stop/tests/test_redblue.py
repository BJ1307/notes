import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import redblue as RB  # noqa: E402
import cpprun  # noqa: E402


def test_hand_example_and_formula():
    assert abs(RB.value(1, 10, "flip") - 2) < 1e-12           # 停在 4 分，期望 2
    assert abs(RB.value(1, 10, "zero") - 30 / 11) < 1e-12     # 清零规则：停在 5 分
    for r in range(0, 9):
        for b in range(0, 25):
            for rule in ("flip", "zero"):
                k = RB.threshold(r, b, rule)                  # 公式给的停点和动态规划一致
                assert RB.policy(r, b, rule) == k
                assert abs(RB.value(r, b, rule) - RB.ev_fixed(r, b, k, rule)) < 1e-9


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "redblue.cpp"))
    for r, b in ((1, 10), (3, 14), (26, 26), (2, 30)):
        out = subprocess.run([str(exe), str(r), str(b)], capture_output=True, text=True, check=True).stdout.split("\n")
        rows = {l.split()[0]: l.split()[1:] for l in out if l}
        for rule in ("flip", "zero"):
            assert abs(float(rows[rule][0]) - RB.value(r, b, rule)) < 1e-7
            assert int(rows[rule][1]) == RB.threshold(r, b, rule)
        assert abs(float(rows["continuing"][0]) - RB.continuing(r, b)) < 1e-7


def test_nine_black_one_red():
    from fractions import Fraction as Fr
    assert abs(RB.value(1, 9, "zero") - 2.5) < 1e-12 and RB.threshold(1, 9, "zero") == 5
    assert abs(RB.value(1, 9, "flip") - 1.8) < 1e-12 and RB.threshold(1, 9, "flip") == 3
    assert abs(RB.ev_fixed(1, 9, 4) - 1.8) < 1e-12
    assert RB.flip_continue(9) == (Fr(5), 5)

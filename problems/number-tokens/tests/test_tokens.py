import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import tokens as T  # noqa: E402
import cpprun  # noqa: E402


def test_example_and_answer():
    assert T.shares([20, 40, 60]) == [30, 20, 51]                   # 题目的例子：0–29、30–49、50–100
    r = T.solve()
    assert T.best_first(r) == ([75], F(1977, 52)) and r[75][2] == [25]
    assert abs(float(r[25][0]) - 37.98) < 0.01


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "tokens.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    r = T.solve()
    vals = {int(l.split()[0]): float(l.split()[1]) for l in out if l and not l.startswith("best")}
    assert all(abs(vals[a] - float(r[a][0])) < 1e-6 for a in range(0, 101, 5))
    assert out[-2].split()[1] == "75"

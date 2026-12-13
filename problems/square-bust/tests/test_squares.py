import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import squares as S  # noqa: E402
import cpprun  # noqa: E402


def test_main():
    V, act = S.main_dp()
    assert V[0] == F(2393, 648)
    assert all(act[s] == "掷" for s in range(8)) and act[8] == "一样" and all(act[s] == "停" for s in range(9, 40))
    d = S.main_distribution(8)
    assert sum(d.values()) == 1 and d[0] == F(50, 81) and sum(k * p for k, p in d.items()) == V[0]


def test_square_followup():
    V, act = S.square_dp()
    assert abs(V[0] - 7.175499312767) < 1e-9
    assert S.stop_blocks(act) == [(30, 31), (43, 45), (58, 62), (75, 80), (94, 99), (115, 120)]
    V9, act9 = S.square_dp(smallest=9)                         # 另一份面经：1 和 4 不出局
    assert S.stop_blocks(act9) == S.stop_blocks(act) and abs(V9[0] - 11.675028) < 1e-5
    ola = S.policy_value(lambda s: S.one_step_square(s) > 0)     # 只看一步不是最优
    assert ola < V[0] - 0.5


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "squares.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    r = {l.split()[0]: l.split()[1:] for l in out if l}
    assert abs(float(r["main"][0]) - 2393 / 648) < 1e-10 and r["main_stop"] == ["8"]
    assert abs(float(r["square"][0]) - S.square_dp()[0][0]) < 1e-10
    assert r["blocks"] == ["30-31", "43-45", "58-62", "75-80", "94-99", "115-120"]

import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import seats as S  # noqa: E402
import cpprun  # noqa: E402


def test_followups():
    assert S.long_run(S.everyone({5}))[0] == [F(34, 5)] * 5          # 都在 5 号位 claim：每人 6.8
    assert S.long_run(S.everyone({2}))[0] == [F(31, 5)] * 5
    strat = S.everyone({2}); strat[0] = set()
    assert S.long_run(strat, 0)[0][0] == 9                           # 追问 1：你在 2 号位不 claim，座位冻结，永远 9
    assert [S.deviation_average(k) for k in (4, 5)] == [F(27, 4), F(34, 5)]


def test_stability():
    assert S.is_stable({5})[0]
    assert not any(S.is_stable({k})[0] for k in (2, 3, 4))


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "seats.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    r = {int(l.split()[0]): (float(l.split()[1]), float(l.split()[2])) for l in out if l}
    assert abs(r[5][0] - 6.8) < 1e-9 and abs(r[5][1] - 6.8) < 1e-9
    for k in (2, 3, 4):
        assert abs(r[k][0] - (29 + k) / 5) < 1e-9 and abs(r[k][1] - (11 - k)) < 1e-9

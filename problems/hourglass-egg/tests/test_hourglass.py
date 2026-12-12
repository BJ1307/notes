import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import hourglass as H  # noqa: E402
import cpprun  # noqa: E402


def test_nine_minutes_from_zero():
    best = H.intervals(4, 7, 30)
    assert best[9] == (0, 9)                                  # 9 分钟可以从 0 开始量，所以最少 9 分钟
    assert H.simulate(H.PLAN) == [0, 4, 7, 8, 9]              # 计划里每个动作都发生在事件时刻
    assert all(e - s == d and s >= 0 for d, (s, e) in best.items())


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "hourglass.cpp"))
    for a, b in ((4, 7), (5, 8), (3, 5)):
        out = subprocess.run([str(exe), str(a), str(b), "25"], capture_output=True, text=True, check=True).stdout
        cpp = {int(l.split()[0]): (int(l.split()[1]), int(l.split()[2])) for l in out.strip().splitlines()}
        py = H.intervals(a, b, 25)
        assert {d: e for d, (s, e) in cpp.items()} == {d: e for d, (s, e) in py.items() if d <= 25}

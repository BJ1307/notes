import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import mice as M  # noqa: E402
import cpprun  # noqa: E402


def test_formula_and_answers():
    for N in range(2, 30):                                       # 公式和逐轮模拟一致
        for m in range(1, N):
            for mp in range(1, N):
                assert M.win(N, m, mp) == M.play(N, m, mp)[0]
    assert M.best(6) == ([2, 3], 1, 5)
    assert M.best(100) == ([39, 40, 41], 29, 99)
    assert abs(M.limit_measure(0.4) - 0.3) < 1e-4 and M.limit_measure(0.35) < 0.3 and M.limit_measure(0.45) < 0.3


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "mice.cpp"))
    for N in (6, 100, 250):
        out = subprocess.run([str(exe), str(N)], capture_output=True, text=True, check=True).stdout.split("\n")
        r = {l.split()[0]: l.split()[1:] for l in out if l}
        ms, top, n = M.best(N)
        assert [int(x) for x in r["best"]] == ms and int(r["count"][0]) == top
        smart = min(mp for mp in range(1, N) if not any(M.win(N, m, mp) for m in range(1, N)))
        assert int(r["smart"][0]) == smart

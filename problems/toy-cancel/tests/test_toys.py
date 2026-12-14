import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import toys as T  # noqa: E402
import cpprun  # noqa: E402


def test_three_types():
    assert T.step_up_times(3) == [1, 2, 7] and T.total_time(3) == 10
    assert T.hitting_system(3)[:3] == [10, 9, 7]
    assert T.return_prob(3) == F(3, 5)
    assert T.distribution(3, 4) == [F(7, 27), 0, F(20, 27), 0] and T.mean_after(3, 4) == F(40, 27)
    d = T.distribution(3, 40)
    assert abs(d[0] - F(1, 4)) < F(1, 10**15) and d[1] == 0


def test_general():
    for n in range(1, 13):
        assert T.hitting_system(n)[0] == T.total_time(n)
        assert all(T.step_up_closed(n, k) == h for k, h in enumerate(T.step_up_times(n)))
        assert T.step_up_times(n)[-1] == 2 ** n - 1
        for t in range(0, 7):
            assert sum(k * p for k, p in enumerate(T.distribution(n, t))) == T.mean_after(n, t)
    assert abs(T.total_time_const_space(20) - float(T.total_time(20))) < 1e-6 * 2 ** 20
    assert T.total_time(4) == F(64, 3)
    m, back = T.simulate_collect(3, games=30000, seed=2)
    assert abs(m - 10) < 0.15 and abs(back - 0.6) < 0.015



def test_exam_code():
    out = subprocess.run([sys.executable, str(ROOT / "code" / "toy_cancel_exam.py")], capture_output=True, text=True, check=True).stdout.split()
    assert float(out[0]) == 10.0 and abs(float(out[1]) - float(T.total_time(20)) / 2 ** 20) < 1e-12
    exe = cpprun.compile_cpp(ROOT / "code" / "toy_cancel_exam.cpp")
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["10.0", f"{float(T.total_time(20)) / 2 ** 20:.4f}"]

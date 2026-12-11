import re
import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import doubling as D  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_monopoly_doubling", str(HERE.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_closed_forms():
    assert D.take_point() == Fr(1, 4) and D.call_value(Fr(1, 4)) == -1
    grid = [Fr(k, 100) for k in range(50, 101)]
    best = max(grid, key=D.ev_double_at)
    assert best == Fr(3, 4) and D.ev_double_at(best) == Fr(1, 3) == D.value_only_we(Fr(1, 2))
    assert abs(D.solve_both() - 0.8) < 1e-12
    assert (exam.take_one, exam.double_one, exam.ev_one, exam.double_both) == (Fr(1, 4), Fr(3, 4), Fr(1, 3), Fr(4, 5))


def test_grid_and_policy():
    th = D.grid_thresholds(D.solve_grid(40))
    assert (th["take_one"], th["double_one"], th["take_both"], th["double_owner"], th["double_centered"]) == (0.25, 0.75, 0.2, 0.8, 0.8)
    evs = {x: D.policy_ev(x) for x in (0.7, 0.75, 0.8, 0.85, 0.9)}
    assert max(evs, key=evs.get) == 0.8 and abs(evs[0.8]) < 1e-9
    assert exam.solve() == (0.2, 0.8)


def test_cpp():
    import cpprun
    exe = cpprun.compile_cpp(HERE.parent / "code" / "doubling.cpp")
    out = subprocess.run([str(exe), "40", "40000"], capture_output=True, text=True, check=True).stdout
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", out)]
    assert (nums[0], nums[2], nums[3], nums[4]) == (0.75, 0.3333, 0.2, 0.8)   # 门槛和价值
    assert abs(nums[8] - 1 / 3) < 0.03 and abs(nums[10] - 4 / 3) < 0.03       # 两个模拟

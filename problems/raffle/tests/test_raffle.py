import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import raffle as R  # noqa: E402
import cpprun  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_raffle", str(HERE.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_closed_form_matches_bruteforce():
    for v, o in [(100, 25), (300, 55), (80, 43), (30, 40)]:
        n = np.arange(0, 400)
        prof = np.where(n + o > 0, n * v / np.maximum(n + o, 1), 0) - n
        n_star, p_star = R.closed_form(v, o)
        assert abs(prof.max() - p_star) < 0.6                       # 整数票数和连续解只差一点
        assert abs(n[np.argmax(prof)] - n_star) <= 1


def test_dp_beats_every_plan_on_last_three_rounds():
    V, _ = R.solve(first=7)
    curves = {}
    best = -1e9
    for ns in itertools.product(range(0, 101, 1), range(0, 101, 5), range(0, 21)):   # 粗网格穷举三轮的票数
        prev, tot = 0, 0.0
        for t, n in zip(range(7, 10), ns):
            key = (t, R.fixed_others(t, prev))
            if key not in curves:
                curves[key] = R.ev_curve(R.PRIZES[t][1], key[1])
            tot += curves[key][n]; prev = n
        best = max(best, tot)
    assert V[7, 0] >= best - 1e-9 and V[7, 0] - best < 0.5        # 倒推不比任何计划差，粗网格也接近它


def test_policies_simulation_and_cpp():
    vals = {p: sum(r["ev"] for r in R.play(p)) for p in ("dp", "myopic", "learn", "naive")}
    assert vals["dp"] > vals["learn"] + 5 and vals["myopic"] > vals["naive"]
    sim = R.simulate("dp", games=40000, seed=3)
    assert abs(sim.mean() - vals["dp"]) < 4 * sim.std() / np.sqrt(len(sim))   # 真的抽签，平均值和倒推一致
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "raffle.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    assert f"{vals['dp']:.4f}" in out and " ".join(str(r["n"]) for r in R.play("dp")) in out
    ns = exam.plan(); prev, tot = 0, 0.0
    for t, n in zip(range(5, 10), ns):
        tot += R.ev_curve(R.PRIZES[t][1], R.fixed_others(t, prev))[n]; prev = n
    assert tot > vals["dp"] - 0.5                                    # 考场版几乎和倒推一样好


def test_variant_p2_always_30():
    import raffle_variant as RV
    rows, tot = RV.path()
    my, mtot = RV.myopic()
    assert rows[0][2] == 25 and my[0][0] < 10                   # 第 6 轮买满 25 去压 P1
    assert tot > mtot + 10 and rows[-1][2] == 0                  # 利用 P1 多赚 10 以上；最后的现金券 30 不买
    o = 0 + 45 + 30 + 10                                         # 第 7 轮 A 被压到 0、B 取平均
    assert abs(((300 ** .5 - o ** .5) ** 2) - 65.6) < 0.1

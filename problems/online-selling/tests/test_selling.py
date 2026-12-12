import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import selling as S  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_online_selling", str(HERE.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_states_and_oracle_bruteforce():
    assert len(S.STATES) == 264
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 12)
    best = 0.0
    for m in range(1 << 12):                                  # 枚举全部 4096 种成交方式
        take = np.array([(m >> i) & 1 for i in range(12)], bool)
        if S.valid(take):
            best = max(best, p[take].sum())
    assert abs(S.oracle(p) - best) < 1e-9


def test_bots_rank_as_expected():
    rng = np.random.default_rng(0)
    p = S.community("独立·对数正态", 600, rng); o = S.oracle(p)
    g, i = S.run(p, "greedy")[0] / o, S.run(p, "iid")[0] / o
    assert i > g + 0.05                                        # 独立：门槛表远好于能卖就卖
    rng = np.random.default_rng(1)
    q = S.community("相关·AR(1) φ=0.98", 600, rng); o = S.oracle(q)
    g, i, a = (S.run(q, m)[0] / o for m in ("greedy", "iid", "auto"))
    assert g > i + 0.03 and a > i + 0.03                       # 强相关：只看全局分布会浪费名额
    for x in (p, q):                                           # 考场版合法、而且不差
        b = exam.Bot(len(x)); take = np.array([b.decide(v) for v in x])
        assert S.valid(take) and x[take].sum() / S.oracle(x) > 0.85


def test_cpp_matches_python():
    import cpprun
    exe = cpprun.compile_cpp(HERE.parent / "code" / "selling.cpp")
    rng = np.random.default_rng(0)
    p = S.community("独立·对数正态", 500, rng)
    txt = f"{len(p)}\n" + " ".join(f"{v:.10f}" for v in p)
    out = subprocess.run([str(exe)], input=txt, capture_output=True, text=True, check=True).stdout
    nums = [float(v) for v in re.findall(r"\d+\.\d+", out)]
    o = S.oracle(p)
    assert abs(nums[0] - o / len(p)) < 0.01
    assert abs(nums[1] - S.run(p, "greedy")[0] / o) < 1e-3 and abs(nums[2] - S.run(p, "iid")[0] / o) < 1e-3

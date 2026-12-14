import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import selling as S  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_online_selling", str(HERE.parent / "code" / "selling_exam.py"))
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
    exe = cpprun.compile_cpp(HERE.parent / "code" / "selling_exam.cpp")
    for kind in S.KINDS:                                  # 每种社区：C++ 考场版和 Python 考场版逐单一致
        p = S.community(kind, 400, np.random.default_rng(3))
        txt = f"{len(p)}\n" + " ".join(f"{v:.17g}" for v in p)
        out = subprocess.run([str(exe)], input=txt, capture_output=True, text=True, check=True).stdout.split("\n")
        o = S.oracle(p)
        assert abs(float(out[0].split()[-1]) - o / len(p)) < 1e-2
        assert abs(float(out[1].split()[-1]) - S.run(p, "greedy")[0] / o) < 1e-4
        assert abs(float(out[2].split()[-1]) - S.run_bot(exam.Bot(len(p)), p) / o) < 1e-4


def test_extensions():
    p = S.community(S.KINDS[0], 300, np.random.default_rng(1)); o = S.oracle(p)
    assert abs(S.run_bot(exam.Bot(300), p) - S.run_bot(exam.Bot(10 ** 9), p)) / o < 0.02
    r = []
    for seed in range(3):
        q = S.regime_community(600, 1 / 3, np.random.default_rng(seed)); oq = S.oracle(q)
        r.append((S.run_bot(exam.Bot(600), q) / oq, S.run_bot(S.window_bot(600), q) / oq))
    r = np.mean(r, axis=0)
    assert r[1] > r[0] + 0.03                             # 价格下跌时滑动窗口明显更好

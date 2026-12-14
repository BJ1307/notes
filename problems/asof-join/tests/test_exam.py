import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import asof as A  # noqa: E402
import asof_exam as E  # noqa: E402


def make_case(n, q, seed, shuffle):
    """行和查询交替到来：插几行、查几次。返回命令列表和暴力的答案。"""
    R = A.random_rows(n, seed, shuffle)
    rng = np.random.default_rng(seed)
    brute, lines, ref = A.BruteTable(), [], []
    for ts, cols in R:
        brute.insert(ts, cols)
        lines.append(f"ROW {ts} {cols[0]} {cols[1]}")
        if rng.random() < q / n:
            t0, s, v = int(rng.integers(0, ts + 30)), A.SYMBOLS[rng.integers(5)], A.VENUES[rng.integers(4)]
            lines.append(f"QRY {t0} {s} {v}")
            ref.append(brute.query(t0, [(0, s), (1, v)]))
    return "\n".join(lines) + "\n", ref


def test_hand_example():
    t = E.Asof()
    for ts, s, v in [(1, "AAPL", "NYSE"), (3, "AAPL", "BATS"), (5, "MSFT", "NYSE"), (7, "AAPL", "NYSE"), (7, "AAPL", "NYSE")]:
        t.add(ts, s, v)
    assert [t.query(6, "AAPL", "NYSE"), t.query(7, "AAPL", "NYSE"), t.query(0, "AAPL", "NYSE"), t.query(9, "AAPL", "IEX")] == [0, 4, None, None]
    t.add(4, "AAPL", "NYSE")
    assert t.query(6, "AAPL", "NYSE") == 5


def test_exam_cpp_and_python_match_brute():
    exe = cpprun.compile_cpp(str(CODE / "asof_exam.cpp"))
    for seed, shuffle in [(1, 0.0), (2, 0.3)]:
        txt, ref = make_case(3000, 1500, seed, shuffle)
        want = ["NONE" if r is None else str(r) for r in ref]
        assert cpprun.run(exe, txt).split() == want
        py = subprocess.run([sys.executable, str(CODE / "asof_exam.py")], input=txt, capture_output=True, text=True, check=True)
        assert py.stdout.split() == want

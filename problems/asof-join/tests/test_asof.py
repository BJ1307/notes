import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import asof as A  # noqa: E402


def test_indexed_matches_brute_and_sweep():
    for frac in (0.0, 0.2):
        R = A.random_rows(2000, 3, frac)
        Q = A.random_queries(1500, 4, R[-1][0] + 50)
        assert A.run(R, Q, A.AsofTable) == A.run(R, Q, A.BruteTable)
    R = A.random_rows(1000, 5)
    Q = [(t0, [v for _, v in eq]) for t0, eq in A.random_queries(800, 6, R[-1][0]) if len(eq) == 1]
    ref = A.run(R, [(t0, [(0, v[0])]) for t0, v in Q], A.BruteTable)
    assert A.asof_join_sweep(R, Q, by=[0]) == ref


def test_interleaved_inserts_and_queries():
    R = A.random_rows(600, 7, 0.3)
    Q = A.random_queries(600, 8, R[-1][0] + 50)
    a, b = A.AsofTable(), A.BruteTable()
    for (ts, cols), (t0, eq) in zip(R, Q):      # 插一行、查一次，索引要随插入更新
        a.insert(ts, cols)
        b.insert(ts, cols)
        assert a.query(t0, eq) == b.query(t0, eq)


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "asof.cpp"))
    R = A.random_rows(400, 9, 0.2)
    Q = A.random_queries(300, 10, R[-1][0] + 50)
    lines = []
    for ts, cols in R:
        lines.append(f"ROW {ts} " + " ".join(cols))
    for t0, eq in Q:
        lines.append(f"QRY {t0} {len(eq)} " + " ".join(f"{c} {v}" for c, v in eq))
    out = cpprun.run(exe, "\n".join(lines) + "\n").strip().split("\n")
    ref = A.run(R, Q, A.BruteTable)
    assert [None if o == "NONE" else int(o.split()[0]) for o in out] == ref
    R = A.random_rows(3000, 1, 0.1)
    Q = A.random_queries(2000, 2, R[-1][0] + 50)
    res = A.run(R, Q, A.AsofTable)
    b = cpprun.run(exe, "BENCH 3000 2000 1 0.1\n").split()
    assert int(b[1]) == int(b[3]) == sum(x + 1 for x in res if x is not None)

"""第 53 题：事件顺序、状态、只能遍历一次、短路、内存、流式；C++ 的事件顺序和 Python 完全一样。"""
import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import genlist as G  # noqa: E402


def test_pipeline_and_cpp_same_order():
    out_e, log_e = G.trace_pipeline(range(1, 9), lazy=False)
    out_l, log_l = G.trace_pipeline(range(1, 9), lazy=True)
    assert out_e == out_l == [4, 16]
    assert len(log_e) == 22 and len(log_l) == 12
    exe = cpprun.compile_cpp(HERE.parent / "code" / "genlist.cpp")
    lines = cpprun.run(exe, "trace\n").splitlines()
    cpp = {ln.split(":")[0]: [e.strip() for e in ln.split(":", 1)[1].split(";") if e.strip()] for ln in lines}
    assert cpp["eager"] == log_e and cpp["lazy"] == log_l


def test_generator_protocol():
    rows = G.state_trace(3)
    assert [r[1] for r in rows] == ["GEN_CREATED", "GEN_SUSPENDED", "GEN_SUSPENDED", "GEN_SUSPENDED", "GEN_CLOSED"]
    first, second, l1, l2 = G.exhaustion()
    assert first == [0, 1, 4, 9] and second == [] and l1 == l2
    assert G.check_twice_bug(x for x in [3, 1, 2]).startswith("ValueError")
    assert G.check_twice_bug([3, 1, 2]) == (3, 1)
    assert list(itertools.islice(G.fib(), 10)) == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
    assert [m for _, m in G.send_demo([10, 20, 60])] == [10.0, 15.0, 30.0]
    assert list(G.flatten([1, [2, [3, [4]]], 5])) == [1, 2, 3, 4, 5]


def test_short_circuit_and_memory():
    r1, r2, cg, cl = G.short_circuit(range(1, 100_001), 10)
    assert r1 and r2 and cg == 11 and cl == 100_000
    (n, ls, gs, pl, pg), = G.memory([200_000])
    assert gs < 500 and ls > 1_000_000 and pg < 5_000 and pl > 1_000_000


def test_stream():
    for n, size, r1, r2, p1, p2 in G.stream_ticks([5_000, 50_000]):
        assert abs(r1 - r2) < 1e-9 and p2 < 100_000 and p1 > 5 * p2


def test_cpp_other_modes():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "genlist.cpp")
    assert cpprun.run(exe, "fib 10\n").split() == ["0", "1", "1", "2", "3", "5", "8", "13", "21", "34"]
    v = cpprun.run(exe, "bench 100000\n").split()
    assert v[v.index("sum_equal") + 1] == "1" and v[v.index("lazy_bytes") + 1] == "8"
    assert "第二次读到 0 个" in cpprun.run(exe, "once\n")

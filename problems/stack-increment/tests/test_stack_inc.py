import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import stack_inc as S  # noqa: E402


def _txt(cap, ops):
    lines = [str(cap)]
    for op in ops:
        lines.append("push %d" % op[1] if op[0] == "push" else "pop" if op[0] == "pop" else "inc %d %d" % (op[1], op[2]))
    return "\n".join(lines) + "\n"


def test_random_against_naive_and_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "stack_inc.cpp"))
    for seed in range(60):
        cap = 1 + seed % 10
        ops = S.random_ops(300, cap, seed)
        ref = S.run(S.NaiveStack(cap), ops)
        assert S.run(S.CustomStack(cap), ops) == ref
        assert [int(x) for x in cpprun.run(exe, _txt(cap, ops)).split()] == ref


def test_peek_all_and_bench():
    s = S.CustomStack(5)
    for x in (1, 2, 3, 4):
        s.push(x)
    s.increment(2, 10); s.increment(3, 1)
    assert s.peek_all() == [12, 13, 4, 4]
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "stack_inc.cpp"))
    assert "same yes" in cpprun.run(exe, "bench 20000 5000\n")

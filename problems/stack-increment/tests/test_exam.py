import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import stack_inc as S  # noqa: E402


def _txt(cap, ops):
    lines = [str(cap)]
    for op in ops:
        lines.append(f"push {op[1]}" if op[0] == "push" else "pop" if op[0] == "pop" else f"inc {op[1]} {op[2]}")
    return "\n".join(lines) + "\n"


def _py(txt):
    r = subprocess.run([sys.executable, str(CODE / "stackinc_exam.py")], input=txt, capture_output=True, text=True, check=True)
    return [int(x) for x in r.stdout.split()]


def test_leetcode_example_both_languages():
    txt = "3\npush 1\npush 2\npop\npush 2\npush 3\npush 4\ninc 5 100\ninc 2 100\npop\npop\npop\npop\n"
    exe = cpprun.compile_cpp(str(CODE / "stackinc_exam.cpp"))
    assert [int(x) for x in cpprun.run(exe, txt).split()] == [2, 103, 202, 201, -1]
    assert _py(txt) == [2, 103, 202, 201, -1]


def test_random_cpp_python_naive():
    exe = cpprun.compile_cpp(str(CODE / "stackinc_exam.cpp"))
    for seed in range(40):
        cap = 1 + seed % 10
        ops = S.random_ops(300, cap, seed)
        ref = S.run(S.NaiveStack(cap), ops)
        assert S.run(S.CustomStack(cap), ops) == ref
        assert [int(x) for x in cpprun.run(exe, _txt(cap, ops)).split()] == ref
        if seed < 8:
            assert _py(_txt(cap, ops)) == ref


def test_extensions_against_naive():
    for seed in range(100):
        cap = 1 + seed % 10
        ops = S.random_ops(300, cap, seed, top=True)
        assert S.run(S.TopIncStack(cap), ops) == S.run(S.NaiveStack(cap), ops)
        ops = S.random_ops(300, cap, seed, peek=True)
        assert S.run(S.PeekStack(cap), ops) == S.run(S.NaiveStack(cap), ops)


def test_bench_same_answer():
    exe = cpprun.compile_cpp(str(CODE / "stackinc_bench.cpp"))
    assert "same yes" in cpprun.run(exe, "20000 5000\n")

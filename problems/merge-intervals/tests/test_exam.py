import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import merge as M  # noqa: E402
import merge_exam as E  # noqa: E402


def _txt(iv):
    return f"{len(iv)}\n" + "".join(f"{s} {e}\n" for s, e in iv)


def test_examples():
    assert E.merge([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
    assert E.merge([[1, 4], [4, 5]]) == [[1, 5]] and E.merge([[1, 4], [2, 3]]) == [[1, 4]] and E.merge([]) == []
    assert M.gaps([[1, 3], [2, 6], [8, 10]], 0, 12) == [[0, 1], [6, 8], [10, 12]]
    assert M.insert_interval([[1, 3], [6, 9]], [2, 5]) == [[1, 5], [6, 9]]
    assert M.min_removals([[1, 2], [2, 3], [3, 4], [1, 3]]) == 1


def test_exam_cpp_python_brute():
    exe = cpprun.compile_cpp(str(CODE / "merge_exam.cpp"))
    for seed in range(300):
        iv = M.random_intervals(seed % 15, seed)
        ref = M.merge_brute(iv)
        assert E.merge(iv) == ref
        got = [[int(x) for x in ln.split()] for ln in cpprun.run(exe, _txt(iv)).strip().split("\n") if ln]
        assert got == ref
        if seed < 10:
            out = subprocess.run([sys.executable, str(CODE / "merge_exam.py")], input=_txt(iv), capture_output=True, text=True, check=True)
            assert [[int(x) for x in ln.split()] for ln in out.stdout.strip().split("\n") if ln] == ref


def test_extensions():
    exe = cpprun.compile_cpp(str(CODE / "merge.cpp"))
    r = random.Random(3)
    lines, refs = [], []
    for seed in range(300):
        iv = M.random_intervals(seed % 12, seed)
        if iv:
            assert M.max_overlap(iv)[0] == max(sum(1 for s, e in iv if s <= t <= e) for t in range(60))
        base = M.merge(iv)
        new = sorted([r.randint(0, 40)] * 2)
        new[1] += r.randint(0, 8)
        assert M.insert_interval(base, new) == M.merge(base + [new])
        if len(iv) <= 9:
            assert M.min_removals(iv) == M.min_removals_brute(iv)
        lines.append(f"{len(iv)} " + " ".join(f"{s} {e}" for s, e in iv))
        refs.append((M.merge(iv), M.max_overlap(iv)[0] if iv else 0))
    out = cpprun.run(exe, "\n".join(lines) + "\n").strip().split("\n")
    for ln, (ref, ov) in zip(out, refs):
        assert ln == "merged" + "".join(f" [{s},{e}]" for s, e in ref) + f" overlap {ov}"

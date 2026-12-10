import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import merge as M  # noqa: E402


def test_examples():
    assert M.merge([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
    assert M.merge([[1, 4], [4, 5]]) == [[1, 5]] and M.merge([[1, 4], [2, 3]]) == [[1, 4]] and M.merge([]) == []
    assert M.gaps([[1, 3], [2, 6], [8, 10]], 0, 12) == [[0, 1], [6, 8], [10, 12]]


def test_random_against_brute_and_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "merge.cpp"))
    lines, refs = [], []
    for seed in range(300):
        iv = M.random_intervals(seed % 15, seed)
        ref = M.merge_brute(iv)
        assert M.merge(iv) == ref
        if iv:
            assert M.max_overlap(iv)[0] == max(sum(1 for s, e in iv if s <= t <= e) for t in range(60))
        lines.append(f"{len(iv)} " + " ".join(f"{s} {e}" for s, e in iv))
        refs.append((ref, M.max_overlap(iv)[0] if iv else 0))
    out = cpprun.run(exe, "\n".join(lines) + "\n").strip().split("\n")
    for ln, (ref, ov) in zip(out, refs):
        want = "merged" + "".join(f" [{s},{e}]" for s, e in ref) + f" overlap {ov}"
        assert ln == want

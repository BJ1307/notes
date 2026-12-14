import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import robber as R  # noqa: E402
import robber_exam as E  # noqa: E402


def test_examples():
    assert E.rob([1, 2, 3, 1]) == 4 and E.rob([2, 7, 9, 3, 1]) == 12 and E.rob([]) == 0
    assert R.rob_choice([2, 7, 9, 3, 1])[:2] == (12, [0, 2, 4])
    assert R.rob_circle([2, 3, 2]) == 3 and R.rob_circle([1, 2, 3, 1]) == 4


def test_exam_cpp_python_brute():
    exe = cpprun.compile_cpp(str(CODE / "robber_exam.cpp"))
    r = random.Random(1)
    for i in range(300):
        a = [r.randint(0, 30) for _ in range(r.randint(0, 13))]
        txt = f"{len(a)}\n" + " ".join(map(str, a)) + "\n"
        ref = R.rob_brute(a)
        assert E.rob(a) == ref == R.rob_choice(a)[0]
        assert int(cpprun.run(exe, txt)) == ref
        if i < 10:
            out = subprocess.run([sys.executable, str(CODE / "robber_exam.py")], input=txt, capture_output=True, text=True, check=True)
            assert int(out.stdout) == ref


def test_extensions():
    exe = cpprun.compile_cpp(str(CODE / "robber.cpp"))
    r = random.Random(2)
    lines, refs = [], []
    for _ in range(300):
        a = [r.randint(0, 30) for _ in range(r.randint(1, 12))]
        k = r.randint(1, 4)
        assert R.rob_circle(a) == R.rob_circle_brute(a)
        assert R.rob_gap(a, k) == R.rob_gap_brute(a, k)
        jobs = []
        for _ in range(r.randint(0, 10)):
            s = r.randint(0, 20)
            jobs.append((s, s + r.randint(1, 6), r.randint(1, 20)))
        w, _ = R.weighted_intervals(jobs)
        assert w == R.weighted_brute(jobs)
        lines.append(f"rob {len(a)} " + " ".join(map(str, a)))
        refs.append(("rob", R.rob(a)))
        lines.append(f"jobs {len(jobs)} " + " ".join(f"{s} {e} {x}" for s, e, x in jobs))
        refs.append(("jobs", w))
    out = cpprun.run(exe, "\n".join(lines) + "\n").strip().split("\n")
    for ln, (kind, v) in zip(out, refs):
        f = ln.split()
        assert f[0] == kind and int(f[1]) == v

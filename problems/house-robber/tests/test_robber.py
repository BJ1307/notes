import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import robber as R  # noqa: E402


def test_examples():
    assert R.rob([1, 2, 3, 1]) == 4 and R.rob([2, 7, 9, 3, 1]) == 12 and R.rob([]) == 0
    assert R.rob_choice([2, 7, 9, 3, 1])[:2] == (12, [0, 2, 4])


def test_random_against_brute_and_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "robber.cpp"))
    r = random.Random(1)
    lines, refs = [], []
    for _ in range(300):
        n = r.randint(0, 13)
        a = [r.randint(0, 30) for _ in range(n)]
        v, picked, _ = R.rob_choice(a)
        assert v == R.rob(a) == R.rob_brute(a)
        lines.append("rob %d %s" % (n, " ".join(map(str, a))))
        refs.append(("rob", v))
        m = r.randint(0, 10)
        jobs = []
        for _ in range(m):
            s = r.randint(0, 20)
            jobs.append((s, s + r.randint(1, 6), r.randint(1, 20)))
        w, c = R.weighted_intervals(jobs)
        assert w == R.weighted_brute(jobs)
        lines.append("jobs %d %s" % (m, " ".join(f"{s} {e} {x}" for s, e, x in jobs)))
        refs.append(("jobs", w))
    out = cpprun.run(exe, "\n".join(lines) + "\n").strip().split("\n")
    for ln, (kind, v) in zip(out, refs):
        f = ln.split()
        assert f[0] == kind and int(f[1]) == v

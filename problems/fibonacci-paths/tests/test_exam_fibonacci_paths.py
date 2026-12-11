import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import fib_paths as P  # noqa: E402


def random_dag(rng, n, m, vmax):
    perm = list(range(n)); rng.shuffle(perm)
    edges = set()
    while len(edges) < m:
        a, b = sorted(rng.sample(range(n), 2))
        edges.add((perm[a], perm[b]))
    return [rng.randint(0, vmax) for _ in range(n)], sorted(edges)


def test_exam_cpp(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = random.Random(0)
    for _ in range(80):
        n = rng.randint(2, 8)
        m = rng.randint(1, n * (n - 1) // 2)
        val, edges = random_dag(rng, n, m, 4)
        inp = f"{n} {len(edges)}\n" + " ".join(map(str, val)) + "\n" + "\n".join(f"{u} {v}" for u, v in edges)
        out = int(subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout)
        assert out == P.brute(n, val, edges) % 1_000_000_007
    inp = "2 2\n1 1\n0 1\n1 0\n"                                  # 有环
    assert int(subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout) == -1

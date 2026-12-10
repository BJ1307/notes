import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import orderq as O  # noqa: E402


def _text(ops):
    return "".join(f"{o} {i}" + ("" if x is None else f" {x}") + "\n" for o, i, x in ops)


def test_example():
    q = O.OrderQueue()
    for i, n in [("1", 1), ("2", 2), ("3", 3), ("4", 4)]:
        q.put(i, n)
    q.delete("2")
    q.modify("3", 1)
    assert q.query("4") == (2, 2) and q.query("1") == (0, 0) and q.query("3") == (1, 1)


def test_fenwick_append_matches_prefix_sums():
    import random
    rng = random.Random(0)
    f, a = O.Fenwick(), []
    for _ in range(500):
        v = rng.randint(-5, 9)
        f.append(v); a.append(v)
        if rng.random() < 0.3:
            i = rng.randint(1, len(a)); d = rng.randint(-3, 3)
            f.add(i, d); a[i - 1] += d
        j = rng.randint(0, len(a))
        assert f.prefix(j) == sum(a[:j])


def test_random_against_naive_and_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "orderq.cpp"))
    for seed in range(20):
        ops = O.random_ops(1500, seed, 5)
        ref = O.run_ops(O.NaiveQueue(), ops)
        assert O.run_ops(O.OrderQueue(), ops) == ref
        out = [tuple(map(int, ln.split())) for ln in cpprun.run(exe, _text(ops)).split("\n") if ln]
        assert out == ref

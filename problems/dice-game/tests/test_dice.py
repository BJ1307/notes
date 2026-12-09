"""第 11 题：金标准 Python 的例子、手写二分和标准库一致、和 Fraction 暴力解对拍、比较次数、C++ 和 Python 一致。"""
import bisect
import random
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import bisect_src  # noqa: E402
import cpprun  # noqa: E402
import dice  # noqa: E402

T3 = [[[1, 4, 4], [2], [3]], [[1, 2], [1]], [[2, 4, 9], [1, 6, 8], [3, 5, 7]]]
G = dice.DiceGame()


def P(a, b):
    return Fraction(sum(x > y for x in a for y in b), len(a) * len(b))


def brute(ds):
    k = len(ds)
    M = [[P(ds[i], ds[j]) if i != j else None for j in range(k)] for i in range(k)]
    rows = [min(M[i][j] for j in range(k) if j != i) for i in range(k)]
    best = max(rows); bi = rows.index(best)
    bj = min(j for j in range(k) if j != bi and M[bi][j] == best)
    adv = [i for i in range(k) if rows[i] > Fraction(1, 2)]
    sign = lambda q: (q > Fraction(1, 2)) - (q < Fraction(1, 2))
    w = max(min(sign(M[i][j]) for j in range(k) if j != i) for i in range(k))
    return bi, bj, best, (adv[0] if adv else None), ["Bob", "Tie", "Alice"][w + 1]


def rand_dice(rng):
    hi = rng.choice([2, 3, 6, 20])
    ds = [[rng.randint(1, hi) for _ in range(rng.randint(1, 5))] for _ in range(rng.randint(2, 6))]
    if rng.random() < 0.3:
        ds[rng.randrange(len(ds))] = [rng.randint(hi, hi + 5) for _ in range(rng.randint(1, 5))]
    return ds


def test_examples():
    assert G.win_probability([1, 3, 3], [2, 3]) == 1 / 3
    assert [G.alice_best_choice(t) for t in T3] == [(0, 1, 2 / 3), (0, 1, 1 / 2), (0, 2, 4 / 9)]
    assert [G.alice_advantage_choice(t) for t in T3] == [0, None, None]
    assert [G.alice_has_advantage(t) for t in T3] == [True, False, False]
    assert [G.winner(t) for t in T3] + [G.winner([[1, 4], [2, 3]])] == ["Alice", "Tie", "Bob", "Tie"]


def test_handwritten_bisect_matches_stdlib():
    rng = random.Random(0)
    for _ in range(20000):
        a = sorted(rng.randint(-5, 5) for _ in range(rng.randint(0, 10)))
        x = rng.randint(-7, 7)
        assert bisect_src.bisect_left(a, x) == bisect.bisect_left(a, x)
        assert bisect_src.bisect_right(a, x) == bisect.bisect_right(a, x)


def test_against_fraction_brute():
    rng = random.Random(1)
    for _ in range(4000):
        ds = rand_dice(rng)
        assert G.win_probability(ds[0], ds[1]) == float(P(ds[0], ds[1]))
        bi, bj, best, adv, w = brute(ds)
        assert G.alice_best_choice(ds) == (bi, bj, float(best))
        assert G.alice_advantage_choice(ds) == adv and G.alice_has_advantage(ds) == (adv is not None)
        assert G.winner(ds) == w


def test_part2_uses_at_most_2k_minus_2_comparisons():
    rng = random.Random(2)
    calls = []

    class Counting(dice.DiceGame):
        def _wins(self, a, b):
            calls.append(1)
            return super()._wins(a, b)

    for _ in range(500):
        ds = rand_dice(rng); calls.clear()
        Counting().alice_advantage_choice(ds)
        assert len(calls) <= 2 * (len(ds) - 1)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE / "harness.cpp")
    rng = random.Random(3)
    cases = T3 + [[[1, 4], [2, 3]]] + [rand_dice(rng) for _ in range(3000)]
    inp = [str(len(cases))]
    for ds in cases:
        inp.append(str(len(ds))); inp += [f"{len(d)} " + " ".join(map(str, d)) for d in ds]
    out = cpprun.run(exe, "\n".join(inp) + "\n").splitlines()
    for ds, line in zip(cases, out):
        wp, i, j, p, adv, has, awp, w = line.split()
        bi, bj, best = G.alice_best_choice(ds)
        a = G.alice_advantage_choice(ds)
        assert float(wp) == G.win_probability(ds[0], ds[1])
        assert (int(i), int(j), float(p)) == (bi, bj, best) and float(awp) == best
        assert int(adv) == (-1 if a is None else a) and int(has) == int(G.alice_has_advantage(ds))
        assert w == G.winner(ds)

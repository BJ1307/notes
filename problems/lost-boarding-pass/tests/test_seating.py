"""第 20 题：精确分布、闭式解、递推三者一致；模拟落在置信区间内；变体。"""
import math
import random
import sys
from fractions import Fraction
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import seating as st  # noqa: E402


def brute(n, first_avoids_own=False):
    """把所有随机选择的分支完整展开（小 n），返回每位乘客坐对的精确概率。"""
    probs = [Fraction(0)] * (n + 1)

    def go(i, free, prob, seated_ok):
        if i > n:
            for k in seated_ok: probs[k] += prob
            return
        if i == 1:
            opts = [s for s in free if not (first_avoids_own and s == 1)]
        elif i in free:
            go(i + 1, free - {i}, prob, seated_ok + [i]); return
        else:
            opts = sorted(free)
        for s in opts:
            go(i + 1, free - {s}, prob / len(opts), seated_ok + ([i] if s == i else []))
    go(1, frozenset(range(1, n + 1)), Fraction(1), [])
    return probs


def test_exact_matches_full_enumeration():
    for n in range(2, 8):
        assert st.exact_probs(n)[1:] == brute(n)[1:]
        assert st.exact_probs(n, True)[1:] == brute(n, True)[1:]


def test_formula_and_recursion():
    for n in [2, 3, 5, 10, 100]:
        p = st.exact_probs(n)
        assert all(p[k] == st.formula(n, k) for k in range(1, n + 1))
        assert p[n] == Fraction(1, 2) == st.recursion(n)


def test_first_avoids_own_variant():
    for n in [3, 4, 10, 100]:
        assert st.exact_probs(n, True)[n] == Fraction(n - 2, 2 * (n - 1))


def test_last_two_both_correct_is_one_third():
    """最后两位都坐对 = 在第 n-1 位登机前已经归位（g = 1）。"""
    for n in [3, 5, 10, 100]:
        dist = [Fraction(0)] + [Fraction(1, n)] * n
        for i in range(2, n - 1):
            b = dist[i]; dist[i] = 0; ch = [1] + list(range(i + 1, n + 1))
            for g in ch: dist[g] += b / len(ch)
        assert dist[1] == Fraction(1, 3)


def test_expected_wrong_seats():
    """坐错的人数期望 = (n-1)/n + (H_n - 1)。"""
    for n in [2, 5, 100]:
        p = st.exact_probs(n)
        H = sum(Fraction(1, m) for m in range(1, n + 1))
        assert sum(1 - p[k] for k in range(1, n + 1)) == Fraction(n - 1, n) + H - 1


def test_simulation_within_4_sigma():
    rng = random.Random(0); T = 20000
    for n, avoid, want in [(100, False, 0.5), (100, True, 49 / 99), (2, False, 0.5)]:
        got = st.simulate(n, T, rng, first_avoids_own=avoid)
        assert abs(got - want) < 4 * math.sqrt(want * (1 - want) / T)


def test_henze_last_generalization():
    """前 k 位都乱坐时，第 i 位（i > k）坐对的概率是 (n-i+1)/(n-i+k+1)（Henze 和 Last）。"""
    for n in range(3, 8):
        for k in range(1, min(n - 1, 3) + 1):
            p = st.brute_probs(n, k)
            for i in range(k + 1, n + 1):
                assert p[i] == Fraction(n - i + 1, n - i + k + 1), (n, k, i)
    assert st.brute_probs(6, 1)[1:] == st.exact_probs(6)[1:]
    got = st.simulate(100, 20000, random.Random(3), k_lost=2)
    assert abs(got - 1 / 3) < 4 * math.sqrt(2 / 9 / 20000)


def test_smallest_seat_rule():
    for n in range(2, 9):
        assert st.last_ok_smallest_rule(n) == 1 - Fraction(1, n)

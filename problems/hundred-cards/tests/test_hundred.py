import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import hundred as C  # noqa: E402


def test_answer():
    assert C.D(27) == 95 and C.D(28) == 101 and C.best_c(100) == 28
    cd = C.construct(100)
    assert sum(cd.values()) == 100 and all(n >= 0 for n in cd.values())
    best, guesses, _ = C.guesser(cd)
    assert abs(best - 0.28) < 1e-12 and guesses == [2, 4, 7, 14, 28]
    for N in range(1, 25):                                  # 动态规划核对小 N
        assert C.brute_min_max(N) == C.best_c(N)


def test_five_values_followup():
    from fractions import Fraction as Fr
    counts, val = C.five_no_cost()
    assert counts == {1: 60, 2: 30, 3: 20, 4: 15, 5: 12} and val == Fr(60, 137)
    total, N, c, deck = C.five_with_cost()
    assert N == 8 and c == 4 and abs(total - 0.58) < 1e-12 and deck == {1: 4, 2: 2, 3: 1, 4: 1}


def test_extensions():
    from fractions import Fraction as Fr
    # 拓展 1：随机写，对方猜什么都得 1/H_K
    assert C.hidden_random_deck(5) == Fr(60, 137)
    assert abs(float(C.hidden_random_deck(28)) - 0.2546) < 1e-4 and float(C.hidden_random_deck(28)) < 0.28
    # 拓展 2：只能写到 m：m = 5 时上限 45，m ≥ 27 时 28
    assert C.capped_c(5) == 45 and sum(44 // v for v in range(1, 6)) == 99 and sum(45 // v for v in range(1, 6)) == 102
    assert C.capped_c(26) > 28 and all(C.capped_c(m) == 28 for m in (27, 28, 50, 100))
    for m in range(1, 30):
        assert C.capped_c(m) >= 100 / sum(1 / v for v in range(1, m + 1)) - 1e-9


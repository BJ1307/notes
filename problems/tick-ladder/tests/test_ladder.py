"""第 32 题：和"把所有合法价格列出来"的暴力解逐一对照；随机阶梯；配置检查；取整；C++ 与 Python 一致。"""
import random
import sys
from bisect import bisect_left
from decimal import Decimal
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import ladder as Lm  # noqa: E402


def brute_prices(table, max_price):
    """逐格往上走，把所有合法价格列成一张表（用 Decimal 精确计算）。"""
    lo = [Decimal(a) for a, _ in table] + [Decimal(max_price)]
    out = []
    for i, (_, t) in enumerate(table):
        p = lo[i]
        while p < lo[i + 1]:
            out.append(p); p += Decimal(t)
    out.append(lo[-1])
    return out


def test_hkex_against_brute_force():
    L = Lm.Ladder(Lm.HKEX_TABLE, Lm.HKEX_MAX)
    allp = brute_prices(Lm.HKEX_TABLE, Lm.HKEX_MAX)
    assert [Decimal(L.fmt(u)) for u in L.all_prices()] == allp
    rng = random.Random(0)
    for _ in range(3000):
        i, n = rng.randrange(len(allp)), rng.randrange(-400, 401)
        p = allp[i]
        if 0 <= i + n < len(allp):
            assert Decimal(L.move(str(p), n)) == allp[i + n]
        else:
            with pytest.raises(Lm.LadderError):
                L.move(str(p), n)
        j = rng.randrange(len(allp))
        assert L.count(str(p), str(allp[j])) == abs(i - j) + 1


def test_random_ladders():
    rng = random.Random(1)
    for _ in range(200):
        k = rng.randint(1, 6)
        ticks = [rng.choice([1, 2, 5, 10, 20, 25, 50]) for _ in range(k)]
        lo, cur = [], rng.randint(1, 50)
        for t in ticks:
            lo.append(cur); cur += t * rng.randint(1, 30)
        table = [(str(Decimal(a) / 100), str(Decimal(t) / 100)) for a, t in zip(lo, ticks)]
        mx = str(Decimal(cur) / 100)
        L = Lm.Ladder(table, mx)
        allp = brute_prices(table, mx)
        assert L.max_index + 1 == len(allp)
        for _ in range(50):
            i, j = rng.randrange(len(allp)), rng.randrange(len(allp))
            assert Decimal(L.move(str(allp[i]), j - i)) == allp[j]
            assert L.count(str(allp[i]), str(allp[j])) == abs(i - j) + 1


def test_validation_and_rounding():
    with pytest.raises(Lm.LadderError):
        Lm.Ladder([("0.01", "0.001"), ("0.25", "0.004")], "1.00")      # 0.25→1.00 长 0.75，不是 0.004 的整数倍
    L = Lm.Ladder(Lm.HKEX_TABLE, Lm.HKEX_MAX)
    assert not L.is_valid("10.01") and L.is_valid("10.02") and L.is_valid("10.00") and L.is_valid("9.99")
    assert L.round_price("10.01", "down") == "10.000" and L.round_price("10.01", "up") == "10.020"
    assert L.tick_up("10.00") == "0.020" and L.tick_down("10.00") == "0.010"
    allp = brute_prices(Lm.HKEX_TABLE, Lm.HKEX_MAX)
    rng = random.Random(2)
    for _ in range(2000):
        x = Decimal(rng.randrange(10, 9_995_000)) / 1000
        k = bisect_left(allp, x)
        up = allp[k]; down = allp[k] if allp[k] == x else allp[k - 1]
        assert Decimal(L.round_price(str(x), "up")) == up and Decimal(L.round_price(str(x), "down")) == down


def test_naive_is_wrong_across_boundary():
    L = Lm.Ladder(Lm.HKEX_TABLE, Lm.HKEX_MAX)
    assert L.move("9.98", 5) == "10.060"
    assert abs(Lm.naive_move("9.98", 5, Lm.HKEX_TABLE) - 10.03) < 1e-9


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "ladder.cpp")
    L = Lm.Ladder(Lm.HKEX_TABLE, Lm.HKEX_MAX)
    allp = brute_prices(Lm.HKEX_TABLE, Lm.HKEX_MAX)
    rng = random.Random(3)
    cmds, want = [], []
    for _ in range(500):
        i, n = rng.randrange(len(allp)), rng.randrange(-300, 301)
        cmds.append(f"move {allp[i]} {n}")
        want.append(L.move(str(allp[i]), n) if 0 <= i + n < len(allp) else "out")
        j = rng.randrange(len(allp))
        cmds.append(f"count {allp[i]} {allp[j]}"); want.append(str(abs(i - j) + 1))
    cmds += ["valid 10.01", "valid 10.02", "round 10.01 up", "round 10.01 down"]; want += ["0", "1", "10.020", "10.000"]
    head = f"{len(Lm.HKEX_TABLE)} {Lm.HKEX_MAX}\n" + "\n".join(f"{a} {t}" for a, t in Lm.HKEX_TABLE) + "\n"
    assert cpprun.run(exe, head + "\n".join(cmds) + "\n").split() == want

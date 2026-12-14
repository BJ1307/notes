"""Part 1：三个 C++ 版本（完整版 book.cpp、考场版 book_exam.cpp、数组版 book_array.cpp）、Python 考场版 book_exam.py
和 Python 参考实现逐行对拍。

1. 题目文档里的例子，逐行和文档给的答案比。
2. 随机生成的合法更新序列（含改价、加量、减量、删空、超过 5 档），和"每行从头把活着的订单加总"的暴力解比。
3. 5 天真实数据，全部列和 Python 的 book.replay / pipeline.replay_l3 比。
"""
import random
import sys
from collections import defaultdict
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
from book import replay  # noqa: E402

LV = [f"{x}{k}" for k in range(5) for x in ("bp", "bq")] + [f"{x}{k}" for k in range(5) for x in ("ap", "aq")]
EXTRA = ["nb0", "na0", "pos", "rm_qty", "cleared"]


@pytest.fixture(scope="module")
def exes():
    return {name: cpprun.compile_cpp(CODE / f"{name}.cpp") for name in ("book", "book_exam", "book_array")}


def run_csv(exe, df):
    return pd.read_csv(StringIO(cpprun.run(exe, df.to_csv(index=False))))


def zero_empty_prices(out):
    """空档的价格题目说"随意"：比较之前把数量为 0 的档的价格统一记成 0。"""
    out = out.copy()
    for x, k in [(x, k) for x in "ba" for k in range(5)]:
        out.loc[out[f"{x}q{k}"] == 0, f"{x}p{k}"] = 0
    return out


DOC = pd.DataFrame({"timestamp": [0, 1, 2, 3, 4], "side": list("bbbab"), "action": list("aamad"),
                    "id": [1, 2, 1, 3, 2], "price": [15, 15, 20, 30, 15], "quantity": [3, 5, 3, 1, 5]})
DOC_EXPECT = [  # (bp0, bq0, bp1, bq1, ap0, aq0)，来自题目文档
    (15, 3, None, 0, None, 0), (15, 8, None, 0, None, 0), (20, 3, 15, 5, None, 0),
    (20, 3, 15, 5, 30, 1), (20, 3, None, 0, 30, 1)]


def test_document_example(exes):
    for name, exe in exes.items():
        out = run_csv(exe, DOC)
        assert list(out.columns[:3]) == ["timestamp", "price", "side"]
        for (_, r), e in zip(out.iterrows(), DOC_EXPECT):
            got = (r.bp0, r.bq0, r.bp1, r.bq1, r.ap0, r.aq0)
            assert all(g == x for g, x in zip(got, e) if x is not None), (name, got, e)
            assert r[[c for c in LV if c.startswith(("bq2", "bq3", "bq4", "aq1", "aq2", "aq3", "aq4"))]].eq(0).all()


def random_stream(rng, n=400, price_moves=True):
    live = {"b": {}, "a": {}}; nxt = {"b": 0, "a": 0}; rows = []
    for t in range(n):
        s = rng.choice("ba")
        L = live[s]
        r = rng.random()
        if not L or r < 0.45:
            p = rng.randrange(95, 100) * 5 if s == "b" else rng.randrange(101, 106) * 5   # 买卖不交叉
            oid = nxt[s]; nxt[s] += 1; q = rng.randint(1, 4); L[oid] = (p, q); a = "a"
        elif r < 0.8:
            oid = rng.choice(list(L)); p, q = L.pop(oid); a = "d"
        else:
            oid = rng.choice(list(L)); p, q = L[oid]
            if price_moves and rng.random() < 0.3:
                p = rng.randrange(95, 100) * 5 if s == "b" else rng.randrange(101, 106) * 5
            q2 = q
            while q2 == q: q2 = rng.randint(1, 5)
            q = q2; L[oid] = (p, q); a = "m"
        rows.append((t // 3, s, a, oid, p, q))
    return pd.DataFrame(rows, columns=["timestamp", "side", "action", "id", "price", "quantity"])


def brute_levels(df):
    """暴力解：每一行之后，把所有还活着的订单按 (边, 价格) 重新加总，取前 5 档。"""
    live = {}; out = []
    for s, a, i, p, q in zip(df.side, df.action, df.id, df.price, df.quantity):
        if a == "d": del live[(s, i)]
        else: live[(s, i)] = (p, q)
        agg = {"b": defaultdict(int), "a": defaultdict(int)}
        for (s2, _), (p2, q2) in live.items(): agg[s2][p2] += q2
        bids = sorted(agg["b"].items(), reverse=True)[:5]; asks = sorted(agg["a"].items())[:5]
        row = []
        for side_levels in (bids, asks):
            for k in range(5):
                row += list(side_levels[k]) if k < len(side_levels) else [0, 0]
        out.append(row)
    return pd.DataFrame(out, columns=LV)


def test_random_streams_against_brute_force(exes):
    rng = random.Random(0)
    for _ in range(150):
        df = random_stream(rng)
        want = brute_levels(df)
        ref = replay(df)[LV].reset_index(drop=True)
        assert ref.equals(want)
        for exe in exes.values():
            got = zero_empty_prices(run_csv(exe, df))
            assert got[LV].equals(want)
            assert (got.timestamp == df.timestamp).all() and (got.price == df.price).all() and (got.side == df.side).all()


def test_queue_fields_against_python(exes):
    from pipeline import replay_l3          # 第 2 部分用的 Python 逐单回放（不处理改价，所以这里只生成改量）
    rng = random.Random(1)
    for _ in range(150):
        df = random_stream(rng, price_moves=False)
        got = run_csv(exes["book"], df); ref = replay_l3(df)
        for c in EXTRA:
            assert (got[c].to_numpy() == ref[c].to_numpy().astype(int)).all(), c


@pytest.mark.parametrize("day", ["20190610", "20190611", "20190612", "20190613", "20190614"])
def test_real_days(exes, day):
    import data
    df = data.raw(day)
    ref, _ = data.book(day)
    l3 = data.l3(day)
    full = zero_empty_prices(run_csv(exes["book"], df))
    mini = zero_empty_prices(run_csv(exes["book_exam"], df))
    arr = zero_empty_prices(run_csv(exes["book_array"], df))
    ref = zero_empty_prices(ref)
    assert len(full) == len(df) == len(mini) == len(arr)
    for got in (full, mini, arr):
        assert (got[LV].to_numpy() == ref[LV].to_numpy()).all()
        assert (got.timestamp.to_numpy() == df.timestamp.to_numpy()).all()
    for c in EXTRA:
        assert (full[c].to_numpy() == l3[c].to_numpy().astype(int)).all(), c


def run_py_exam(df):
    import subprocess
    out = subprocess.run([sys.executable, str(CODE / "book_exam.py")], input=df.to_csv(index=False),
                         capture_output=True, text=True, check=True).stdout
    return pd.read_csv(StringIO(out))


def test_python_exam():
    out = run_py_exam(DOC)
    for (_, r), e in zip(out.iterrows(), DOC_EXPECT):
        got = (r.bp0, r.bq0, r.bp1, r.bq1, r.ap0, r.aq0)
        assert all(g == x for g, x in zip(got, e) if x is not None)
    rng = random.Random(2)
    for _ in range(60):
        df = random_stream(rng)
        got = zero_empty_prices(run_py_exam(df))
        assert got[LV].equals(brute_levels(df))

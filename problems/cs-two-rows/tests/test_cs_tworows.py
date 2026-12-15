import sys
from pathlib import Path
import numpy as np
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_tworows as T


@pytest.fixture(scope="module")
def DX():
    D = T.deals()
    return D, T.contracts(D)


def test_moments(DX):
    D, X = DX
    assert len(D) == 13 * 12 * 11 * 10 * 9 * 8
    assert abs(X["和"].mean() - 42) < 1e-9 and abs(X["和"].std() - 7) < 1e-9
    th = T.group_mean(D, ["a1", "b1"], X["和"])
    assert np.allclose(th, 4 * 91 / 11 + 7 / 11 * (D[:, 0] + D[:, 3]))   # 面试官的和估值是 a1 + b1 的线性函数


def test_pnl(DX):
    D, X = DX
    f, o, p = T.pnl(D, X["最大"], 4)
    assert abs(f - 0.541) < 2e-3 and abs(o + 0.182) < 2e-3
    f, o, p = T.pnl(D, X["二元"], 8)
    assert p == 1.0 and abs(f - o) < 1e-12


def test_example(DX):
    D, X = DX
    log, pos, final, pnl = T.play_example(D, X, (10, 4, 8, 3, 12, 6))
    assert [r["反应"] for r in log] == ["不交易", "卖", "买", "不交易", "卖", "不交易"]
    assert log[-1]["剩余a1b1组合"] == 2


def test_book_and_moments(DX):
    D, X = DX
    mm = T.mental_moments()
    assert mm["row"] == 35 and mm["both"] == 49 and mm["diff"] == 91
    log, pos, final, pnl = T.play_example(D, X, (10, 4, 8, 3, 12, 6))
    book, n = T.book_after(D, X, (10, 4, 8, 3, 12, 6), log, pos)
    assert n > 0 and book["二元"]["仓位"] == -1 and abs(book["二元"]["期望盈亏"] - (52.2 - book["二元"]["公允"])) < 1e-9


def test_breakeven_width_and_binary_update():
    from scipy.optimize import brentq
    D = T.deals(); X = T.contracts(D)
    th = T.group_mean(D, ["a1", "b1"], X["和"]); dev = np.abs(th - 42)
    s = brentq(lambda s: 0.5 * s - 0.5 * np.maximum(dev - s, 0).mean(), 0.01, 60)
    assert 1.3 < s < 1.6
    thb = T.group_mean(D, ["a1", "b1"], X["二元"]); buy = thb > X["二元"].mean()
    assert ((D[buy, 0] - D[buy, 3]) > 0).all()
    assert abs(X["二元"][buy].mean() - 68.5) < 0.1 and abs(X["和"][buy].mean() - 42) < 1e-9

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cardmm as C  # noqa: E402
from math import comb  # noqa: E402


def test_closed_forms_match_enumeration():
    st = C.stats([])
    n = comb(40, 4)
    hand = {"X1 总点数": 22, "X2 红牌点数": 11,
            "X3 24/方块数": sum(24 / d * comb(10, d) * comb(30, 4 - d) for d in range(1, 5)) / n,
            "X4 梅花最小点数": sum(comb(41 - k, 4) - comb(30, 4) for k in range(1, 11)) / n,   # Σ P(有梅花且都 ≥ k)
            "X5 5^红牌数": sum(5 ** r * comb(20, r) * comb(20, 4 - r) for r in range(5)) / n}
    for k, v in hand.items():
        assert abs(st[k][0] - v) < 1e-9
    var1 = 4 * 8.25 * 36 / 39; var2 = 4 * 11.6875 * 36 / 39                # 无放回抽样的方差公式
    assert abs(st["X1 总点数"][1] ** 2 - var1) < 1e-9 and abs(st["X2 红牌点数"][1] ** 2 - var2) < 1e-9
    assert C.min_dice()[0] == C.F(3913, 800)


def test_extensions():
    x3 = C.CONTRACTS["X3 24/方块数"]
    p0 = comb(30, 4) / comb(40, 4)
    assert abs(C.expect([], C.x3_alt) - (C.expect([], x3) + 24 * p0)) < 1e-9
    k = [C.parse("8♠")]
    assert C.expect(k, x3) < C.expect([], x3) and C.expect(k, C.x3_alt) > C.expect([], C.x3_alt)   # 同一张牌，方向相反
    log = C.mock()[0]
    h = C.last_card_hedges(log)
    assert h["两注一起最小方差"][3] <= h["先颜色、再按剩下的看大小"][3] + 1e-12 <= h["只下颜色"][3] < h["颜色和大小分别按公式"][3]
    assert abs(h["先颜色、再按剩下的看大小"][1] - 1.367) < 0.01


def test_next_card_split_and_mock():
    sp = C.next_card_split([], {"X2 红牌点数": 1}, {"X2 红牌点数": 11})
    assert abs(sp["P红"] - 0.5) < 1e-12 and abs((sp["红"] + sp["黑"]) / 2 - sp["均值"]) < 1e-9
    log, final, price, pos, tp, bp = C.mock()
    assert final == {"X1 总点数": 27, "X2 红牌点数": 18, "X3 24/方块数": 24.0, "X4 梅花最小点数": 3, "X5 5^红牌数": 25}
    assert abs(sum(tp.values()) - 52.5) < 1e-9

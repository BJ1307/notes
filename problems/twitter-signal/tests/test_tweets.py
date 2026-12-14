"""第 22 题：分词、代码识别、否定、时间归属的单元测试；清洗确实去掉了机器人"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import extensions as X  # noqa: E402
import tweets as tw  # noqa: E402


def test_cashtags():
    assert tw.cashtags("long $alfa and $BRVO, short $ALFA") == ["ALFA", "BRVO"]
    assert tw.cashtags("$ABCDEFG is not a ticker; $5 is a price") == []
    assert tw.cashtags("$NOTINUNIVERSE $NOVA") == ["NOVA"]


def test_sentiment_and_negation():
    assert tw.sentiment("bullish on $ALFA, buying more") == (2, 0)
    assert tw.sentiment("not bullish on $ALFA") == (0, 1)
    assert tw.sentiment("this won't crash") == (1, 0) and tw.sentiment("I dont think this will crash") == (0, 1)   # 否定词只管后面 3 个词以内
    assert tw.sentiment("anyone watching $ALFA?") == (0, 0)


def test_signal_day():
    assert tw.signal_day(5, 15 * 60 + 44) == 5 and tw.signal_day(5, 15 * 60 + 45) == 6


def test_cleaning_removes_bots_and_retweets():
    rows = [(1, 600, 1, 500, 900, "bullish on $ALFA"), (1, 601, 2, 300, 800, "RT @u1: bullish on $ALFA"),
            (1, 602, 3, 5, 3, "$ALFA to the moon!!! buy now"), (1, 603, 4, 400, 700, "bullish   ON $alfa"),
            (1, 604, 5, 400, 700, "$ALFA $BRVO $CHRL $DLTA buy")]
    raw, clean = tw.aggregate(rows, clean=False), tw.aggregate(rows, clean=True)
    assert raw[(1, "ALFA")]["n"] == 5 and clean[(1, "ALFA")]["n"] == 1


def test_cleaning_improves_signal():
    from scipy.stats import spearmanr
    rows, ret = tw.simulate(n_days=120, seed=1)
    res = {}
    for clean in (False, True):
        M = tw.to_matrix(tw.aggregate(rows, clean=clean), 120, "bullishness")
        ics = [spearmanr(M[d][~np.isnan(M[d])], ret[d + 1][~np.isnan(M[d])])[0] for d in range(5, 120)]
        res[clean] = np.nanmean(ics)
    assert res[True] > res[False] > 0


def test_skill_and_multiple_testing():
    rows, ret, authors = tw.simulate(n_days=120, with_authors=True)
    H = tw.user_hit_rates(rows, ret)
    rate = lambda sk: sum(H[a][0] for a in H if authors[a][2] == sk) / sum(H[a][1] for a in H if authors[a][2] == sk)
    assert 0.5 < rate(False) < rate(True) < 0.6
    assert abs(X.theory_hit(3.0) - 0.565) < 0.002 and abs(X.theory_hit(0.8) - 0.535) < 0.002
    assert abs(X.posts_needed(0.03) - 1111.1) < 1
    t = X.random_signal_tstats(ret, n_signals=10)
    assert np.all(np.abs(t) < 4.5)

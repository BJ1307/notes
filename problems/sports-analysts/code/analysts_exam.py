"""考场版：60–70 分钟里能写完的整条流程。train/test 是题目给的两张表（行按时间排好）。"""
import numpy as np
from sklearn.linear_model import LogisticRegression

A = [f"a{i}" for i in range(10)]


def prepare(df, city=None):
    if city is None:   # 每支球队的主场城市 = 它做主队时最常见的比赛地点
        city = df.groupby("home")["location"].agg(lambda s: s.mode().iloc[0])
    d = df.copy()
    d["at_home"] = (d.location == d.home.map(city)).astype(int) - (d.location == d.away.map(city)).astype(int)
    return d, city


def X(d):
    return np.c_[(d[A].to_numpy() - 4.5) / 2, d.at_home.to_numpy()]


def fit(d, half_life, years):
    t = np.arange(len(d)) / len(d) * years              # 没有日期：行号就是时间
    w = 0.5 ** ((years - t) / half_life)                # 越近的比赛权重越大
    return LogisticRegression(max_iter=2000).fit(X(d), d.home_win, sample_weight=w)


def diagnose(train):
    seg = np.arange(len(train)) * 6 // len(train)       # 按行号切成 6 段，约 10 年一段
    by_decade = train[A].ge(5).eq(train.home_win.astype(bool), axis=0).groupby(seg).mean()
    return by_decade.round(2), train[A].corr().round(2)


def solve(train_raw, test_raw, grid=(1, 2, 4, 8, 16, 1e9)):
    train, city = prepare(train_raw)
    test, _ = prepare(test_raw, city)
    cut = len(train) * 5 // 6                           # 前 50 年拟合、后 10 年验证
    y_val = train.home_win.to_numpy()[cut:]
    score = {h: (fit(train[:cut], h, 50).predict(X(train[cut:])) == y_val).mean() for h in grid}
    best = max(score, key=score.get)
    return fit(train, best, 60).predict(X(test)), best, score

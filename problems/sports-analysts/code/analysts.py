"""体育比赛预测：10 个分析师打分（0–9），没有日期列，预测未来 10 年的胜负。

原始数据拿不到，这里按题面造一份模拟数据：
- 60 年训练 + 10 年测试，行按时间排好，但不给年份；
- 5 个项目，篮球 60 年只有 3 场（测试期 1 场），其余几千到一万场；
- 每场有主队、客队、比赛地点；主场优势只在“地点 = 球队所在城市”时才有；
- 10 个分析师的水平随时间变化：有人越来越准，有人越来越差，还有 3 个人抄同一个人。
模型只能用到行的顺序，看不到真实年份和真实胜率。
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

CITIES = ["London", "NYC", "Hong Kong", "Paris", "Tokyo", "Sydney",
          "Toronto", "Madrid", "Berlin", "Chicago", "Mumbai", "Seoul"]
# 项目：(60 年的比赛场数, 主场优势，单位是对数赔率)
SPORTS = {"soccer": (10000, 0.45), "hockey": (6000, 0.30), "cricket": (3000, 0.35),
          "rugby": (1500, 0.50), "basketball": (3, 0.40)}
YEARS, TRAIN_YEARS = 70, 60
A = [f"a{i}" for i in range(10)]

# 分析师的“眼力”k(x)，x 是时间（0 到 1）。打分 = 4.5 + 1.5 × (k × 真实强弱差 + 噪声)，截到 0–9
SKILL = {
    0: lambda x: 1.6 * (1 - x),        # 早年的明星，越来越不准
    4: lambda x: 0.0 * x,              # 一直在瞎猜
    5: lambda x: 1.2 * x * x,          # 慢慢变准
    6: lambda x: 0.2 + 0.0 * x,        # 一直不太准
    7: lambda x: 0.4 + 0.0 * x,        # 一直中等
    8: lambda x: -0.8 + 2.6 * x,       # 早年看反了，后来最准
    9: lambda x: 0.0 * x,              # 一直在瞎猜
}
COPIES = {1: (0, 0.85), 2: (0, 0.80), 3: (0, 0.80)}   # 分析师 1、2、3 抄分析师 0：照抄的概率


def simulate(seed=0):
    """返回 (train, test, truth)。train/test 是题目给你的表；truth 里是真实年份和真实强弱差，只用来评估。"""
    rng = np.random.default_rng(seed)
    rows, team_city = [], {}
    for sport, (count, home_adv) in SPORTS.items():
        n_team, sd = 20, 0.75
        city = rng.choice(CITIES, n_team)                 # 每支球队的城市（数据里不直接给）
        strength = rng.normal(0, sd, n_team)
        team_city.update({f"{sport[:3].upper()}-{i:02d}": c for i, c in enumerate(city)})
        for year in range(YEARS):
            strength = 0.9 * strength + rng.normal(0, sd * np.sqrt(0.19), n_team)   # 球队实力慢慢漂移
            n = rng.poisson(count / TRAIN_YEARS) if sport != "basketball" else int(year in (7, 29, 51, 64))
            for _ in range(n):
                i, j = rng.choice(n_team, 2, replace=False)
                u = rng.random()
                if u < 0.75:
                    loc = city[i]                         # 大多数比赛在主队的城市
                elif u < 0.80:
                    loc = city[j]                         # 少数在客队的城市
                else:
                    loc = rng.choice([c for c in CITIES if c not in (city[i], city[j])])   # 中立场地
                at_home = int(loc == city[i]) - int(loc == city[j])
                gap = strength[i] - strength[j] + home_adv * at_home                       # 真实的对数赔率
                win = int(rng.random() < 1 / (1 + np.exp(-gap)))
                rows.append((year + rng.random(), sport, f"{sport[:3].upper()}-{i:02d}",
                             f"{sport[:3].upper()}-{j:02d}", loc, gap, win))
    df = pd.DataFrame(rows, columns=["time", "sport", "home", "away", "location", "gap", "home_win"])
    df = df.sort_values("time").reset_index(drop=True)
    x = df.time.to_numpy() / YEARS
    R = np.zeros((len(df), 10), dtype=int)
    for a, k in SKILL.items():
        z = k(x) * df.gap.to_numpy() + rng.normal(0, 1, len(df))
        R[:, a] = np.clip(np.rint(4.5 + 1.5 * z), 0, 9)
    for a, (src, p) in COPIES.items():
        r = R[:, src].copy()
        noisy = rng.random(len(r)) > p
        r[noisy] = np.clip(r[noisy] + rng.choice([-1, 1], noisy.sum()), 0, 9)
        R[:, a] = r
    for a in range(10):
        df[f"a{a}"] = R[:, a]
    truth = pd.DataFrame({"year": df.time.astype(int), "gap": df.gap})
    given = df[["sport", "home", "away", "location"] + A + ["home_win"]]
    is_train = truth.year < TRAIN_YEARS
    return (given[is_train].reset_index(drop=True), given[~is_train].reset_index(drop=True),
            {"train": truth[is_train].reset_index(drop=True), "test": truth[~is_train].reset_index(drop=True),
             "city": team_city})


# ---------- 特征 ----------
def home_cities(train):
    """数据里没有球队的城市：用“它做主队时最常见的比赛地点”来猜。"""
    return train.groupby("home")["location"].agg(lambda s: s.mode().iloc[0])


def add_at_home(df, city):
    """+1：在主队的城市；−1：在客队的城市；0：中立场地（或两队同城）。"""
    d = df.copy()
    d["at_home"] = (d.location == d.home.map(city)).astype(int) - (d.location == d.away.map(city)).astype(int)
    return d


def pseudo_year(n, years=TRAIN_YEARS):
    """没有日期列，但行是按时间排的：第 i 行大约在第 i / n × 60 年。"""
    return np.arange(n) / n * years


def features(d):
    """10 个分析师的打分（以 4.5 为中心）加上主场标记。"""
    return np.c_[(d[A].to_numpy() - 4.5) / 2, d.at_home.to_numpy()]


# ---------- 诊断 ----------
def decade_accuracy(train, n_groups=6):
    """把行平均分成 6 段（约 10 年一段），算每个分析师“打分 ≥ 5 就押主队”的命中率。"""
    group = np.arange(len(train)) * n_groups // len(train)
    hit = train[A].ge(5).eq(train.home_win.astype(bool), axis=0)
    return hit.groupby(group).mean()


# ---------- 方法 ----------
def fit_logit(train, half_life=None, years=TRAIN_YEARS):
    """逻辑回归；half_life 给定时，按“离现在多少年”做指数衰减加权。"""
    w = None
    if half_life is not None:
        t = pseudo_year(len(train), years)
        w = 0.5 ** ((years - t) / half_life)
    return LogisticRegression(max_iter=2000).fit(features(train), train.home_win, sample_weight=w)


def predict_all(train, test, half_life):
    """各种方法对测试集的预测（1 = 押主队）。"""
    y_tr = train.home_win.to_numpy()
    votes_tr = train[A].ge(5).to_numpy()
    votes_te = test[A].ge(5).to_numpy()
    acc_all = (votes_tr == y_tr[:, None]).mean(0)
    recent = pseudo_year(len(train)) >= TRAIN_YEARS - 10
    acc_recent = (votes_tr[recent] == y_tr[recent, None]).mean(0)
    sign_te = 2 * votes_te - 1
    return {
        "一直押主队": np.ones(len(test), int),
        "多数票（10 人里 ≥ 5 人看好主队）": (votes_te.sum(1) >= 5).astype(int),
        "按 60 年总命中率加权投票": (sign_te @ (2 * acc_all - 1) > 0).astype(int),
        "只信 60 年总命中率最高的人": votes_te[:, acc_all.argmax()].astype(int),
        "10 人打分取平均": (test[A].mean(axis=1) >= 4.5).astype(int),
        "逻辑回归，60 年同等权重": fit_logit(train).predict(features(test)),
        "按最近 10 年命中率加权投票": (sign_te @ (2 * acc_recent - 1) > 0).astype(int),
        "只信最近 10 年命中率最高的人": votes_te[:, acc_recent.argmax()].astype(int),
        "逻辑回归，只用最近 10 年": LogisticRegression(max_iter=2000).fit(
            features(train[recent]), train.home_win[recent]).predict(features(test)),
        f"逻辑回归，半衰期 {half_life:g} 年加权": fit_logit(train, half_life).predict(features(test)),
    }


def choose_half_life(train, grid=(1, 2, 4, 8, 16, 32, None), valid_years=10):
    """前推验证：用前 50 年训练、后 10 年验证，选验证命中率最高的半衰期。None 表示不加权。"""
    cut = int(len(train) * (TRAIN_YEARS - valid_years) / TRAIN_YEARS)
    fit_part, valid = train.iloc[:cut], train.iloc[cut:]
    scores = {}
    for h in grid:
        m = fit_logit(fit_part, h, TRAIN_YEARS - valid_years)
        scores[h] = (m.predict(features(valid)) == valid.home_win.to_numpy()).mean()
    best = max((h for h in grid if h is not None), key=lambda h: scores[h])
    return best, scores


# ---------- 为什么是逻辑回归：检验假设、和别的模型比 ----------
def rating_logodds(train, analyst, last_frac=1 / 6):
    """最近一段（默认最后 10 年）里，这个分析师打每个分数时主队的胜率和对数赔率，
    以及只用他一个人拟合的逻辑回归直线（截距、每分的斜率）。"""
    rec = train.iloc[int(len(train) * (1 - last_frac)):]
    g = rec.groupby(analyst).home_win.agg(["size", "mean"])
    g["logit"] = np.log(g["mean"] / (1 - g["mean"]))
    m = LogisticRegression(C=np.inf, max_iter=2000).fit(rec[[analyst]].to_numpy() - 4.5, rec.home_win)
    return g, float(m.intercept_[0]), float(m.coef_[0][0])


def one_hot(d):
    """每个分析师的打分当成 10 个类别（0 当基准，9 个哑变量），加主场标记：共 91 个特征。"""
    blocks = [(d[a].to_numpy()[:, None] == np.arange(1, 10)).astype(float) for a in A]
    return np.c_[np.concatenate(blocks, axis=1), d.at_home.to_numpy()]


def compare_models(train, test, half_life):
    """同样的数据、同样的时间权重，换不同的模型。返回 {模型: (加权命中率, 加权对数损失, 不加权命中率, 不加权对数损失)}。"""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.metrics import log_loss
    from sklearn.naive_bayes import CategoricalNB
    y, y_te = train.home_win.to_numpy(), test.home_win.to_numpy()
    w = 0.5 ** ((TRAIN_YEARS - pseudo_year(len(train))) / half_life)
    sport = lambda d: pd.Categorical(d.sport, categories=sorted(SPORTS)).codes
    raw = lambda d: np.c_[d[A].to_numpy(), d.at_home.to_numpy(), sport(d)]          # 树模型：原始打分 + 主场 + 项目
    cat = lambda d: np.c_[d[A].to_numpy(), d.at_home.to_numpy() + 1]                 # 朴素贝叶斯：每列都是类别
    specs = {
        "逻辑回归（打分当数字，12 个参数）": (lambda: LogisticRegression(max_iter=2000), features),
        "逻辑回归（打分当类别，92 个参数）": (lambda: LogisticRegression(max_iter=4000), one_hot),
        "朴素贝叶斯（假设分析师互相独立）": (lambda: CategoricalNB(min_categories=[10] * 10 + [3]), cat),
        "随机森林（300 棵树）": (lambda: RandomForestClassifier(300, min_samples_leaf=20, random_state=0, n_jobs=2), raw),
        "梯度提升树": (lambda: HistGradientBoostingClassifier(random_state=0), raw),
    }
    out = {}
    for name, (make, feat) in specs.items():
        row = []
        for weight in (w, None):
            p = make().fit(feat(train), y, sample_weight=weight).predict_proba(feat(test))[:, 1]
            row += [float(((p > 0.5) == y_te).mean()), float(log_loss(y_te, p))]
        out[name] = tuple(row)
    return out


def calibration(train, test, half_life, bins=10):
    """时间加权逻辑回归在测试集上的校准：按预测概率分成 10 组，比较“预测的平均概率”和“实际的主队胜率”。"""
    p = fit_logit(train, half_life).predict_proba(features(test))[:, 1]
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    y = test.home_win.to_numpy()
    return np.array([p[idx == b].mean() for b in range(bins)]), np.array([y[idx == b].mean() for b in range(bins)])


# ---------- 拓展 ----------
def fit_trend(train, half_life, years=TRAIN_YEARS):
    """拓展 1：每个打分再乘上“离训练期结束几年 / 10”做交互项，让系数随时间线性变化，可以外推。"""
    t = pseudo_year(len(train), years)
    w = 0.5 ** ((years - t) / half_life)
    f = features(train)
    s = (t - years)[:, None] / 10
    return LogisticRegression(max_iter=4000).fit(np.c_[f, f[:, :10] * s], train.home_win, sample_weight=w)


def predict_trend(model, test, start=TRAIN_YEARS, span=YEARS - TRAIN_YEARS, years=TRAIN_YEARS):
    """测试期第 i 行大约在第 start + i / n × span 年。"""
    t = start + np.arange(len(test)) / len(test) * span
    f = features(test)
    s = (t - years)[:, None] / 10
    return model.predict(np.c_[f, f[:, :10] * s])


def online_predict(train, test, half_life, chunks=10):
    """拓展 2：测试期的结果每年公布一次。每到新的一年，把已公布的比赛加进训练数据重新拟合。"""
    out = np.zeros(len(test), int)
    edges = np.linspace(0, len(test), chunks + 1).astype(int)
    for j in range(chunks):
        seen = pd.concat([train, test.iloc[:edges[j]]], ignore_index=True)
        m = fit_logit(seen, half_life, TRAIN_YEARS + j)
        out[edges[j]:edges[j + 1]] = m.predict(features(test.iloc[edges[j]:edges[j + 1]]))
    return out

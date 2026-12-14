"""宠物保险数据题：模拟数据和所有核对用的计算。数据全部是模拟的。

宠物表：pet_id, species, breed, sex, age（入保时的年龄，年）, enroll_date
理赔表：claim_id, pet_id, claim_date, amount（美元）
第一年 = 2022 自然年，第二年 = 2023 自然年。入保日期在 2021-01-01 到 2022-12-31 之间，
所以 2022 年入保的宠物，第一年只覆盖了一部分时间（暴露时间不足一年）。
"""
import numpy as np
import pandas as pd

BREEDS = {  # 品种：(物种, 预期寿命（年）, 理赔频率倍数, 占该物种的比例)
    "Labrador": ("dog", 12.0, 1.0, 0.25), "French Bulldog": ("dog", 10.0, 1.9, 0.15),
    "German Shepherd": ("dog", 11.0, 1.3, 0.15), "Chihuahua": ("dog", 15.0, 0.8, 0.15),
    "Mixed Dog": ("dog", 13.0, 0.8, 0.30),
    "Domestic Shorthair": ("cat", 15.0, 0.8, 0.50), "Maine Coon": ("cat", 13.0, 1.2, 0.15),
    "Siamese": ("cat", 15.0, 1.0, 0.15), "Persian": ("cat", 13.0, 1.5, 0.20),
}
BASE = {"dog": 0.9, "cat": 0.6}          # 每年平均理赔次数（相对年龄 0.5、普通品种时）
Y1_START, Y2_START, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")


def make_data(n=4000, seed=0):
    """返回 (pets, claims)。每只宠物有一个看不见的“体质” G（伽马分布），所以第一年理赔多的第二年也偏多。"""
    rng = np.random.default_rng(seed)
    species = rng.choice(["dog", "cat"], n, p=[0.65, 0.35])
    breed = np.empty(n, dtype=object)
    for sp in ("dog", "cat"):
        names = [b for b, v in BREEDS.items() if v[0] == sp]
        p = np.array([BREEDS[b][3] for b in names]); p /= p.sum()
        idx = species == sp
        breed[idx] = rng.choice(names, idx.sum(), p=p)
    life = np.array([BREEDS[b][1] for b in breed]); mult = np.array([BREEDS[b][2] for b in breed])
    age = np.round(rng.uniform(0.2, 0.85, n) * life, 1)
    enroll = Y1_START - pd.Timedelta(days=365) + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    sex = rng.choice(["F", "M"], n)
    G = rng.gamma(0.8, 1 / 0.8, n)
    pets = pd.DataFrame({"pet_id": np.arange(1001, 1001 + n), "species": species, "breed": breed, "sex": sex,
                         "age": age, "enroll_date": enroll})
    rows = []
    for k in range(n):
        for start, stop in ((Y1_START, Y2_START), (Y2_START, END)):
            s = max(start, enroll[k])
            expo = max((stop - s).days, 0) / 365
            if expo == 0:
                continue
            age_mid = age[k] + ((s - enroll[k]).days + 182) / 365
            rel = age_mid / life[k]
            lam = BASE[species[k]] * mult[k] * np.exp(2.4 * (rel - 0.5)) * G[k] * expo
            for _ in range(rng.poisson(lam)):
                d = s + pd.Timedelta(days=int(rng.integers(0, max((stop - s).days, 1))))
                amt = round(float(rng.lognormal(5.6 + 0.25 * (species[k] == "dog") + 0.5 * (rel - 0.5), 0.9)), 2)
                rows.append((pets.pet_id[k], d, amt))
    claims = pd.DataFrame(rows, columns=["pet_id", "claim_date", "amount"]).sort_values("claim_date").reset_index(drop=True)
    claims.insert(0, "claim_id", np.arange(1, len(claims) + 1))
    # 缺失：年龄缺失的概率随年龄升高（老年领养的宠物更常不知道确切年龄）；少数品种未登记
    miss_age = rng.random(n) < 0.03 + 0.12 * (age / life)
    pets.loc[miss_age, "age"] = np.nan
    pets.loc[rng.random(n) < 0.04, "breed"] = np.nan
    return pets, claims


def yearly_totals(claims):
    """理赔按（宠物, 年份）求和，再把年份展开成两列 y1、y2。"""
    c = claims.assign(year=np.where(claims.claim_date < Y2_START, "y1", "y2"))
    return c.groupby(["pet_id", "year"]).amount.sum().unstack(fill_value=0.0).reset_index()


def build_table(pets, claims):
    """宠物表左连接年度总额，没有理赔的补 0；算第一年的暴露时间、年化的第一年理赔、第二年年初的年龄。"""
    t = pets.merge(yearly_totals(claims), on="pet_id", how="left").fillna({"y1": 0.0, "y2": 0.0})
    start = t.enroll_date.where(t.enroll_date > Y1_START, Y1_START)
    t["expo1"] = ((Y2_START - start).dt.days / 365).round(3)
    t["y1_rate"] = t.y1 / t.expo1.clip(lower=0.25)            # 暴露不到 3 个月的按 3 个月算，免得一笔理赔被放大几十倍
    t["age2"] = t.age + (Y2_START - t.enroll_date).dt.days / 365
    return t


def life_expectancy(breed, species):
    """品种的预期寿命；品种缺失时用该物种各品种的平均。"""
    sp_mean = {sp: np.mean([v[1] for v in BREEDS.values() if v[0] == sp]) for sp in ("dog", "cat")}
    return np.array([BREEDS[b][1] if b in BREEDS else sp_mean[s] for b, s in zip(breed, species)])


def features(t, age_mode="relative", encode="onehot", impute="group"):
    """特征矩阵。age_mode：raw（原始年龄）、relative（年龄 / 预期寿命）、zscore（物种内标准化）。
    encode：onehot 或 ordinal（品种按字母顺序编成 0, 1, 2, …）。impute：group（按品种的中位数，再按物种）、median、drop。"""
    t = t.copy()
    t["breed"] = t.breed.fillna("Unknown")
    t["age_missing"] = t.age2.isna().astype(float)
    if impute == "drop":
        t = t[t.age2.notna()]
    elif impute == "median":
        t["age2"] = t.age2.fillna(t.age2.median())
    else:
        t["age2"] = t.age2.fillna(t.groupby("breed").age2.transform("median")).fillna(t.groupby("species").age2.transform("median"))
    if age_mode == "relative":
        t["age_f"] = t.age2 / life_expectancy(t.breed, t.species)
    elif age_mode == "zscore":
        t["age_f"] = t.groupby("species").age2.transform(lambda a: (a - a.mean()) / a.std())
    else:
        t["age_f"] = t.age2
    X = pd.DataFrame({"log1p_y1_rate": np.log1p(t.y1_rate), "expo1": t.expo1, "age_f": t.age_f, "age_missing": t.age_missing,
                      "is_dog": (t.species == "dog").astype(float), "is_male": (t.sex == "M").astype(float)}, index=t.index)
    if encode == "onehot":
        X = X.join(pd.get_dummies(t.breed, prefix="breed", dtype=float).drop(columns="breed_Unknown"))
    else:
        X["breed_code"] = t.breed.astype("category").cat.codes.astype(float)
    return X, t.y2


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return dict(RMSE=float(np.sqrt(np.mean((y - pred) ** 2))), MAE=float(np.mean(np.abs(y - pred))),
                R2=float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)), 预测总额比实际=float(pred.sum() / y.sum()))


class Hurdle:
    """两部分模型：逻辑回归估 P(y > 0)，岭回归在 y > 0 的宠物上拟合 log(y)，用涂抹法还原成金额；预测 = 概率 × 金额。"""

    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression, Ridge
        pos = np.asarray(y) > 0
        self.clf = LogisticRegression(max_iter=2000).fit(X, pos)
        self.reg = Ridge(self.alpha).fit(X[pos], np.log(np.asarray(y)[pos]))
        self.smear = np.mean(np.exp(np.log(np.asarray(y)[pos]) - self.reg.predict(X[pos])))
        return self

    def predict(self, X):
        return self.clf.predict_proba(X)[:, 1] * np.exp(self.reg.predict(X)) * self.smear


def cv_eval(t, make_model, target="raw", k=5, seed=0, **fkw):
    """按宠物做 k 折交叉验证，在原始美元尺度上算指标。target：raw（直接拟合美元）、log（拟合 log1p，再用涂抹法还原）。"""
    from sklearn.model_selection import KFold
    X, y = features(t, **fkw)
    pred = np.zeros(len(y))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        m = make_model()
        if target == "log":
            m.fit(X.iloc[tr], np.log1p(y.iloc[tr]))
            resid = np.log1p(y.iloc[tr]) - m.predict(X.iloc[tr])
            smear = np.mean(np.exp(resid))                       # Duan 涂抹修正
            pred[te] = np.exp(m.predict(X.iloc[te])) * smear - 1
        else:
            m.fit(X.iloc[tr], y.iloc[tr])
            pred[te] = m.predict(X.iloc[te])
    return metrics(y, pred), pred, y


def drop_zero_effect(t, seed=0):
    """只用 y2 > 0 的宠物训练（丢掉零），再给所有测试宠物预测：和保留零的模型比。"""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    X, y = features(t)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    keep = Ridge(1.0).fit(Xtr, ytr)
    pos = ytr > 0
    drop = Ridge(1.0).fit(Xtr[pos], ytr[pos])
    return dict(实际平均=float(yte.mean()), 保留零的预测平均=float(keep.predict(Xte).mean()),
                丢掉零的预测平均=float(drop.predict(Xte).mean()), 正值的实际平均=float(yte[yte > 0].mean()),
                训练集零的比例=float(1 - pos.mean()))


def log_naive_bias(t, seed=0):
    """在 log1p 尺度上拟合，直接 expm1 还原（不修正）和用涂抹法修正，各自的预测总额 / 实际总额。"""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    X, y = features(t)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    m = Ridge(1.0).fit(Xtr, np.log1p(ytr))
    naive = np.expm1(m.predict(Xte))
    smear = np.mean(np.exp(np.log1p(ytr) - m.predict(Xtr)))
    fixed = np.exp(m.predict(Xte)) * smear - 1
    return dict(直接还原=float(naive.sum() / yte.sum()), 涂抹修正=float(fixed.sum() / yte.sum()), 涂抹系数=float(smear))


def impute_compare(t, k=5, seed=0):
    """公平地比较“丢掉缺失年龄的行”和“填补”：两种做法都在同一批测试宠物（全部宠物，包括年龄缺失的）上评估。
    丢掉的做法训练时不用缺失行；测试时年龄缺失的宠物仍然要有预测，只能临时填补。"""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold
    X, y = features(t)
    miss = t.age.isna().to_numpy()
    out = {"丢掉缺失行再训练": np.zeros(len(y)), "按品种中位数填补 + 缺失标记": np.zeros(len(y))}
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        keep = tr[~miss[tr]]
        cols = [c for c in X.columns if c != "age_missing"]
        out["丢掉缺失行再训练"][te] = LinearRegression().fit(X.iloc[keep][cols], y.iloc[keep]).predict(X.iloc[te][cols])
        out["按品种中位数填补 + 缺失标记"][te] = LinearRegression().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    res = {}
    for name, p in out.items():
        res[name] = dict(全部=metrics(y, p), 年龄缺失的=metrics(y[miss], p[miss]))
    return res, float(miss.mean()), float(y[miss].mean()), float(y[~miss].mean())


def age_profile(t, breeds=("French Bulldog", "Chihuahua"), bins=8):
    """两个寿命不同的品种：第二年平均理赔随“原始年龄”和“相对年龄（年龄 / 预期寿命）”的变化。"""
    out = {}
    for b in breeds:
        s = t[(t.breed == b) & t.age2.notna()].copy()
        s["rel"] = s.age2 / BREEDS[b][1]
        for col in ("age2", "rel"):
            q = pd.qcut(s[col], bins, duplicates="drop")
            g = s.groupby(q, observed=True).agg(x=(col, "mean"), y=("y2", "mean"))
            out[(b, col)] = g
    return out

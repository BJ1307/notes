import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, TweedieRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Y2 = pd.Timestamp("2023-01-01")


def year_totals(pets, claims):
    c = claims.assign(year=np.where(claims.claim_date < Y2, "y1", "y2"))
    tot = c.pivot_table(index="pet_id", columns="year", values="amount", aggfunc="sum", fill_value=0)
    t = pets.merge(tot.reset_index(), on="pet_id", how="left").fillna({"y1": 0, "y2": 0})
    t["expo1"] = (Y2 - t.enroll_date.clip(lower=pd.Timestamp("2022-01-01"))).dt.days / 365
    return t


def make_X(t, life):
    age = t.age.fillna(t.groupby("breed").age.transform("median")) + (Y2 - t.enroll_date).dt.days / 365
    X = pd.get_dummies(t[["species", "breed", "sex"]].fillna("Unknown"), drop_first=True, dtype=float)
    X["rel_age"] = age / t.breed.map(life).fillna(13)
    X["age_missing"] = t.age.isna().astype(float)
    X["log_y1_rate"] = np.log1p(t.y1 / t.expo1.clip(lower=0.25))
    X["expo1"] = t.expo1
    return X.fillna(X.median())


def compare(X, y):
    cv = KFold(5, shuffle=True, random_state=0)
    models = {"ridge": make_pipeline(StandardScaler(), Ridge(10)),
              "tweedie": make_pipeline(StandardScaler(), TweedieRegressor(power=1.5, alpha=0.01, max_iter=3000)),
              "rf": RandomForestRegressor(200, min_samples_leaf=30, random_state=0)}
    for name, m in models.items():
        p = cross_val_predict(m, X, y, cv=cv)
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"{name:8s} RMSE {np.sqrt(np.mean((y - p) ** 2)):6.0f}  MAE {np.mean(np.abs(y - p)):5.0f}  R2 {r2:.3f}")

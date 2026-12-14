import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import petclaims as P
import petclaims_exam as E


def test_aggregation_matches_brute_force():
    pets, claims = P.make_data(n=300, seed=3)
    t = P.build_table(pets, claims)
    for pid in t.pet_id.sample(40, random_state=0):
        c = claims[claims.pet_id == pid]
        y1 = c[c.claim_date < P.Y2_START].amount.sum(); y2 = c[c.claim_date >= P.Y2_START].amount.sum()
        row = t[t.pet_id == pid].iloc[0]
        assert abs(row.y1 - y1) < 1e-9 and abs(row.y2 - y2) < 1e-9
    assert len(t) == len(pets) and (t.expo1 <= 1).all() and (t.expo1 > 0).all()
    e = E.year_totals(pets, claims)
    assert np.allclose(e.sort_values("pet_id").y2.to_numpy(), t.sort_values("pet_id").y2.to_numpy())


def test_zero_and_log_findings():
    t = P.build_table(*P.make_data(n=2000, seed=1))
    d = P.drop_zero_effect(t)
    assert d["丢掉零的预测平均"] > 1.3 * d["实际平均"]
    b = P.log_naive_bias(t)
    assert b["直接还原"] < 0.4 and b["涂抹修正"] > 2


def test_metrics_zero_predictor_wins_mae():
    t = P.build_table(*P.make_data(n=2000, seed=2))
    from sklearn.linear_model import LinearRegression
    m, _, y = P.cv_eval(t, LinearRegression)
    zero = P.metrics(y, np.zeros(len(y)))
    assert zero["MAE"] < m["MAE"] and zero["RMSE"] > m["RMSE"]

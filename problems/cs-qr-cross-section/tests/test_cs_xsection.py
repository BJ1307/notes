import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_xsection as X


def test_structure():
    M = X.market()
    assert abs(X.corr_with_market(M["R"], M["mkt"]).mean() - 0.6) < 0.05
    ev, mp = X.eigen_spectrum(M["R"])
    assert (ev > mp).sum() == M["K"] + 1


def test_ic_improves_and_ledoit_wolf():
    M = X.market()
    t = X.ic_table(M)
    vals = list(t.values())
    assert vals[0][0] < vals[1][0] < vals[2][0] < vals[3][0]
    Xc = M["R"][:300] - M["R"][:300].mean(0)
    C, a = X.ledoit_wolf(Xc)
    assert 0 < a < 1 and np.linalg.eigvalsh(C).min() > 0


def test_robust():
    r = X.robust_efficiency(trials=600)
    snr = {k: m / s for k, (m, s) in r.items()}
    assert snr["Huber"] > snr["OLS"] and snr["y 截尾（3 倍 MAD）后 OLS"] > snr["OLS"]


def test_shuffle_and_two_stock():
    M = X.market()
    ev, mp = X.eigen_spectrum(M["R"])
    assert abs(X.shuffled_max_eig(M["R"]) - mp) < 0.2 and (ev > mp).sum() == 11
    a, b = X.two_stock_example()
    assert abs(a - 0.16) < 0.01 and abs(b - 0.2) < 0.01


def test_hand_ic_and_fundamental_law():
    M = X.market()
    beta, B = M["beta"], M["B"]
    v_f = (B**2).sum(1).mean() * 0.35**2
    ict = list(X.ic_table(M).values())
    for var, got in (((beta**2).mean() + v_f + 1.15**2, ict[0][0]), (beta.var() + v_f + 1.15**2, ict[1][0]), (1.15**2, ict[2][0])):
        assert abs(0.0345 / np.sqrt(var) / got - 1) < 0.1
    res = X.residualize(M["R"], np.arange(500), M["K"] + 1)[500:]
    s = M["S"][499:-1]; w = s - s.mean(1, keepdims=True)
    pnl = (w * res).sum(1) / np.sqrt((w**2).sum(1))
    assert abs(pnl.mean() / pnl.std() / (ict[2][0] * 20) - 1) < 0.1

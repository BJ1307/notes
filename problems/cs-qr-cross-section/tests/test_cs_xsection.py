import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_xsection as X
import cpprun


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


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_xsection.cpp"))
    out = subprocess.run([str(exe), "300", "3000"], capture_output=True, text=True, check=True).stdout
    vals = [float(l.split("平均/标准差")[1]) for l in out.strip().splitlines()]
    assert vals[2] > vals[0]

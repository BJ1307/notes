import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import regmle as R  # noqa: E402


def test_closed_form_is_the_mle():
    X, y = R.make_data(200, [0.5, 1.0, 0.0], 2.0, 3)
    f = R.fit(X, y)
    b, s2, ll = R.mle_numeric(X, y)
    assert np.allclose(b, f["beta"], atol=1e-6) and abs(s2 - f["s2_mle"]) < 1e-6 and abs(ll - f["ll1"]) < 1e-8
    assert abs(f["s2_mle"] - f["sse"] / 200) < 1e-12
    for k in ("R2_ssr", "R2_corr", "R2_lik"):
        assert abs(f[k] - f["R2"]) < 1e-10
    assert abs(f["LR"] + 200 * np.log(1 - f["R2"])) < 1e-8


def test_tests_agree():
    X, y = R.make_data(200, [0.5, 1.0, 0.0], 2.0, 3)
    f = R.fit(X, y)
    F, pF = R.wald_linear(X, y, [[0, 1, 0], [0, 0, 1]], [0, 0])
    assert abs(F - f["F"]) < 1e-8
    t, pt = R.t_test(f, 2)
    F1, pF1 = R.wald_linear(X, y, [[0, 0, 1]], [0])
    assert abs(t * t - F1) < 1e-8 and abs(pt - pF1) < 1e-10
    out, p, tr = R.multiple_testing()
    names = [o[0] for o in out]
    assert out[names.index("α = 0.05")][1] > out[names.index("α = 0.001")][1]
    mle, unb, theory = R.mle_s2_bias()
    assert abs(mle - theory) < 0.02 and abs(unb - 1) < 0.02


def test_cpp_matches(tmp_path):
    exe = tmp_path / "regmle"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE.parent / "code" / "regmle.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], input="200 3 2.0 3 0.5 1.0 0.0\n", capture_output=True, text=True, check=True).stdout
    X, y = R.make_data(200, [0.5, 1.0, 0.0], 2.0, 3)
    f = R.fit(X, y)
    beta = [float(v) for v in out.splitlines()[0].split()[1:]]
    assert np.allclose(beta, f["beta"], atol=1e-9)
    assert abs(float(out.split("LR")[1].split()[0]) - f["LR"]) < 1e-7

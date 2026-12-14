import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import sampler as S  # noqa: E402


def test_methods_reproduce_distribution():
    rng = np.random.default_rng(0)
    d = rng.standard_t(4, 300)
    for f in (S.bootstrap, S.inverse_interp, S.kde):
        assert S.ks_distance(f(d, 50000, 5), d) < 0.05
    x = S.inverse_interp(d, 20000, 6)
    assert x.min() >= d.min() and x.max() <= d.max() and len(np.unique(x)) > 1000
    assert set(np.unique(S.bootstrap(d, 5000, 7))) <= set(d)


def test_alias_and_block_and_reservoir():
    w = np.array([0.5, 0.3, 0.15, 0.05])
    p, a = S.alias_build(w)
    for i in range(4):          # 每个类别的总概率 = (自己格子留下的 + 别人格子补过来的) / n
        tot = p[i] + sum(1 - p[j] for j in range(4) if a[j] == i and p[j] < 1)
        assert abs(tot / 4 - w[i]) < 1e-12
    f = np.bincount(S.alias_sample(p, a, 200000, 3), minlength=4) / 200000
    assert np.allclose(f, w, atol=0.005)
    rng = np.random.default_rng(1)
    ar = np.zeros(4000)
    e = rng.normal(size=4000)
    for t in range(1, 4000):
        ar[t] = 0.6 * ar[t - 1] + e[t]
    assert abs(S.acf1(S.bootstrap(ar, 4000, 2))) < 0.1 and S.acf1(S.block_bootstrap(ar, 4000, 50, 3)) > 0.45
    counts = np.zeros(10)
    for s in range(3000):
        for v in S.reservoir(range(10), 3, s):
            counts[v] += 1
    assert np.allclose(counts / 3000, 0.3, atol=0.05)


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "sampler.cpp"))
    p, a = S.alias_build([0.5, 0.3, 0.15, 0.05])
    ref = np.bincount(S.alias_sample(p, a, 100000, 3), minlength=4)
    assert cpprun.run(exe, "alias 4 0.5 0.3 0.15 0.05 100000 3\n").split()[1:] == [str(v) for v in ref]
    d = [3.5, -1.0, 2.25, 7.0, 0.5, 0.5]
    out = cpprun.run(exe, "interp 6 " + " ".join(map(str, d)) + " 1000 9\n").split()
    x = S.inverse_interp(d, 1000, 9)
    assert np.allclose([float(v) for v in out[1:6]], x[:5], atol=1e-9) and abs(float(out[7]) - x.mean()) < 1e-9


def test_tails_and_bandwidth():
    from scipy.stats import t as T
    d = np.random.default_rng(11).standard_t(4, 500)
    o, a_hi, a_lo = S.pareto_tails(d, 400000, 3)
    assert 2.5 < a_hi < 4.5 and abs(np.mean(np.abs(o) > 6) / (2 * T.sf(6, 4)) - 1) < 0.5
    assert np.mean(np.abs(S.inverse_interp(d, 100000, 3)) > 6) == 0
    D = np.random.default_rng(0).standard_t(4, 40)
    assert 0.3 < S.cv_bandwidth(D, np.linspace(0.1, 1.5, 29)) < 1.0

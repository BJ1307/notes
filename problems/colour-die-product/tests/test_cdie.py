import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import cdie as C          # noqa: E402
import cpprun             # noqa: E402


def test_mean_and_second_moment_exact():
    pmf = C.product_pmf()
    assert sum(pmf.values()) == 1
    m = sum(v * p for v, p in pmf.items())
    assert m == C.mean_exact() == Fr(7980, 27) == Fr(2660, 9)
    assert sum(v * v * p for v, p in pmf.items()) == C.second_moment_exact()
    # 小例子：掷 3 次，abc = 1 当且仅当三色各一次，概率 6/27
    assert C.product_pmf(3) == {0: Fr(21, 27), 1: Fr(6, 27)}


def test_expansion_terms():
    # 343 − 49 + E[xyz]，E[xyz] = 2n/27
    assert C.mean_exact() == 343 - 49 + Fr(2 * 21, 27)


def test_summary_numbers():
    s = C.summary()
    assert abs(s["sd"] - 4.4757) < 1e-3
    assert s["median"] == 31.5 and s["mode"] == 33.6
    assert abs(s["p_max"] - 0.0382) < 1e-3 and abs(s["p_mode"] - 0.2003) < 1e-3
    assert abs(C.lattice_density() - 0.0394) < 1e-3          # 手算的 3.9%


def test_conditional_formula():
    for obs in [(0, 0, 0), (4, 2, 1), (8, 4, 2), (3, 3, 3), (10, 0, 5), (7, 7, 6)]:
        assert C.conditional_mean(*obs) == C.conditional_mean_brute(*obs)


def test_market_logic():
    mu = float(C.mean_exact()) / 10
    assert C.interviewer_side(mu - 0.1, 4, mu) == 1        # 中心偏低：他买
    assert C.interviewer_side(mu + 0.1, 4, mu) == -1       # 中心偏高：他卖
    assert C.interviewer_side(34.3, 4, mu) == -1
    assert abs(C.my_edge(34.3, 1, mu) - (1 - (34.3 - mu))) < 1e-12
    m, sd, _ = C.simulate("steer", 5000)
    assert sd < 1e-9 and abs(m - (11 - 0.4)) < 1e-9
    m, sd, _ = C.simulate("naive", 100_000)
    assert abs(m - (4 * mu - (30.3 + 32.3 + 33.3 + 30.3))) < 0.2


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "cdie.cpp")
    for args, obs in (([], (0, 0, 0)), (["21", "8", "4", "2"], (8, 4, 2))):
        out = subprocess.run([str(exe), *args], capture_output=True, text=True, check=True).stdout
        d = dict(line.split() for line in out.strip().splitlines())
        assert abs(float(d["mean"]) - float(C.conditional_mean(*obs))) < 1e-6
        assert abs(float(d["formula"]) - float(d["mean"])) < 1e-6
    assert d["mode"] == "300"

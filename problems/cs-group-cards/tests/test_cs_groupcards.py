import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_groupcards as G


def test_pair_stats():
    s = G.pair_stats()
    assert abs(s["E_hi"] - 202 / 3) < 1e-9 and abs(s["E_lo"] - 101 / 3) < 1e-9
    assert abs(G.kept_mean(0.8) * 8 - 8 * 101 * 1.8 / 3) < 1e-9


def test_sum_and_updates():
    S = G.simulate_sum(0.8, trials=4000)
    assert abs(S.mean() - 8 * G.kept_mean(0.8)) < 4
    assert G.kept_after_exact(34, True) == 67.5 and G.kept_after_exact(34, False) == 17


def test_cpp():
    import subprocess
    import cpprun
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_groupcards.cpp"))
    out = subprocess.run([str(exe), "0.8", "100000"], capture_output=True, text=True, check=True).stdout
    mean = float(out.split("均值")[1].split()[0])
    assert abs(mean - 8 * 101 * 1.8 / 3) < 2

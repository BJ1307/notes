import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import featuretest as F  # noqa: E402


def test_paired_much_tighter_than_naive():
    eA2, eB2, _ = F.run_once(1, 0.08)
    p, nv = F.paired(eA2, eB2), F.naive(eA2, eB2)
    assert abs(p["mean"] - nv["diff"]) < 1e-12 and nv["se"] > 8 * p["se"]
    bs = F.bootstrap(eA2, eB2, 500, 0)
    assert abs(bs[:, 2].std() - p["se"]) < 0.25 * p["se"]
    assert 0 <= F.sign_flip(p["d"], 2000) <= 1


def test_calibration_and_hac():
    res0, _ = F.calibrate(40, 0.0)
    assert res0["配对 t 检验：单侧 p < 5%"][0] <= 0.1 and res0["比较两个数：MSE_B < MSE_A 就加"][0] > 0.1
    iid, nw = F.hac_calibration(300)
    assert iid > 0.2 and nw < 0.12
    r = F.permutation_vs_loco()
    assert r["打乱新特征，MSE 上升"] > 3 * r["LOCO：重训不含新特征的 A，MSE_A − MSE_B"]


def test_cpp_matches(tmp_path):
    exe = tmp_path / "ft"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE.parent / "code" / "featuretest.cpp"), "-o", str(exe)], check=True)
    eA2, eB2, _ = F.run_once(0, 0.08)
    inp = f"{len(eA2)} 10\n" + " ".join(f"{v:.17g}" for v in eA2) + "\n" + " ".join(f"{v:.17g}" for v in eB2) + "\n"
    out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split()
    vals = dict(zip(out[0::2], map(float, out[1::2])))
    p, q = F.paired(eA2, eB2), F.paired(eA2, eB2, 10)
    assert abs(vals["se_pair"] - p["se"]) < 1e-9 and abs(vals["se_nw"] - q["se"]) < 1e-9
    assert abs(vals["se_naive"] - F.naive(eA2, eB2)["se"]) < 1e-9

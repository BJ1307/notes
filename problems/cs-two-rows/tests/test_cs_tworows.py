import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_tworows as T
import cpprun


@pytest.fixture(scope="module")
def DX():
    D = T.deals()
    return D, T.contracts(D)


def test_moments(DX):
    D, X = DX
    assert len(D) == 13 * 12 * 11 * 10 * 9 * 8
    assert abs(X["和"].mean() - 42) < 1e-9 and abs(X["和"].std() - 7) < 1e-9
    th = T.group_mean(D, ["a1", "b1"], X["和"])
    assert np.allclose(th, 4 * 91 / 11 + 7 / 11 * (D[:, 0] + D[:, 3]))   # 面试官的和估值是 a1 + b1 的线性函数


def test_pnl(DX):
    D, X = DX
    f, o, p = T.pnl(D, X["最大"], 4)
    assert abs(f - 0.541) < 2e-3 and abs(o + 0.182) < 2e-3
    f, o, p = T.pnl(D, X["二元"], 8)
    assert p == 1.0 and abs(f - o) < 1e-12


def test_example(DX):
    D, X = DX
    log, pos, final, pnl = T.play_example(D, X, (10, 4, 8, 3, 12, 6))
    assert [r["反应"] for r in log] == ["不交易", "卖", "买", "不交易", "卖", "不交易"]
    assert log[-1]["剩余a1b1组合"] == 2


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_tworows.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    assert "发牌总数 1235520" in out and "E|θ−m| 2.627" in out

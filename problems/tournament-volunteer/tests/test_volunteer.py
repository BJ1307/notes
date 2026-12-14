import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import volunteer as T  # noqa: E402


def test_equilibrium():
    v, W, _ = T.state(1, 45, 0)
    assert abs(W - 1 / 45) < 1e-9 and 0.02 < v < 0.04            # 对称：每人 1/45；第 1 轮混合报名
    assert abs(v - 0.0298) < 1e-4
    assert T.state(2, 44, 1)[0] == 0.0 and T.state(3, 44, 1)[0] == 0.0
    assert T.state(4, 44, 1)[0] == 1.0 and T.state(5, 40, 1)[0] == 1.0
    assert abs(T.state(4, 44, 1)[1] - 24 / (25 * 44)) < 1e-12      # 第 4 轮池子里的价值 24/(25m)
    rounds = T.path()
    assert abs(rounds[3][2] - 5.0) < 1e-9 and rounds[0][1] < 2


def test_extensions():
    for n in (15, 24, 30, 45, 60, 100):
        out, w = T.path_n(n)
        assert abs(w * n - 1) < 1e-9
    assert abs(T.path_n(15)[0][3][3] - 2.48) < 0.01 and abs(T.path_n(100)[0][2][3] - 3.82) < 0.01
    vol, wait = T.br_both(3, 44, 1, 2)
    assert abs(vol - 2 / 27) < 1e-12 and abs(wait - 0.0395) < 1e-3
    vol1, wait1 = T.br_both(1, 44, 0, 1)
    assert abs(vol1 - wait1) < 1e-9                                 # 强度 1：第 1 轮无差异
    assert abs(T.br_pool(1, 44, 0, 1)[0] - 1 / 45) < 1e-9
    assert abs(T.br_pool(1, 44, 0, 2)[0] - 0.0750) < 1e-4

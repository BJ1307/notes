import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import volunteer as T  # noqa: E402
import cpprun  # noqa: E402


def test_equilibrium():
    v, W, _ = T.state(1, 45, 0)
    assert abs(W - 1 / 45) < 1e-9 and 0.02 < v < 0.04            # 对称：每人 1/45；第 1 轮混合报名
    assert T.state(2, 44, 1)[0] == 0.0 and T.state(3, 44, 1)[0] == 0.0
    assert T.state(4, 44, 1)[0] == 1.0 and T.state(5, 40, 1)[0] == 1.0
    assert abs(T.state(4, 44, 1)[1] - 24 / (25 * 44)) < 1e-12      # 第 4 轮池子里的价值 24/(25m)
    rounds = T.path()
    assert abs(rounds[3][2] - 5.0) < 1e-9 and rounds[0][1] < 2


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "volunteer.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    v, W = map(float, out[0].split()[1:])
    assert abs(v - T.state(1, 45, 0)[0]) < 1e-5 and abs(W - 1 / 45) < 1e-6
